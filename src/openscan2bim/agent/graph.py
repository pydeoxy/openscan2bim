"""LangGraph tool-calling agent on a local Ollama reasoning model.

    START -> agent --(tool calls)--> tools -> agent ... --(no tool calls)--> END

Per-run configurable values: project_id (thread), model, think.
Conversation state is checkpointed in SQLite so chats survive restarts.
"""

from __future__ import annotations

import json
import time
from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from openscan2bim.agent.tools import ALL_TOOLS
from openscan2bim.config import get_settings
from openscan2bim.workspace import load_project

SYSTEM_PROMPT = """You are OpenScan2BIM, a local AI assistant for Scan-to-BIM: turning laser scans (point clouds) \
of buildings into IFC/BIM models. Everything runs on the user's computer; no data leaves it.

How to work:
- Use the tools for anything about the user's files. Never invent counts, dimensions or results: report the \
numbers the tools return (metres, with units).
- Workflow: preprocess_point_cloud -> segment_point_cloud -> reconstruct_building -> export_ifc -> quality_check. \
run_scan_to_bim does all five in one go; prefer it when the user wants "the model"/"BIM"/"IFC" from a scan.
- If a step reports an error, explain it in plain words and say what the user can do.
- Accuracy matters: mention confidence and limitations the tools report (e.g. walls seen from one side only \
get an assumed thickness; quality_check gives the LOA level).
- When the user asks to fix the model, use get_model to find ids, edit_model_element, then export_ifc again.
- For general BIM/IFC/surveying questions that need no files, answer from your own knowledge and say so.
- Be concise. Use short paragraphs or bullet lists. Use Markdown tables for element lists.

Current project: {title}
Attached files and finished stages:
{status}
"""

MAX_HISTORY = 40


def _history(messages: list[AnyMessage]) -> list[AnyMessage]:
    """Keep recent messages, starting at a human turn so tool calls stay paired with their results."""
    if len(messages) <= MAX_HISTORY:
        return messages
    tail = messages[-MAX_HISTORY:]
    for i, m in enumerate(tail):
        if isinstance(m, HumanMessage):
            return tail[i:]
    return tail


class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


_LLMS: dict[tuple, ChatOllama] = {}


def get_llm(model: str, think: bool) -> ChatOllama:
    s = get_settings().llm
    key = (model, think)
    if key not in _LLMS:
        _LLMS[key] = ChatOllama(model=model, base_url=s.host, reasoning=think, num_ctx=s.num_ctx,
                                temperature=s.temperature, keep_alive=s.keep_alive).bind_tools(ALL_TOOLS)
    return _LLMS[key]


async def agent_node(state: State, config: RunnableConfig) -> dict:
    cfg = config.get("configurable", {})
    s = get_settings().llm
    project = load_project(cfg["project_id"])
    status = json.dumps(project.status(), indent=1)
    system = SystemMessage(SYSTEM_PROMPT.format(title=project.title, status=status)
                           + f"\nToday is {time.strftime('%Y-%m-%d')}.")
    llm = get_llm(cfg.get("model") or s.model, cfg.get("think", s.think))
    reply = await llm.ainvoke([system, *_history(state["messages"])], config)
    return {"messages": [reply]}


def build_graph(checkpointer=None):
    g = StateGraph(State)
    g.add_node("agent", agent_node)
    g.add_node("tools", ToolNode(ALL_TOOLS, handle_tool_errors=True))
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})
    g.add_edge("tools", "agent")
    return g.compile(checkpointer=checkpointer)
