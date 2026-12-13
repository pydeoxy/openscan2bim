"""Run the agent and translate LangGraph streams into flat UI events.

Event types: thinking, text, tool_call, tool_result, progress, artifact, approval, done, error.
"""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command

from openscan2bim.agent.graph import build_graph
from openscan2bim.config import get_settings


@asynccontextmanager
async def open_agent():
    path = get_settings().workspace / "conversations.sqlite"
    async with AsyncSqliteSaver.from_conn_string(str(path)) as saver:
        yield build_graph(saver)


async def stream_turn(graph, project_id: str, message: str | None = None, resume=None, model: str | None = None,
                      think: bool | None = None, thread_id: str | None = None) -> AsyncIterator[dict]:
    config = {"configurable": {"thread_id": thread_id or project_id, "project_id": project_id, "model": model,
                               "think": think},
              "recursion_limit": 40}
    inp = Command(resume=resume) if resume is not None else {"messages": [HumanMessage(message or "")]}
    t0 = time.perf_counter()
    try:
        async for mode, payload in graph.astream(inp, config, stream_mode=["messages", "updates", "custom"]):
            if mode == "messages":
                chunk, meta = payload
                if isinstance(chunk, AIMessageChunk):
                    reasoning = chunk.additional_kwargs.get("reasoning_content")
                    if reasoning:
                        yield {"type": "thinking", "delta": reasoning}
                    if isinstance(chunk.content, str) and chunk.content:
                        yield {"type": "text", "delta": chunk.content}
                elif isinstance(chunk, ToolMessage):
                    yield {"type": "tool_result", "id": chunk.tool_call_id, "name": chunk.name,
                           "content": str(chunk.content)[:4000], "error": '"error"' in str(chunk.content)[:40]}
            elif mode == "updates":
                if "__interrupt__" in payload:
                    for it in payload["__interrupt__"]:
                        yield {"type": "approval", **(it.value if isinstance(it.value, dict) else {"message": str(it.value)})}
                    return
                for update in payload.values():
                    for m in (update or {}).get("messages", []) if isinstance(update, dict) else []:
                        if isinstance(m, AIMessage) and m.tool_calls:
                            for tc in m.tool_calls:
                                yield {"type": "tool_call", "id": tc["id"], "name": tc["name"], "args": tc["args"]}
            elif mode == "custom":
                yield payload
        yield {"type": "done", "seconds": round(time.perf_counter() - t0, 1)}
    except Exception as e:  # surface model/server problems to the UI
        msg = str(e)
        if "Connection" in type(e).__name__ or "connect" in msg.lower():
            msg = "Cannot reach the local Ollama server. Start Ollama and try again."
        yield {"type": "error", "message": msg}


async def history(graph, project_id: str) -> list[dict]:
    """Messages of a conversation in UI form (tool calls folded into the assistant turn)."""
    state = await graph.aget_state({"configurable": {"thread_id": project_id}})
    out: list[dict] = []
    for m in (state.values or {}).get("messages", []) if state else []:
        if isinstance(m, HumanMessage):
            out.append({"role": "user", "content": m.content})
        elif isinstance(m, AIMessage):
            if not out or out[-1]["role"] != "assistant":
                out.append({"role": "assistant", "blocks": []})
            reasoning = m.additional_kwargs.get("reasoning_content")
            if reasoning:
                out[-1]["blocks"].append({"type": "thinking", "text": reasoning})
            for tc in m.tool_calls:
                out[-1]["blocks"].append({"type": "tool", "id": tc["id"], "name": tc["name"], "args": tc["args"]})
            if isinstance(m.content, str) and m.content:
                out[-1]["blocks"].append({"type": "text", "text": m.content})
        elif isinstance(m, ToolMessage) and out and out[-1]["role"] == "assistant":
            for b in out[-1]["blocks"]:
                if b.get("type") == "tool" and b["id"] == m.tool_call_id:
                    b["result"] = str(m.content)[:4000]
    pending = state.tasks and any(t.interrupts for t in state.tasks) if state else False
    if pending:
        for t in state.tasks:
            for it in t.interrupts:
                out.append({"role": "approval", **(it.value if isinstance(it.value, dict) else {})})
    return out


def pretty(event: dict) -> str:
    t = event["type"]
    if t in {"thinking", "text"}:
        return event["delta"]
    return f"\n[{t}] " + json.dumps({k: v for k, v in event.items() if k != "type"}, default=str)[:300] + "\n"
