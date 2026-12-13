"""Tool-selection evaluation of the agent with local models.

Runs each query in a fresh conversation on a *copy* of a finished project and checks that the
model calls an acceptable tool (or no tool at all where that is the right behaviour).

    uv run python scripts/eval_agent.py <project_id> [--models qwen3.5:latest gemma4:e4b] [--no-think]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import time
import uuid
from pathlib import Path

from openscan2bim.agent.runner import open_agent, stream_turn
from openscan2bim.workspace import load_project

NONE = "<no tool>"
CASES = [
    # documents (RAG) - from the original Haystack test set
    ("What is SmartLab?", {"search_documents"}),
    ("Who are the main partners of the SmartLab project?", {"search_documents"}),
    ("What is the main purpose of SmartLab?", {"search_documents"}),
    # IFC
    ("What are the main IFC entities in the IFC file?", {"ifc_overview"}),
    ("How many IfcWindow are there in the IFC file?", {"ifc_find", "ifc_overview"}),
    ("Finetune segmentation model with the IFC file.", {"finetune_segmentation"}),
    # point cloud
    ("Visualize the point cloud.", {"show_in_viewer"}),
    ("Perform semantic segmentation on the point cloud.", {"segment_point_cloud"}),
    ("How many points does the processed point cloud have?", {"point_cloud_info", "project_status"}),
    # scan-to-BIM model
    ("How many doors does the reconstructed model have?", {"get_model", "ifc_find", "ifc_overview", "project_status"}),
    ("List the walls longer than 4 m with their thickness.", {"get_model"}),
    ("Make wall W3 30 cm thick.", {"edit_model_element", "get_model"}),
    # the project status (incl. QA summary) is in the system prompt, so answering directly is fine
    ("What is the accuracy level (LOA) of the reconstructed model?", {"quality_check", "project_status", NONE}),
    ("Show me where the model deviates from the scan.", {"show_in_viewer", "quality_check"}),
    # general knowledge
    ("What is the capital of Finland?", {NONE}),
    ("What is the difference between IFC2x3 and IFC4?", {NONE}),
]


async def run_model(graph, pid: str, model: str, think: bool) -> list[dict]:
    rows = []
    for q, ok in CASES:
        t0 = time.perf_counter()
        first, tools, text, err = None, [], "", None
        async for ev in stream_turn(graph, pid, q, model=model, think=think, thread_id=f"eval-{uuid.uuid4().hex[:8]}"):
            if ev["type"] == "tool_call":
                tools.append(ev["name"])
                first = first or ev["name"]
            elif ev["type"] == "text":
                text += ev["delta"]
            elif ev["type"] == "approval":
                break  # do not start fine-tuning during evaluation
            elif ev["type"] == "error":
                err = ev["message"]
        chosen = first or NONE
        hit = (NONE in ok and not tools) or any(t in ok for t in tools)
        rows.append({"query": q, "expected": sorted(ok), "first_tool": chosen, "tools": tools,
                     "pass": hit and not err, "seconds": round(time.perf_counter() - t0, 1),
                     "answer": text.strip()[:300], "error": err})
        print(f"[{'PASS' if rows[-1]['pass'] else 'FAIL'}] {rows[-1]['seconds']:5.1f}s {chosen:24s} {q}", flush=True)
    return rows


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("project_id")
    ap.add_argument("--models", nargs="+", default=["qwen3.5:latest", "gemma4:e4b"])
    ap.add_argument("--no-think", action="store_true")
    ap.add_argument("--out", default="data/eval")
    args = ap.parse_args()

    src = load_project(args.project_id)
    results = {}
    async with open_agent() as graph:
        for model in args.models:
            # fresh copy per model: some cases edit the model
            copy_id = uuid.uuid4().hex[:12]
            shutil.copytree(src.dir, src.dir.parent / copy_id)
            data = json.loads((src.dir.parent / copy_id / "project.json").read_text(encoding="utf-8"))
            data["id"], data["title"] = copy_id, f"eval {model}"
            for st in data["stages"].values():
                st["path"] = st["path"].replace(src.id, copy_id)
            for i in data["inputs"]:
                i["path"] = i["path"].replace(src.id, copy_id)
            (src.dir.parent / copy_id / "project.json").write_text(json.dumps(data), encoding="utf-8")
            print(f"\n== {model} (think={not args.no_think}) ==")
            rows = await run_model(graph, copy_id, model, not args.no_think)
            acc = sum(r["pass"] for r in rows) / len(rows)
            med = sorted(r["seconds"] for r in rows)[len(rows) // 2]
            print(f"tool-selection accuracy {acc:.0%}, median latency {med}s")
            results[model] = {"accuracy": acc, "median_seconds": med, "rows": rows}
            shutil.rmtree(src.dir.parent / copy_id, ignore_errors=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"eval_{time.strftime('%Y%m%d_%H%M')}.json"
    f.write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {f}")


if __name__ == "__main__":
    asyncio.run(main())
