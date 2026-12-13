# OpenScan2BIM modernization — progress

Branch: `openscan2bim`. Resume by reading this file and continuing with the first unchecked item.

## Decisions (approved 2026-12-12)
- Name: **openscan2bim**. Web search removed (strictly local).
- LLM via Ollama: `gemma4:e4b` default (changed after eval; 3.2 GB VRAM), `qwen3.5:latest` alternative.
- Agent: LangGraph. UI: React + Vite + Tailwind (Node.js), FastAPI backend with SSE.
- Hardware budget: RTX 4000 Ada 12 GB, 32 GB RAM. GPU stages unload the LLM first.

## Phase 1 — foundation ✅
- [x] `uv` + `pyproject.toml`, torch 2.11 + cu128, PyG 2.8 + pyg-lib (torch-cluster no longer needed)
- [x] Layout: `src/openscan2bim`, `checkpoints/`, `tests/` (`research/` notebooks and unused checkpoints moved to the git-ignored `old/` on 2026-12-13)
- [x] Legacy Haystack/Gradio code removed (in git history)

## Phase 2 — scan-to-BIM library ✅
- [x] I/O: E57, LAS/LAZ, PLY, PCD, XYZ (`scan2bim/cloud.py`)
- [x] Preprocess: voxel, outliers, normals, tilt + Manhattan alignment (`scan2bim/preprocess.py`)
- [x] Segmentation port; random-sampling + 3-pass TTA: SmartLab 294 s -> ~12-19 s, 5.4 GB VRAM peak (`segmentation/predict.py`)
- [x] IFC-simulation fine-tuning port with progress callback (`segmentation/finetune.py`)
- [x] Reconstruction: storeys, walls (paired faces, thickness), doors (labels + lintel gaps), slabs, furniture/columns/beams (`scan2bim/reconstruct.py`)
- [x] IFC4 authoring with IfcOpenShell API, Pset_OpenScan2BIM, source-frame placement (`scan2bim/ifc_writer.py`)
- [x] QA: deviation, USIBD LOA bands, per-element stats, plan drawing, Markdown report (`scan2bim/qa.py`)
- [x] Workspace/projects, pipeline stages, viewer binary exports (`workspace.py`, `pipeline.py`, `viewer.py`)
- [x] Synthetic-room regression tests (`tests/test_scan2bim.py`, 9 passing)

## Phase 3 — agent ✅
- [x] Ollama (qwen3.5) via langchain-ollama, reasoning stream, LLM unloaded before GPU stages
- [x] LangGraph agent with 16 typed tools, SQLite checkpointer, event runner (`agent/graph.py`, `agent/runner.py`)
- [x] Human approval (interrupt) for fine-tuning
- [x] Local RAG over project documents (Qwen3-Embedding via Ollama) (`rag.py`)
- [x] Tool-calling eval (`scripts/eval_agent.py`): gemma4:e4b 100% / 7.2 s, qwen3.5 94% / 14.8 s -> gemma4 is now default

## Phase 4 — API + UI ✅
- [x] FastAPI: projects, uploads, link local files, chat SSE, approvals, artifacts, viewer buffers, static frontend
- [x] React UI: sidebar, chat with thinking/tool cards, model picker, drag-drop, side panel (3D viewer, plan, report, files)
- [x] Verified end-to-end in headless Edge: full workflow from chat in ~95 s

## Phase 5 — docs ✅
- [x] README rewrite, run instructions, limitations

## Known limitations / notes
- Door/window *semantic* detection is limited by the PointNet++ model (it rarely predicts window/door); geometric lintel-gap detection fills in doors.
- `checkpoints/pointnet2_smartlab_sim_finetuned.pth` had uncommitted local changes before this work; left unstaged on purpose.
- `ifctester` (IDS) not installed: its `odfpy` dependency failed to build in this sandbox.

## Possible next steps
- Window detection from geometry (holes in wall faces at sill height), curved walls, stairs, multi-storey tuning
- Newer segmentation backbone (e.g. Point Transformer V3) if its CUDA extensions become installable on Windows
- IDS validation with `ifctester` (blocked here by an `odfpy` build issue)
- Git LFS for `checkpoints/*.pth`; rename the GitHub repository to `openscan2bim`
