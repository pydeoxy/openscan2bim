# OpenScan2BIM modernization — progress

Branch: `openscan2bim`. Resume by reading this file and continuing with the first unchecked item.

## Decisions (approved 2026-12-12)
- Name: **openscan2bim**. Web search removed (strictly local).
- LLM via Ollama: `qwen3.5:latest` (9.7B Q4, tools + thinking) default, `gemma4:e4b` alternative.
- Agent: LangGraph. UI: React + Vite + Tailwind (Node.js), FastAPI backend with SSE.
- Hardware budget: RTX 4000 Ada 12 GB, 32 GB RAM. GPU stages unload the LLM first.

## Phase 1 — foundation ✅
- [x] `uv` + `pyproject.toml`, torch 2.11 + cu128, PyG 2.8 + pyg-lib (torch-cluster no longer needed)
- [x] Layout: `src/openscan2bim`, `research/` (old notebooks), `checkpoints/`, `tests/`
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
- [ ] Tool-calling eval script with the original test queries

## Phase 4 — API + UI ⏳
- [ ] FastAPI: projects, uploads, chat SSE, artifacts, viewer buffers, static frontend
- [ ] React UI: sidebar (projects), chat with thinking/tool cards, model picker, drag-drop, right panel (3D viewer, plan, report)

## Phase 5 — docs ⏳
- [ ] README rewrite, run instructions, limitations

## Known limitations / notes
- Door/window *semantic* detection is limited by the PointNet++ model (it rarely predicts window/door); geometric lintel-gap detection fills in doors.
- `checkpoints/pointnet2_smartlab_sim_finetuned.pth` had uncommitted local changes before this work; left unstaged on purpose.
- `ifctester` (IDS) not installed: its `odfpy` dependency failed to build in this sandbox.
