# OpenScan2BIM

**Local, agentic Scan-to-BIM.** Point clouds in, IFC out, with a reasoning assistant in the browser that
runs every step on your own computer. No data leaves the machine.

```
scan (E57/LAS/LAZ/PLY/PCD) → preprocess → semantic segmentation → parametric reconstruction → IFC4 → QA report
```

## Features

- **Full Scan-to-BIM workflow**
  - Preprocessing: downsampling, outlier removal, normals, leveling and wall-direction alignment.
  - PointNet++ segmentation into 13 classes, run in 1 m blocks the way the network was trained. You can fine-tune it on your own scan: training labels come from the scan's reconstruction, checked against the design IFC when one is attached (held-out mIoU on SmartLab 0.45 → 0.61, about 5 minutes of GPU).
  - Reconstruction of storeys, walls (with thickness measured from both faces), doors and windows (sill and head measured from the wall face), slabs, raised floors, suspended ceilings, columns, beams and furniture.
  - IFC4 export with IfcOpenShell. Every element carries a `Pset_OpenScan2BIM` with its confidence, point support, and whether its dimensions were measured or assumed.
  - Quality check: scan-to-model deviation, USIBD level-of-accuracy (LOA) bands, the worst-fitting elements, a floor plan and a Markdown report.
- **Agentic assistant** (LangGraph + local reasoning model via Ollama)
  - 16 typed tools.
  - Streamed reasoning and live progress of each step.
  - Approval prompt before long GPU jobs.
  - Model edits by chat ("make W3 30 cm thick"), then re-export.
  - Questions about the design IFC and search over your project documents (local RAG).
- **Desktop-style web UI** (React)
  - Projects sidebar and a chat with collapsible reasoning and tool cards.
  - Drag-and-drop files, and a model picker.
  - Side panel with a 3D viewer (scan, segmentation and deviation layers, IFC overlay), floor plan, report and downloads.
- **Privacy:** fully local. Web search was removed on purpose.

## Hardware and performance

Developed and measured on a laptop with an Intel Core Ultra 7 165H, 32 GB RAM and an RTX 4000 Ada laptop GPU (12 GB).

Timings for the SmartLab scan (36M points, one floor, about 11 × 11 m):

| Stage | Time | Notes |
|---|---|---|
| Read + preprocess | ~17 s | 36M → 1.9M points at 2 cm |
| Segmentation | ~9 s | 1 m blocks of 4096 points, overlapping columns vote |
| Fine-tuning on the scan (optional) | ~5 min | 30 epochs; registration of the design IFC ~5 s |
| Reconstruction | ~3 s | 22 walls, 4 doors, 3 windows, slab + raised floor, ceiling + 3 suspended ceilings, furniture |
| IFC export + QA | ~10 s | median deviation 13 mm; 95% of floor and 81% of ceiling points within 50 mm |
| Whole workflow from the chat | ~95 s | including the language model's turns |

The default language model `gemma4:e4b` uses about 3.2 GB of VRAM, so it stays loaded next to segmentation.
If VRAM runs short (for example with `qwen3.5` or during fine-tuning), the app unloads the language model first.

Agent tool-selection evaluation (`scripts/eval_agent.py`, 16 queries):

| Model | Correct tool | Median turn |
|---|---|---|
| `gemma4:e4b` (default) | 100% | 7.2 s |
| `qwen3.5` 9.7B | 94% | 14.8 s |

## Quick start (Windows/Linux)

Requirements: an NVIDIA GPU with a recent driver (CPU works but segmentation is slow), [uv](https://docs.astral.sh/uv/),
[Node.js](https://nodejs.org/) 20+ and [Ollama](https://ollama.com/).

```bash
# 1. Local models
ollama pull gemma4:e4b
ollama pull qwen3.5                                # optional, deeper reasoning
ollama pull dengcao/Qwen3-Embedding-0.6B:Q8_0      # document search

# 2. Python environment (CUDA 12.8 wheels of PyTorch + PyG)
uv sync

# 3. Web UI
cd frontend && npm install && npm run build && cd ..

# 4. Run
uv run openscan2bim serve          # opens http://127.0.0.1:8765
```

Headless pipeline without the assistant:

```bash
uv run openscan2bim run path/to/scan.e57
```

For frontend development, run `npm run dev` in `frontend/` (it proxies `/api` to port 8765).

## Using it

1. Start a project, then attach a scan. Use the paperclip, drag and drop, or the link button for large local files, which are not copied.
2. Ask, for example: *"Turn the attached scan into an IFC model and check its accuracy."*
3. Inspect the results in the side panel: 3D layers, floor plan, QA report. Download `model.ifc` from **Files**.
4. Correct the model in plain language: *"W12 is 30 cm thick"*, *"delete W27"*, then *"export the IFC again"*.
5. Optional: ask *"Fine-tune the segmentation model on this scan"* (attach the design IFC first if you have it), then re-run segmentation. You approve fine-tuning before it starts. With an IFC attached you can also ask *"How many windows does the design have?"*.
6. Optional: attach PDF/DOCX/TXT documents and ask questions about them.

## Configuration

Edit `config/settings.yaml`, or override any key with an environment variable, for example
`OPENSCAN2BIM_LLM__MODEL=qwen3.5:latest` or `OPENSCAN2BIM_PORT=8766`.

## Architecture

```mermaid
flowchart LR
  UI[React UI<br/>chat · 3D viewer · report] -- SSE --> API[FastAPI]
  API --> AG[LangGraph agent<br/>SQLite checkpoints]
  AG -- tool calls --> T[Tools]
  AG <--> LLM[(Ollama<br/>gemma4 / qwen3.5)]
  T --> P[Pipeline stages]
  P --> S2B[scan2bim<br/>preprocess · reconstruct · ifc_writer · qa]
  P --> SEG[segmentation<br/>PointNet++ · finetune]
  T --> RAG[rag<br/>Qwen3-Embedding]
  P --> WS[(data/workspace/&lt;project&gt;)]
```

```
src/openscan2bim/
  scan2bim/       cloud I/O, preprocess, reconstruct, ifc_writer, qa
  segmentation/   PointNet++ model, block inference, pseudo-labels, fine-tuning (scan or IFC simulation), labels
  agent/          tools, graph (LangGraph), runner (stream → UI events)
  api/            FastAPI app
  pipeline.py     stages on a project workspace
  viewer.py       binary buffers for the 3D viewer
  rag.py          local document search
frontend/         React + Vite + Tailwind + three.js
checkpoints/      PointNet++ weights: S3DIS-pretrained base, SmartLab scan fine-tuned (default), SmartLab IFC-simulation fine-tuned
tests/            synthetic-room regression tests, API tests
scripts/          agent evaluation
```

## Limitations

- **Openings:** the PointNet++ model rarely predicts doors or windows, so openings come mostly from geometry: gaps in a wall face with wall above them. A gap starting at the floor is a door, one with wall below it a window. Gaps hidden behind objects in front of the wall (boards, shelves, pipes) are rejected, so windows covered by blinds or curtains are not found.
- **Wall thickness:** walls scanned from one side only get the default thickness (0.2 m). This is flagged in the IFC property set and in the report.
- **Geometry:** walls are straight segments along dominant directions. Curved walls, sloped roofs and stairs are not reconstructed yet. Several storeys are detected, but the method was tuned on single-floor indoor scans.
- **Segmentation domain:** quality depends on how close the scan is to the training data (S3DIS). Fine-tuning on the scan itself helps most for walls, ceilings and doors; windows are still not recognised (glass returns few points), so windows come from geometry only. A fine-tuned checkpoint is specific to the building it was trained on.
- **Local models can make mistakes.** Check measurements against the QA report.

## Background

This repository started as *llm_pc_bim*, a proof of concept combining Haystack pipelines, a Gradio chat and PointNet++
segmentation. The 2026 rewrite added the full reconstruction-to-IFC workflow, the agent, the new UI and a CUDA environment.
The earlier code and the original training notebooks are in the git history.
