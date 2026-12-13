"""FastAPI backend: projects, uploads, streaming chat (SSE), artifacts, viewer buffers, static UI."""

from __future__ import annotations

import asyncio
import json
import re
import shutil
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from openscan2bim import workspace as ws
from openscan2bim.agent.runner import history, open_agent, stream_turn
from openscan2bim.config import ROOT, get_settings

FRONTEND = ROOT / "frontend" / "dist"
VIEWER_FILES = {"manifest.json", "points.f32", "rgb.u8", "height.u8", "labels.u8", "deviation.u8"}
STAGE_MEDIA = {"plan": "image/png", "report": "text/markdown; charset=utf-8", "ifc": "application/x-step",
               "model": "application/json", "qa": "application/json"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    async with open_agent() as graph:
        app.state.graph = graph
        app.state.locks = {}
        yield


app = FastAPI(title="OpenScan2BIM", lifespan=lifespan)


def _project(pid: str) -> ws.Project:
    try:
        return ws.load_project(pid)
    except KeyError:
        raise HTTPException(404, "Project not found") from None


def _lock(pid: str) -> asyncio.Lock:
    return app.state.locks.setdefault(pid, asyncio.Lock())


# ---- system ---------------------------------------------------------------------------------
@app.get("/api/health")
async def health():
    s = get_settings()
    out = {"ollama": False, "models": [], "gpu": None}
    try:
        import ollama

        listed = await asyncio.to_thread(lambda: ollama.Client(host=s.llm.host).list())
        out["ollama"] = True
        out["models"] = [m.model for m in listed.models]
    except Exception:
        pass
    try:
        import torch

        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            out["gpu"] = {"name": torch.cuda.get_device_name(0), "free_gb": round(free / 1e9, 1),
                          "total_gb": round(total / 1e9, 1)}
    except Exception:
        pass
    return out


@app.get("/api/models")
async def models():
    s = get_settings().llm
    h = await health()
    wanted = [s.model, *s.alternatives]
    return {"default": s.model, "think": s.think,
            "options": [{"id": m, "installed": m in h["models"]} for m in wanted]}


# ---- projects ---------------------------------------------------------------------------------
class NewProject(BaseModel):
    title: str = "New project"


class Rename(BaseModel):
    title: str


@app.get("/api/projects")
def list_projects():
    return [{"id": p.id, "title": p.title, "updated": p.updated} for p in ws.list_projects()]


@app.post("/api/projects")
def create_project(body: NewProject):
    p = ws.create_project(body.title)
    return {"id": p.id, "title": p.title, "updated": p.updated}


@app.get("/api/projects/{pid}")
def get_project(pid: str):
    p = _project(pid)
    files = {k: p.path(k).exists() for k in STAGE_MEDIA}
    return {"id": p.id, "title": p.title, "status": p.status(), "files": files,
            "inputs": [{"name": i["name"], "kind": i["kind"]} for i in p.inputs]}


@app.patch("/api/projects/{pid}")
def rename_project(pid: str, body: Rename):
    p = _project(pid)
    p.title = body.title.strip()[:120] or p.title
    p.save()
    return {"id": p.id, "title": p.title}


@app.delete("/api/projects/{pid}")
async def delete_project(pid: str):
    _project(pid)
    ws.delete_project(pid)
    try:
        await app.state.graph.checkpointer.adelete_thread(pid)
    except Exception:
        pass
    return {"ok": True}


# ---- files ---------------------------------------------------------------------------------
@app.post("/api/projects/{pid}/files")
async def upload(pid: str, files: list[UploadFile]):
    p = _project(pid)
    added = []
    for f in files:
        kind = ws.input_kind(f.filename or "")
        if kind is None:
            raise HTTPException(415, f"Unsupported file type: {f.filename}")
        dest_dir = p.dir / "inputs"
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / re.sub(r"[^\w.\- ]", "_", Path(f.filename).name)
        with dest.open("wb") as out:
            await asyncio.to_thread(shutil.copyfileobj, f.file, out, 8 << 20)
        entry = p.add_input(dest, kind, copy=False)
        added.append({"name": entry["name"], "kind": kind})
    return {"added": added}


class LinkFile(BaseModel):
    path: str


@app.post("/api/projects/{pid}/link")
def link_local_file(pid: str, body: LinkFile):
    """Register a local file without copying it (large scans)."""
    p = _project(pid)
    path = Path(body.path.strip().strip('"'))
    kind = ws.input_kind(path.name)
    if not path.is_file() or kind is None:
        raise HTTPException(400, "Not a supported local file")
    entry = p.add_input(path, kind, copy=False)
    return {"added": [{"name": entry["name"], "kind": kind}]}


@app.get("/api/projects/{pid}/files/{stage}")
def stage_file(pid: str, stage: str):
    p = _project(pid)
    if stage not in STAGE_MEDIA or not p.path(stage).exists():
        raise HTTPException(404, "Not available yet")
    path = p.path(stage)
    name = f"{p.title[:40] or 'model'}{path.suffix}" if stage == "ifc" else path.name
    return FileResponse(path, media_type=STAGE_MEDIA[stage], filename=name if stage == "ifc" else None)


@app.get("/api/projects/{pid}/viewer/{name}")
def viewer_file(pid: str, name: str):
    p = _project(pid)
    ok = name in VIEWER_FILES or (name.endswith((".mesh.f32", ".mesh.u32", ".mesh.json"))
                                   and "/" not in name and "\\" not in name and ".." not in name)
    path = p.dir / "viewer" / name
    if not ok or not path.exists():
        raise HTTPException(404, "Not found")
    return FileResponse(path, media_type="application/json" if name.endswith(".json") else "application/octet-stream",
                        headers={"Cache-Control": "no-cache"})


# ---- chat ---------------------------------------------------------------------------------
class ChatIn(BaseModel):
    message: str
    model: str | None = None
    think: bool | None = None


class ResumeIn(BaseModel):
    approved: bool
    model: str | None = None
    think: bool | None = None


@app.get("/api/projects/{pid}/messages")
async def messages(pid: str):
    _project(pid)
    return await history(app.state.graph, pid)


def _sse(gen):
    async def body():
        async for ev in gen:
            yield f"data: {json.dumps(ev, default=str)}\n\n"

    return StreamingResponse(body(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


async def _locked(pid: str, gen):
    lock = _lock(pid)
    if lock.locked():
        yield {"type": "error", "message": "This conversation is still working on the previous request."}
        return
    async with lock:
        async for ev in gen:
            yield ev


@app.post("/api/projects/{pid}/chat")
async def chat(pid: str, body: ChatIn):
    p = _project(pid)
    if p.title == "New project" and body.message.strip():
        first = body.message.strip().splitlines()[0]
        p.title = first if len(first) <= 60 else first[:60].rsplit(" ", 1)[0] + "…"
        p.save()
    return _sse(_locked(pid, stream_turn(app.state.graph, pid, body.message, model=body.model, think=body.think)))


@app.post("/api/projects/{pid}/resume")
async def resume(pid: str, body: ResumeIn):
    _project(pid)
    return _sse(_locked(pid, stream_turn(app.state.graph, pid, resume={"approved": body.approved},
                                         model=body.model, think=body.think)))


# ---- UI ---------------------------------------------------------------------------------
if FRONTEND.exists():
    app.mount("/assets", StaticFiles(directory=FRONTEND / "assets"), name="assets")

    @app.get("/{path:path}")
    def spa(path: str):
        if path.startswith("api/"):
            raise HTTPException(404, "Not found")
        f = FRONTEND / path
        if path and f.is_file() and FRONTEND in f.resolve().parents:
            return FileResponse(f)
        return FileResponse(FRONTEND / "index.html")
else:
    @app.get("/")
    def no_ui():
        return JSONResponse({"message": "Frontend not built. Run: cd frontend && npm install && npm run build"})
