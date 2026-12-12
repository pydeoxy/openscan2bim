"""Project workspaces: one folder per conversation holding inputs and every stage's output."""

from __future__ import annotations

import json
import re
import shutil
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

from openscan2bim.config import get_settings

STAGE_FILES = {
    "preprocessed": "preprocessed.npz",
    "segmented": "segmented.npz",
    "model": "model.json",
    "ifc": "model.ifc",
    "qa": "qa.json",
    "plan": "plan.png",
    "report": "report.md",
}
PIPELINE_ORDER = ["preprocessed", "segmented", "model", "ifc", "qa"]


@dataclass
class Project:
    id: str
    title: str = "New project"
    created: float = field(default_factory=time.time)
    updated: float = field(default_factory=time.time)
    inputs: list[dict] = field(default_factory=list)  # {name, path, kind}
    stages: dict[str, dict] = field(default_factory=dict)  # stage -> {path, at, summary}
    settings: dict = field(default_factory=dict)

    # ---- paths ----------------------------------------------------------------------
    @property
    def dir(self) -> Path:
        return get_settings().workspace / self.id

    def path(self, stage: str) -> Path:
        return self.dir / STAGE_FILES[stage]

    @property
    def viewer_dir(self) -> Path:
        d = self.dir / "viewer"
        d.mkdir(parents=True, exist_ok=True)
        return d

    # ---- state ----------------------------------------------------------------------
    def has(self, stage: str) -> bool:
        return stage in self.stages and Path(self.stages[stage]["path"]).exists()

    def mark(self, stage: str, summary: str, path: Path | None = None, **extra) -> None:
        self.stages[stage] = {"path": str(path or self.path(stage)), "at": time.time(), "summary": summary, **extra}
        # Downstream results are stale once an upstream stage is re-run.
        if stage in PIPELINE_ORDER:
            for later in PIPELINE_ORDER[PIPELINE_ORDER.index(stage) + 1:]:
                if later in self.stages:
                    self.stages[later]["stale"] = True
        self.save()

    def latest_input(self, kind: str) -> dict | None:
        return next((i for i in reversed(self.inputs) if i["kind"] == kind), None)

    def add_input(self, src: Path, kind: str, copy: bool = True) -> dict:
        dest_dir = self.dir / "inputs"
        dest_dir.mkdir(parents=True, exist_ok=True)
        name = re.sub(r"[^\w.\- ]", "_", src.name)
        dest = dest_dir / name
        if copy and src.resolve() != dest.resolve():
            shutil.copyfile(src, dest)
        entry = {"name": name, "path": str(dest if copy else src), "kind": kind, "at": time.time()}
        self.inputs = [i for i in self.inputs if i["path"] != entry["path"]] + [entry]
        self.save()
        return entry

    def save(self) -> None:
        self.updated = time.time()
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "project.json").write_text(json.dumps(asdict(self), indent=1), encoding="utf-8")

    def status(self) -> dict:
        return {
            "inputs": [{"name": i["name"], "kind": i["kind"]} for i in self.inputs],
            "stages": {k: {"summary": v["summary"], **({"stale": True} if v.get("stale") else {})}
                       for k, v in self.stages.items()},
        }


def input_kind(name: str) -> str | None:
    ext = Path(name).suffix.lower()
    if ext in {".e57", ".las", ".laz", ".ply", ".pcd", ".xyz", ".xyzrgb", ".pts"}:
        return "pointcloud"
    if ext == ".ifc":
        return "ifc"
    if ext in {".pdf", ".docx", ".txt", ".md"}:
        return "document"
    return None


def create_project(title: str = "New project") -> Project:
    p = Project(id=uuid.uuid4().hex[:12], title=title)
    p.save()
    return p


def load_project(pid: str) -> Project:
    if not re.fullmatch(r"[0-9a-f]{12}", pid):
        raise KeyError(pid)
    f = get_settings().workspace / pid / "project.json"
    if not f.exists():
        raise KeyError(pid)
    return Project(**json.loads(f.read_text(encoding="utf-8")))


def list_projects() -> list[Project]:
    out = []
    for f in get_settings().workspace.glob("*/project.json"):
        try:
            out.append(Project(**json.loads(f.read_text(encoding="utf-8"))))
        except Exception:
            continue
    return sorted(out, key=lambda p: -p.updated)


def delete_project(pid: str) -> None:
    p = load_project(pid)
    shutil.rmtree(p.dir, ignore_errors=True)
