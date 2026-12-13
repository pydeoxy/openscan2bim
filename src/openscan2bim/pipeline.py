"""Scan-to-BIM stages operating on a project workspace. Each returns a JSON-friendly dict.

ingest -> preprocess -> segment -> reconstruct -> export_ifc -> quality_check
(+ finetune on the scan itself, edit_model, run_full)
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import numpy as np

from openscan2bim.config import get_settings
from openscan2bim.scan2bim import qa as qa_mod
from openscan2bim.scan2bim.cloud import PointCloud, read_point_cloud
from openscan2bim.scan2bim.ifc_writer import write_ifc
from openscan2bim.scan2bim.preprocess import preprocess as preprocess_cloud
from openscan2bim.scan2bim.reconstruct import BuildingModel, ReconstructionParams, reconstruct as reconstruct_model
from openscan2bim.workspace import Project
from openscan2bim import viewer

Progress = Callable[[str], None]


def _noop(_: str) -> None:
    pass


class StageError(RuntimeError):
    """A user-facing error: the message tells the agent what to do next."""


def release_gpu_from_llm(needed_gb: float = 6.5) -> None:
    """Unload Ollama models if the GPU lacks ``needed_gb`` free for a GPU-heavy stage (12 GB is shared)."""
    try:
        import torch

        if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] / 1e9 >= needed_gb:
            return
    except Exception:
        pass
    try:
        import ollama

        client = ollama.Client(host=get_settings().llm.host)
        for m in client.ps().models:
            client.generate(model=m.model, prompt="", keep_alive=0)
    except Exception:
        pass


def _require(project: Project, stage: str, hint: str) -> Path:
    if not project.has(stage):
        raise StageError(hint)
    return Path(project.stages[stage]["path"])


# ------------------------------------------------------------------------------------------
def preprocess(project: Project, voxel: float = 0.02, progress: Progress = _noop) -> dict:
    src = project.latest_input("pointcloud")
    if not src:
        raise StageError("No point cloud in this project. Ask the user to attach an E57/LAS/LAZ/PLY/PCD file.")
    t0 = time.perf_counter()
    progress(f"Reading {src['name']}")
    pc = read_point_cloud(src["path"])
    progress(f"Loaded {len(pc):,} points; downsampling to {voxel * 100:.0f} cm, removing outliers, estimating normals")
    out, rep = preprocess_cloud(pc, voxel=voxel)
    out.save_npz(project.path("preprocessed"))
    viewer.export_points(project, out)
    project.mark("preprocessed", rep.summary(), voxel=voxel)
    return {"summary": rep.summary(), **asdict(rep), "seconds": round(time.perf_counter() - t0, 1)}


def segment(project: Project, checkpoint: str | None = None, progress: Progress = _noop) -> dict:
    from openscan2bim.segmentation.labels import colors_for
    from openscan2bim.segmentation.predict import segment as run_segment

    path = _require(project, "preprocessed", "Run preprocessing first.")
    s = get_settings()
    ckpt = s.checkpoints / (checkpoint or project.settings.get("checkpoint") or s.default_checkpoint)
    if not ckpt.exists():
        raise StageError(f"Checkpoint {ckpt.name} not found. Available: {list_checkpoints()}")
    pc = PointCloud.load_npz(path)
    release_gpu_from_llm(needed_gb=6.0)
    progress(f"Running PointNet++ ({ckpt.name}) on {len(pc):,} points")
    res = run_segment(pc, str(ckpt))
    pc.labels = res.labels
    pc.meta["segmentation_checkpoint"] = ckpt.name
    pc.save_npz(project.path("segmented"))
    viewer.export_layer(project, "labels", colors_for(res.labels))
    project.mark("segmented", f"Segmented with {ckpt.name}", checkpoint=ckpt.name)
    return {"summary": res.summary(), "counts": res.counts, "seconds": round(res.seconds, 1),
            "checkpoint": ckpt.name, "device": res.device}


def reconstruct(project: Project, params: dict | None = None, progress: Progress = _noop) -> dict:
    stage = "segmented" if project.has("segmented") else "preprocessed"
    path = _require(project, stage, "Run preprocessing (and ideally segmentation) first.")
    pc = PointCloud.load_npz(path)
    p = ReconstructionParams(**{**project.settings.get("reconstruction", {}), **(params or {})})
    progress("Detecting storeys, wall faces, openings, slabs and objects")
    t0 = time.perf_counter()
    src = project.latest_input("pointcloud")
    name = Path(src["name"]).stem if src else project.title
    model = reconstruct_model(pc, p, name=name)
    if stage == "preprocessed":
        model.notes.append("Reconstructed without semantic labels.")
    project.path("model").write_text(json.dumps(model.to_dict(), indent=1), encoding="utf-8")
    qa_mod.plan_drawing(pc, model, project.path("plan"))
    project.mark("model", model.summary())
    return {"summary": model.summary(), "notes": model.notes, "seconds": round(time.perf_counter() - t0, 1),
            "storeys": [asdict(s) for s in model.storeys]}


def load_model(project: Project) -> BuildingModel:
    path = _require(project, "model", "No reconstructed model yet. Run reconstruction first.")
    return BuildingModel.from_dict(json.loads(path.read_text(encoding="utf-8")))


def export_ifc(project: Project, progress: Progress = _noop) -> dict:
    model = load_model(project)
    progress("Writing IFC4 with IfcOpenShell")
    res = write_ifc(model, project.path("ifc"))
    progress("Triangulating the IFC for the 3D viewer")
    viewer.export_ifc_mesh(project, project.path("ifc"), "reconstructed")
    project.mark("ifc", f"IFC4 written: {res['counts']}")
    return {"summary": f"IFC4 file written with {res['counts']}", **res}


def quality_check(project: Project, progress: Progress = _noop) -> dict:
    ifc = _require(project, "ifc", "Export the IFC first.")
    stage = "segmented" if project.has("segmented") else "preprocessed"
    pc = PointCloud.load_npz(_require(project, stage, "Run preprocessing first."))
    progress("Measuring scan-to-model deviation")
    rep, dist = qa_mod.deviation_analysis(pc, ifc)
    viewer.export_layer(project, "deviation", qa_mod.deviation_colors(dist))
    model = load_model(project)
    project.path("qa").write_text(json.dumps(qa_mod.qa_to_dict(rep), indent=1), encoding="utf-8")
    qa_mod.write_report(project.path("report"), model, rep,
                        {"inputs": [i["name"] for i in project.inputs],
                         "stages": {k: v["summary"] for k, v in project.stages.items()}})
    project.mark("qa", rep.summary())
    worst = [asdict(e) for e in rep.elements[:5]]
    return {"summary": rep.summary(), "bands": rep.bands, "worst_elements": worst}


def run_full(project: Project, checkpoint: str | None = None, progress: Progress = _noop) -> dict:
    out = {}
    for name, fn in (("preprocess", lambda: preprocess(project, progress=progress)),
                     ("segment", lambda: segment(project, checkpoint, progress=progress)),
                     ("reconstruct", lambda: reconstruct(project, progress=progress)),
                     ("export_ifc", lambda: export_ifc(project, progress=progress)),
                     ("quality_check", lambda: quality_check(project, progress=progress))):
        progress(f"== {name} ==")
        out[name] = fn()["summary"]
    return out


# ------------------------------------------------------------------------------------------
EDITABLE = {"walls": {"thickness", "height", "base", "start", "end"},
            "openings": {"kind", "offset", "width", "sill", "height"},
            "slabs": {"z", "thickness"},
            "elements": {"kind", "center", "size", "yaw"},
            "storeys": {"name", "elevation", "height"}}


def edit_model(project: Project, element_id: str, changes: dict | None = None, delete: bool = False) -> dict:
    """Change attributes of one element (by id, e.g. W3, O1, FS0) or delete it."""
    model = load_model(project)
    for collection, allowed in EDITABLE.items():
        items = getattr(model, collection)
        for i, item in enumerate(items):
            if item.id != element_id:
                continue
            if delete:
                items.pop(i)
                if collection == "walls":
                    model.openings = [o for o in model.openings if o.wall != element_id]
                msg = f"Deleted {element_id}"
            else:
                bad = set(changes or {}) - allowed
                if bad:
                    raise StageError(f"Cannot edit {sorted(bad)} on {collection}; editable: {sorted(allowed)}")
                for k, v in (changes or {}).items():
                    setattr(item, k, v)
                msg = f"Updated {element_id}: {changes}"
            model.notes.append(f"Manual edit: {msg}")
            project.path("model").write_text(json.dumps(model.to_dict(), indent=1), encoding="utf-8")
            project.mark("model", model.summary())
            return {"summary": msg + ". Re-export the IFC to apply it."}
    raise StageError(f"No element with id {element_id}. Use get_model to list ids.")


def finetune(project: Project, epochs: int = 30, progress: Progress = _noop) -> dict:
    """Fine-tune segmentation on this project's own scan, labelled from its reconstruction.

    A design IFC is optional: when attached it is registered to the scan, confirms which faces are walls and
    adds its doors and windows. The new checkpoint becomes the project's; segmentation must be re-run.
    """
    from openscan2bim.scan2bim.register import register_ifc
    from openscan2bim.segmentation.finetune import finetune_on_scan
    from openscan2bim.segmentation.pseudo_label import pseudo_labels

    if not project.has("model"):
        progress("No reconstruction yet: reconstructing first, its geometry provides the training labels")
        reconstruct(project, progress=progress)
    stage = "segmented" if project.has("segmented") else "preprocessed"
    pc = PointCloud.load_npz(_require(project, stage, "Run preprocessing first."))
    model = load_model(project)
    src = project.latest_input("ifc")
    reg = None
    if src:
        progress(f"Registering {src['name']} to the scan")
        floor_z = min(s.elevation for s in model.storeys)
        reg = register_ifc(src["path"], pc, floor_z)
        if reg.fitness < 0.2 or reg.rmse > 0.06:
            progress(f"Registration too weak (fitness {reg.fitness}, rmse {reg.rmse} m); not using the IFC")
            reg = None
    progress("Labelling the scan from the reconstruction")
    labels = pseudo_labels(pc, model, src["path"] if reg else None, reg, teacher=pc.labels)
    s = get_settings()
    out = s.checkpoints / f"finetuned_scan_{project.id}_{time.strftime('%Y%m%d_%H%M')}.pth"
    release_gpu_from_llm(needed_gb=8.0)
    res = finetune_on_scan(pc.xyz, labels, s.checkpoints / s.base_checkpoint, out, epochs=epochs, progress=progress)
    project.settings["checkpoint"] = out.name
    project.save()
    scored = [h for h in res["history"] if "miou" in h]
    score = f" (held-out mIoU {scored[-1]['miou']:.3f})" if scored else ""
    used = f" and {src['name']}" if reg else ""
    return {"summary": f"Fine-tuned {epochs} epochs on this scan's reconstruction{used}{score}. "
                       f"This project now segments with {out.name}; run segmentation again to use it.",
            "checkpoint": out.name, "labelled_points": int((labels >= 0).sum()),
            "registration": None if reg is None else {"fitness": reg.fitness, "rmse_m": reg.rmse,
                                                      "rotation_deg": reg.rotation_deg, "mirrored": reg.mirrored},
            "minutes": round(res["seconds"] / 60, 1)}


def list_checkpoints() -> list[str]:
    return sorted(p.name for p in get_settings().checkpoints.glob("*.pth") if "lora" not in p.name)


# ------------------------------------------------------------------------------------------
# IFC inspection (any IFC: uploaded design model or the reconstructed one)
def _ifc_path(project: Project, which: str) -> Path:
    if which == "reconstructed":
        return _require(project, "ifc", "No reconstructed IFC yet.")
    src = project.latest_input("ifc")
    if not src:
        raise StageError("No IFC attached to this project.")
    return Path(src["path"])


def ifc_summary(project: Project, which: str = "uploaded") -> dict:
    import ifcopenshell

    path = _ifc_path(project, which)
    f = ifcopenshell.open(str(path))
    counts: dict[str, int] = {}
    for e in f.by_type("IfcElement"):
        counts[e.is_a()] = counts.get(e.is_a(), 0) + 1
    storeys = [{"name": s.Name, "elevation": s.Elevation} for s in f.by_type("IfcBuildingStorey")]
    proj = f.by_type("IfcProject")
    return {"file": path.name, "schema": f.schema, "project": proj[0].Name if proj else None,
            "storeys": storeys, "element_counts": dict(sorted(counts.items(), key=lambda x: -x[1]))}


def ifc_query(project: Project, ifc_class: str, which: str = "uploaded", name_contains: str | None = None,
              limit: int = 25) -> dict:
    import ifcopenshell
    import ifcopenshell.util.element as eu

    f = ifcopenshell.open(str(_ifc_path(project, which)))
    try:
        items = f.by_type(ifc_class)
    except RuntimeError:
        raise StageError(f"'{ifc_class}' is not an entity in schema {f.schema}.") from None
    if name_contains:
        items = [e for e in items if name_contains.lower() in (getattr(e, "Name", "") or "").lower()]
    rows = []
    for e in items[:limit]:
        psets = eu.get_psets(e) if hasattr(e, "IsDefinedBy") else {}
        container = eu.get_container(e) if e.is_a("IfcElement") else None
        rows.append({"guid": getattr(e, "GlobalId", None), "name": getattr(e, "Name", None), "class": e.is_a(),
                     "storey": container.Name if container else None,
                     "properties": {k: {pk: pv for pk, pv in v.items() if pk != "id"} for k, v in list(psets.items())[:4]}})
    return {"count": len(items), "shown": len(rows), "items": rows}


def ifc_view(project: Project, which: str = "uploaded") -> dict:
    path = _ifc_path(project, which)
    res = viewer.export_ifc_mesh(project, path, "reconstructed" if which == "reconstructed" else path.stem)
    return {"summary": f"{res['elements']} elements prepared for the 3D viewer."}


def cloud_stats(project: Project) -> dict:
    stage = "segmented" if project.has("segmented") else "preprocessed"
    pc = PointCloud.load_npz(_require(project, stage, "Run preprocessing first."))
    lo, hi = pc.bounds()
    out = {"points": len(pc), "extent_m": np.round(hi - lo, 2).tolist(), "has_color": pc.rgb is not None}
    if pc.labels is not None:
        from openscan2bim.segmentation.labels import CLASS_NAMES

        counts = np.bincount(pc.labels, minlength=len(CLASS_NAMES))
        out["classes"] = {CLASS_NAMES[i]: f"{100 * c / len(pc):.1f}%" for i, c in enumerate(counts) if c}
    return out
