"""Binary exports for the browser 3D viewer (three.js).

Points:  viewer/points.f32  (N x 3 float32, source frame minus ``origin``)
         viewer/<layer>.u8  (N x 3 uint8 colours) for layers rgb | labels | deviation
IFC:     viewer/<name>.mesh.f32 / .mesh.u32 / .mesh.json (positions, indices, per-element ranges)
manifest viewer/manifest.json describes what exists, so the UI can offer layer toggles.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from openscan2bim.config import get_settings
from openscan2bim.scan2bim.cloud import PointCloud
from openscan2bim.workspace import Project

IFC_COLORS = {
    "IfcWall": (0.82, 0.82, 0.80), "IfcSlab": (0.65, 0.65, 0.62), "IfcCovering": (0.92, 0.92, 0.88),
    "IfcDoor": (0.62, 0.42, 0.25), "IfcWindow": (0.45, 0.70, 0.90), "IfcColumn": (0.75, 0.70, 0.60),
    "IfcBeam": (0.75, 0.65, 0.50), "IfcFurniture": (0.80, 0.55, 0.30), "IfcFurnishingElement": (0.80, 0.55, 0.30),
    "IfcSpace": (0.55, 0.75, 0.95),
}


def _manifest(project: Project) -> dict:
    f = project.viewer_dir / "manifest.json"
    return json.loads(f.read_text()) if f.exists() else {"origin": None, "points": None, "layers": [], "meshes": []}


def _save_manifest(project: Project, m: dict) -> None:
    (project.viewer_dir / "manifest.json").write_text(json.dumps(m, indent=1))


def _source_xyz(pc: PointCloud) -> np.ndarray:
    xyz = pc.xyz
    if pc.meta.get("to_source"):
        T = np.array(pc.meta["to_source"])
        xyz = xyz @ T[:3, :3].T + T[:3, 3]
    return xyz


def export_points(project: Project, pc: PointCloud) -> dict:
    """(Re)write the point buffer from the preprocessed cloud; sets the shared origin and sample."""
    n_max = get_settings().viewer_max_points
    rng = np.random.default_rng(0)
    idx = np.sort(rng.choice(len(pc), n_max, replace=False)) if len(pc) > n_max else np.arange(len(pc))
    np.save(project.viewer_dir / "sample_idx.npy", idx)
    xyz = _source_xyz(pc)[idx]
    old = _manifest(project)
    origin = old["origin"] or np.floor(xyz.min(axis=0)).tolist()  # keep a shared origin with meshes
    (xyz - origin).astype(np.float32).tofile(project.viewer_dir / "points.f32")
    m = {"origin": origin, "points": int(len(idx)), "layers": [], "meshes": old["meshes"]}
    _save_manifest(project, m)
    if pc.rgb is not None:
        export_layer(project, "rgb", pc.rgb)
    else:
        z = pc.xyz[:, 2]
        t = (z - z.min()) / max(np.ptp(z), 1e-6)
        export_layer(project, "height", np.column_stack([t, 0.4 + 0.3 * t, 1 - t]))
    return m


def export_layer(project: Project, name: str, colors: np.ndarray) -> None:
    """Colours for every point of the preprocessed cloud (the viewer sample is taken here)."""
    idx = np.load(project.viewer_dir / "sample_idx.npy")
    c = np.clip(np.asarray(colors)[idx] * 255, 0, 255).astype(np.uint8)
    c.tofile(project.viewer_dir / f"{name}.u8")
    m = _manifest(project)
    m["layers"] = [layer for layer in m["layers"] if layer != name] + [name]
    _save_manifest(project, m)


def export_ifc_mesh(project: Project, ifc_path: str | Path, name: str) -> dict:
    import ifcopenshell
    import ifcopenshell.geom

    f = ifcopenshell.open(str(ifc_path))
    settings = ifcopenshell.geom.settings()
    settings.set("use-world-coords", True)
    m = _manifest(project)
    origin = np.array(m["origin"]) if m["origin"] is not None else None
    positions, indices, elements = [], [], []
    v_off = i_off = 0
    it = ifcopenshell.geom.iterator(settings, f, num_threads=max(1, (os.cpu_count() or 2) - 2),
                                    exclude=f.by_type("IfcOpeningElement") + f.by_type("IfcSpace"))
    if it.initialize():
        while True:
            shape = it.get()
            el = f.by_id(shape.id)
            v = np.asarray(shape.geometry.verts, dtype=np.float64).reshape(-1, 3)
            t = np.asarray(shape.geometry.faces, dtype=np.uint32).reshape(-1, 3)
            if len(v) and len(t):
                if origin is None:
                    origin = np.floor(v.min(axis=0))
                positions.append((v - origin).astype(np.float32))
                indices.append(t + v_off)
                cls = el.is_a()
                color = next((c for k, c in IFC_COLORS.items() if el.is_a(k)), (0.7, 0.7, 0.7))
                elements.append({"guid": el.GlobalId, "name": el.Name or "", "class": cls,
                                 "start": i_off, "count": int(t.size), "color": color})
                v_off += len(v)
                i_off += int(t.size)
            if not it.next():
                break
    if origin is not None and m["origin"] is None:
        m["origin"] = origin.tolist()
    safe = "".join(ch if ch.isalnum() else "_" for ch in name)
    np.concatenate(positions).tofile(project.viewer_dir / f"{safe}.mesh.f32") if positions else None
    np.concatenate(indices).astype(np.uint32).tofile(project.viewer_dir / f"{safe}.mesh.u32") if indices else None
    (project.viewer_dir / f"{safe}.mesh.json").write_text(json.dumps({"elements": elements}))
    m["meshes"] = [x for x in m["meshes"] if x["id"] != safe] + [
        {"id": safe, "name": name, "elements": len(elements), "triangles": i_off // 3}]
    _save_manifest(project, m)
    return {"id": safe, "elements": len(elements)}
