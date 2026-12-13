"""Training labels for a real scan, taken from its own reconstruction (and the design IFC when there is one).

Only points the geometry is sure about get a label; the rest stay -1 and are ignored in training:
  floor / ceiling  horizontal points on the reconstructed floor and ceiling levels (raised floors and
                   suspended ceilings inside their regions)
  wall             vertical points on a reconstructed wall face; with a registered design IFC the point must
                   also lie near a design wall, which drops furniture faces
  door / window    points inside reconstructed openings and, with a design IFC, inside its doors and windows
  clutter          points well away from walls, floor and ceiling; where the current model calls one of
                   those points furniture (table, chair, ...), that label is kept
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from openscan2bim.scan2bim.cloud import PointCloud
from openscan2bim.scan2bim.reconstruct import BuildingModel
from openscan2bim.segmentation.labels import NAME_TO_ID

ID = NAME_TO_ID
FURNITURE = [ID[k] for k in ("table", "chair", "sofa", "bookcase", "board")]


def _boxes_from_model(model: BuildingModel):
    walls = {w.id: w for w in model.walls}
    for o in model.openings:
        w = walls.get(o.wall)
        if w is None:
            continue
        s = np.array(w.start)
        d = (np.array(w.end) - s) / max(w.length, 1e-9)
        yield o.kind, s + d * o.offset, d, o.width, w.base + o.sill, o.height, w.thickness / 2 + 0.08


def _boxes_from_ifc(ifc_path, registration):
    import ifcopenshell
    import ifcopenshell.geom

    settings = ifcopenshell.geom.settings()
    settings.set("use-world-coords", True)
    f = ifcopenshell.open(str(ifc_path))
    for cls, kind in (("IfcDoor", "door"), ("IfcWindow", "window")):
        for el in f.by_type(cls):
            try:
                v = np.asarray(ifcopenshell.geom.create_shape(settings, el).geometry.verts).reshape(-1, 3)
            except Exception:  # noqa: BLE001 - skip elements IfcOpenShell cannot mesh
                continue
            v = registration.apply(v)
            lo, hi = v.min(0), v.max(0)
            ext = hi - lo
            ax = 0 if ext[0] >= ext[1] else 1
            start = lo[:2].copy()
            start[1 - ax] = (lo[1 - ax] + hi[1 - ax]) / 2
            # Blinds and curtains hang in front of the glass, so windows get a deeper box.
            depth = ext[1 - ax] / 2 + (0.15 if kind == "window" else 0.06)
            yield kind, start, np.eye(2)[ax], ext[ax], lo[2], ext[2], depth


def pseudo_labels(pc: PointCloud, model: BuildingModel, design_ifc=None, registration=None,
                  teacher: np.ndarray | None = None) -> np.ndarray:
    """Per-point labels (-1 = unknown) for ``pc`` in the frame of ``model`` (the preprocessed frame)."""
    import shapely

    if pc.normals is None:
        raise ValueError("Run preprocessing first (normals are required).")
    xyz, n = pc.xyz, pc.normals
    lab = np.full(len(xyz), -1, dtype=np.int64)
    floor = np.zeros(len(xyz), bool)
    ceil = np.zeros(len(xyz), bool)
    for st in model.storeys:
        z = xyz[:, 2] - st.elevation
        floor |= (n[:, 2] > 0.85) & (np.abs(z) < 0.04)
        ceil |= (n[:, 2] < -0.85) & (np.abs(z - st.height) < 0.04)
    for s in model.slabs:
        if s.role == "main":
            continue
        band = np.abs(xyz[:, 2] - s.z) < 0.04
        inside = shapely.contains_xy(shapely.Polygon(s.polygon), xyz[:, 0], xyz[:, 1])
        if s.kind == "floor":
            floor |= band & inside & (n[:, 2] > 0.85)
        else:
            ceil |= band & inside & (n[:, 2] < -0.85)
    lab[floor] = ID["floor"]
    lab[ceil] = ID["ceiling"]

    d_design = None
    if design_ifc is not None and registration is not None:
        from openscan2bim.scan2bim.register import ifc_wall_samples

        d_design, _ = cKDTree(registration.apply(ifc_wall_samples(design_ifc))).query(xyz, k=1, workers=-1)

    wall = np.zeros(len(xyz), bool)
    near_wall = np.zeros(len(xyz), bool)
    for w in model.walls:
        s = np.array(w.start)
        d = (np.array(w.end) - s) / max(w.length, 1e-9)
        nrm = np.array([-d[1], d[0]])
        rel = xyz[:, :2] - s
        t, o = rel @ d, np.abs(rel @ nrm)
        z = xyz[:, 2] - w.base
        inside = (t > -0.05) & (t < w.length + 0.05) & (z > 0.03) & (z < w.height - 0.03)
        near_wall |= inside & (o < w.thickness / 2 + 0.15)
        wall |= inside & (np.abs(o - w.thickness / 2) < 0.04) & (np.abs(n[:, :2] @ nrm) > 0.8)
    if d_design is not None:
        wall &= d_design < 0.2  # the design confirms it is a wall, not a cabinet face
    lab[wall & (lab < 0)] = ID["wall"]

    boxes = list(_boxes_from_model(model))
    if design_ifc is not None and registration is not None:
        boxes += list(_boxes_from_ifc(design_ifc, registration))
    for kind, start, d, width, z0, height, depth in boxes:
        rel = xyz[:, :2] - start
        t, o = rel @ d, np.abs(rel @ np.array([-d[1], d[0]]))
        floor_z = min((st.elevation for st in model.storeys), key=lambda e: abs(e - z0), default=z0)
        inb = (t > 0) & (t < width) & (xyz[:, 2] > max(z0, floor_z + 0.04)) & (xyz[:, 2] < z0 + height) & (o < depth)
        lab[inb & ~floor & ~ceil] = ID[kind]

    in_room = np.zeros(len(xyz), bool)
    for st in model.storeys:
        z = xyz[:, 2] - st.elevation
        in_room |= (z > 0.08) & (z < st.height - 0.15)
    away = ~near_wall & (lab < 0) & in_room
    if d_design is not None:
        away &= d_design > 0.25
    if teacher is not None:
        furn = np.isin(teacher, FURNITURE)
        lab[away] = np.where(furn[away], teacher[away], ID["clutter"])
    else:
        lab[away] = ID["clutter"]
    return lab
