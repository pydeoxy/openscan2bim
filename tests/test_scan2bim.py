"""End-to-end checks of preprocess -> reconstruct -> IFC -> QA on a synthetic scan with known geometry.

Room: 8 x 6 m, 3 m high, floor at z = 0. Interior wall at x = 4 (0.15 m thick) with a 1 m wide,
2.1 m high door gap at y = 2..3. Exterior walls are scanned from inside only.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from openscan2bim.scan2bim.cloud import PointCloud, read_point_cloud, write_ply
from openscan2bim.scan2bim.ifc_writer import write_ifc
from openscan2bim.scan2bim.preprocess import preprocess
from openscan2bim.scan2bim.qa import deviation_analysis
from openscan2bim.scan2bim.reconstruct import BuildingModel, reconstruct

RNG = np.random.default_rng(1)
STEP = 0.02


def plane(u0, u1, v0, v1, fn):
    u, v = np.meshgrid(np.arange(u0, u1, STEP), np.arange(v0, v1, STEP))
    pts = fn(u.ravel(), v.ravel())
    return pts + RNG.normal(0, 0.002, pts.shape)


def synthetic_room() -> PointCloud:
    parts = [
        plane(0, 8, 0, 6, lambda u, v: np.c_[u, v, np.zeros_like(u)]),  # floor
        plane(0, 8, 0, 6, lambda u, v: np.c_[u, v, np.full_like(u, 3.0)]),  # ceiling
        plane(0, 8, 0, 3, lambda u, v: np.c_[u, np.zeros_like(u), v]),  # south wall face y=0
        plane(0, 8, 0, 3, lambda u, v: np.c_[u, np.full_like(u, 6.0), v]),  # north y=6
        plane(0, 6, 0, 3, lambda u, v: np.c_[np.zeros_like(u), u, v]),  # west x=0
        plane(0, 6, 0, 3, lambda u, v: np.c_[np.full_like(u, 8.0), u, v]),  # east x=8
    ]
    for x in (3.925, 4.075):  # interior wall faces, door gap y 2..3 below 2.1 m
        face = plane(0, 6, 0, 3, lambda u, v, x=x: np.c_[np.full_like(u, x), u, v])
        door = (face[:, 1] > 2.0) & (face[:, 1] < 3.0) & (face[:, 2] < 2.1)
        parts.append(face[~door])
    xyz = np.concatenate(parts)
    # The interior wall occludes the floor/ceiling under it.
    under = (np.abs(xyz[:, 0] - 4.0) < 0.07) & ((xyz[:, 2] < 0.01) | (xyz[:, 2] > 2.99))
    xyz = xyz[~under]
    # Rotate by 7 degrees and translate, as a real registered scan would be.
    a = np.radians(7)
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    return PointCloud(xyz @ R.T + np.array([100.0, 200.0, 10.0]))


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("room")
    raw = synthetic_room()
    write_ply(raw, tmp / "room.ply")
    pc = read_point_cloud(tmp / "room.ply")
    pre, report = preprocess(pc, voxel=0.03)
    model = reconstruct(pre)
    ifc = write_ifc(model, tmp / "room.ifc")
    return {"raw": raw, "pre": pre, "report": report, "model": model, "ifc": ifc, "tmp": tmp}


def test_alignment_recovers_rotation(result):
    assert abs(abs(result["report"].yaw_correction_deg) % 90 - 7) < 0.5


def test_storey(result):
    (st,) = result["model"].storeys
    assert abs(st.height - 3.0) < 0.06


def test_interior_wall_thickness_measured(result):
    walls = result["model"].walls
    measured = [w for w in walls if w.thickness_measured]
    assert measured, "the double-sided interior wall should be paired"
    w = max(measured, key=lambda w: w.length)
    assert abs(w.thickness - 0.15) < 0.03
    assert abs(w.length - 6.0) < 0.5


def test_exterior_walls(result):
    long_walls = [w for w in result["model"].walls if w.length > 5]
    assert len(long_walls) >= 5  # 4 exterior + interior


def test_door_from_gap(result):
    doors = [o for o in result["model"].openings if o.kind == "door"]
    assert len(doors) == 1
    assert abs(doors[0].width - 1.0) < 0.15


def test_slab_area(result):
    import shapely

    floor = next(s for s in result["model"].slabs if s.kind == "floor")
    area = shapely.Polygon(floor.polygon).area
    assert 46 < area < 56  # 48 m2 interior, plus wall footprint


def test_model_json_roundtrip(result):
    d = result["model"].to_dict()
    again = BuildingModel.from_dict(json.loads(json.dumps(d)))
    assert again.summary() == result["model"].summary()


def test_ifc_valid_and_in_source_frame(result):
    import ifcopenshell
    import ifcopenshell.geom

    f = ifcopenshell.open(result["ifc"]["path"])
    assert f.schema == "IFC4"
    assert len(f.by_type("IfcWall")) >= 5
    assert len(f.by_type("IfcDoor")) == 1
    s = ifcopenshell.geom.settings()
    s.set("use-world-coords", True)
    verts = np.concatenate([np.array(ifcopenshell.geom.create_shape(s, w).geometry.verts).reshape(-1, 3)
                            for w in f.by_type("IfcWall")])
    lo, hi = result["raw"].xyz.min(0), result["raw"].xyz.max(0)
    assert np.all(verts.min(0) > lo - 0.5) and np.all(verts.max(0) < hi + 0.5)


def test_quality_check(result):
    qa, dist = deviation_analysis(result["pre"], result["ifc"]["path"])
    assert qa.coverage > 0.9
    assert qa.median < 0.02


# ---------------------------------------------------------------------------------------------
# Second room: openings classified by sill, occlusion, furniture faces and multi-level floor/ceiling.
# 8 x 6 m, ceiling 3 m. Raised floor (0.22 m) over x 5..8, y 0..3; suspended ceiling (2.6 m) over
# x 0..3, y 3..6. South wall: window x 1..2.2, sill 0.9, head 2.1. North wall: door x 5..6.
# East wall: hidden behind a board 0.1 m in front of it (y 3.5..5, z 0.8..2.0). Free-standing
# cabinet 1.5 x 0.6 x 1.8 m. The room is scanned from inside only.
# ---------------------------------------------------------------------------------------------
def features_room() -> PointCloud:
    raised = lambda x, y: (x > 5) & (y < 3)
    low_ceiling = lambda x, y: (x < 3) & (y > 3)
    floor = plane(0, 8, 0, 6, lambda u, v: np.c_[u, v, np.where(raised(u, v), 0.22, 0.0)])
    ceiling = plane(0, 8, 0, 6, lambda u, v: np.c_[u, v, np.where(low_ceiling(u, v), 2.6, 3.0)])
    step = np.concatenate([plane(0, 3, 0, 0.22, lambda u, v: np.c_[np.full_like(u, 5.0), u, v]),
                           plane(5, 8, 0, 0.22, lambda u, v: np.c_[u, np.full_like(u, 3.0), v])])
    drop = np.concatenate([plane(3, 6, 2.6, 3.0, lambda u, v: np.c_[np.full_like(u, 3.0), u, v]),
                           plane(0, 3, 2.6, 3.0, lambda u, v: np.c_[u, np.full_like(u, 3.0), v])])
    south = plane(0, 8, 0, 3, lambda u, v: np.c_[u, np.zeros_like(u), v])
    south = south[~((south[:, 0] > 1) & (south[:, 0] < 2.2) & (south[:, 2] > 0.9) & (south[:, 2] < 2.1))]
    north = plane(0, 8, 0, 3, lambda u, v: np.c_[u, np.full_like(u, 6.0), v])
    north = north[~((north[:, 0] > 5) & (north[:, 0] < 6) & (north[:, 2] < 2.1))]
    west = plane(0, 6, 0, 3, lambda u, v: np.c_[np.zeros_like(u), u, v])
    east = plane(0, 6, 0, 3, lambda u, v: np.c_[np.full_like(u, 8.0), u, v])
    hidden = (east[:, 1] > 3.5) & (east[:, 1] < 5) & (east[:, 2] > 0.8) & (east[:, 2] < 2.0)
    east = east[~hidden]
    board = plane(3.5, 5, 0.8, 2.0, lambda u, v: np.c_[np.full_like(u, 7.9), u, v])
    x0, x1, y0, y1, h = 1.5, 3.0, 4.2, 4.8, 1.8  # cabinet (inside the suspended-ceiling area, away from walls)
    cabinet = np.concatenate([
        plane(x0, x1, 0, h, lambda u, v: np.c_[u, np.full_like(u, y0), v]),
        plane(x0, x1, 0, h, lambda u, v: np.c_[u, np.full_like(u, y1), v]),
        plane(y0, y1, 0, h, lambda u, v: np.c_[np.full_like(u, x0), u, v]),
        plane(y0, y1, 0, h, lambda u, v: np.c_[np.full_like(u, x1), u, v]),
        plane(x0, x1, y0, y1, lambda u, v: np.c_[u, v, np.full_like(u, h)])])
    xyz = np.concatenate([floor, ceiling, step, drop, south, north, west, east, board, cabinet])
    under_cabinet = (xyz[:, 0] > x0) & (xyz[:, 0] < x1) & (xyz[:, 1] > y0) & (xyz[:, 1] < y1) & (xyz[:, 2] < 0.01)
    return PointCloud(xyz[~under_cabinet])


@pytest.fixture(scope="module")
def features(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("features")
    pre, _ = preprocess(features_room(), voxel=0.03, align=False)
    model = reconstruct(pre)
    ifc = write_ifc(model, tmp / "features.ifc")
    return {"pre": pre, "model": model, "ifc": ifc}


def _wall_near(model, axis: int, value: float):
    return [w for w in model.walls if abs(w.start[axis] - w.end[axis]) < 0.05 and abs(w.start[axis] - value) < 0.25]


def _shift(model):
    """Preprocessing centres the cloud; walls are compared in that frame."""
    return np.array(model.to_source)[:3, 3]


def test_window_classified_by_sill(features):
    m = features["model"]
    oy = -_shift(m)[1]  # y of the south wall face in the centred frame
    south = _wall_near(m, 1, oy - 0.1)
    assert south, "south wall missing"
    wins = [o for o in m.openings if o.kind == "window" and o.wall in {w.id for w in south}]
    assert len(wins) == 1
    assert abs(wins[0].sill - 0.9) < 0.15 and abs(wins[0].width - 1.2) < 0.15 and abs(wins[0].height - 1.2) < 0.2


def test_door_and_no_opening_behind_board(features):
    m = features["model"]
    sx, sy, _ = -_shift(m)
    north = {w.id for w in _wall_near(m, 1, sy + 6.1)}
    east = {w.id for w in _wall_near(m, 0, sx + 8.1)}
    doors = [o for o in m.openings if o.kind == "door"]
    assert len(doors) == 1 and doors[0].wall in north and abs(doors[0].width - 1.0) < 0.15
    assert not [o for o in m.openings if o.wall in east], "a gap hidden behind a board is not an opening"


def test_furniture_face_is_not_a_wall(features):
    m = features["model"]
    sx, sy, _ = -_shift(m)
    for w in m.walls:  # no wall may run through the cabinet
        mid = (np.add(w.start, w.end) / 2) - [sx, sy]
        assert not (1.3 < mid[0] < 3.2 and 4.0 < mid[1] < 5.0), w


def test_raised_floor_and_suspended_ceiling(features):
    import shapely

    m = features["model"]
    base = m.storeys[0].elevation
    raised = [s for s in m.slabs if s.role == "raised"]
    low = [s for s in m.slabs if s.role == "suspended"]
    assert len(raised) == 1 and abs(raised[0].z - base - 0.22) < 0.03
    assert 7 < shapely.Polygon(raised[0].polygon).area < 11  # 3 x 3 m
    assert len(low) == 1 and abs(low[0].z - base - 2.6) < 0.03
    assert 7 < shapely.Polygon(low[0].polygon).area < 11


def test_ifc_has_window_and_extra_slabs(features):
    import ifcopenshell

    f = ifcopenshell.open(features["ifc"]["path"])
    assert len(f.by_type("IfcWindow")) == 1
    assert len(f.by_type("IfcSlab")) == 2 and len(f.by_type("IfcCovering")) == 2
    assert len(f.by_type("IfcSpace")) == 1


def test_quality_check_reverse_support(features):
    qa, _ = deviation_analysis(features["pre"], features["ifc"]["path"])
    assert 0.3 < qa.model_support <= 1.0
    assert "backed by scan points" in qa.summary()
    walls = [e for e in qa.elements if e.ifc_class == "IfcWall"]
    assert walls and all(e.support > 0.2 for e in walls)


def test_pseudo_labels_from_reconstruction(features):
    from openscan2bim.segmentation.labels import NAME_TO_ID as ID
    from openscan2bim.segmentation.pseudo_label import pseudo_labels

    pc, m = features["pre"], features["model"]
    lab = pseudo_labels(pc, m)
    sx, sy, _ = -_shift(m)
    x, y, z = pc.xyz[:, 0] - sx, pc.xyz[:, 1] - sy, pc.xyz[:, 2] - m.storeys[0].elevation
    raised = (x > 5.3) & (x < 7.7) & (y > 0.3) & (y < 2.7) & (np.abs(z - 0.22) < 0.02)
    low = (x > 0.3) & (x < 2.7) & (y > 3.3) & (y < 4.0) & (np.abs(z - 2.6) < 0.02)
    assert (lab[raised] == ID["floor"]).mean() > 0.9
    assert (lab[low] == ID["ceiling"]).mean() > 0.9
    west = (np.abs(x) < 0.02) & (z > 0.5) & (z < 2.5)
    assert (lab[west] == ID["wall"]).mean() > 0.9
    window_frame = (np.abs(y) < 0.02) & (x > 1.0) & (x < 2.2) & (z > 0.5) & (z < 0.85)  # sill wall below window
    assert (lab[window_frame] == ID["wall"]).mean() > 0.5
    cabinet = (x > 1.48) & (x < 3.02) & (y > 4.18) & (y < 4.82) & (z > 0.3) & (z < 1.7)  # its side faces
    assert (lab[cabinet] == ID["clutter"]).mean() > 0.9
    assert ((lab >= 0).mean()) > 0.6


def test_register_ifc_to_scan(features):
    from scipy.spatial import cKDTree

    from openscan2bim.scan2bim.register import ifc_wall_samples, register_ifc

    pc, m = features["pre"], features["model"]
    reg = register_ifc(features["ifc"]["path"], pc, m.storeys[0].elevation)
    assert reg.fitness > 0.3 and reg.rmse < 0.03
    walls = reg.apply(ifc_wall_samples(features["ifc"]["path"]))
    vertical = pc.xyz[np.abs(pc.normals[:, 2]) < 0.3]
    d, _ = cKDTree(vertical[:, :2]).query(walls[:, :2], k=1)
    # The inner face of every wall lands on the scan; outer faces and tops are 0.2 m away by construction.
    assert (d < 0.03).mean() > 0.3
