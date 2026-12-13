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
