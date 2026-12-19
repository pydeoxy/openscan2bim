"""Geometry of the vision labeller: pose search conventions, face projection and occlusion (no models needed)."""

from __future__ import annotations

import math

import numpy as np
import torch

from openscan2bim.vision.e57_images import CloudRenderer, Face, Station, masked_ncc_yaw, project_to_face
from openscan2bim.vision.labeller import _visible

RNG = np.random.default_rng(3)


def textured_room(n: int = 200_000) -> tuple[np.ndarray, np.ndarray]:
    """6 x 4 x 3 m box whose walls carry a random blocky texture, so headings are distinguishable."""
    pts, gray = [], []
    tex = RNG.random((64, 64))
    for axis, val in [(0, 0.0), (0, 6.0), (1, 0.0), (1, 4.0), (2, 0.0), (2, 3.0)]:
        p = RNG.random((n // 6, 3)) * [6, 4, 3]
        p[:, axis] = val
        a, b = [k for k in range(3) if k != axis]
        g = tex[(p[:, a] * 8).astype(int) % 64, (p[:, b] * 8).astype(int) % 64]
        pts.append(p)
        gray.append(g)
    return np.concatenate(pts).astype(np.float32), np.concatenate(gray).astype(np.float32)


def test_pose_search_recovers_heading_and_position():
    xyz, gray = textured_room()
    r = CloudRenderer(xyz, gray, torch.device("cpu"))
    true_pos = np.array([2.0, 1.5, 1.4])
    w, yaw = 256, 40.0
    photo, _ = r.render(torch.tensor(true_pos[None], dtype=torch.float32), w)
    # the scanner frame is the world rotated by yaw: scanner longitude = world longitude + yaw
    photo = torch.roll(photo[0], round(yaw / 360 * w), dims=1)

    others = [true_pos, true_pos + [1.5, 0, 0], true_pos + [0, 1.2, 0.3]]
    cands = torch.tensor(np.stack(others), dtype=torch.float32)
    img, m = r.render(cands, w)
    score, shift = masked_ncc_yaw(photo, img, m)
    assert int(torch.argmax(score)) == 0
    assert abs(int(shift[0]) / w * 360 - yaw) < 360 / w * 1.5


def test_face_projection_matches_station_convention():
    # Identity face rotation: optical axis -Z_cam -> looks straight down in the scanner frame.
    face = Face(0, [1.0, 0.0, 0.0, 0.0], 100, 100, 50.0, 49.5, 49.5)
    st = Station("s", [face], position=[1.0, 2.0, 1.5], yaw_deg=0.0)
    u, v, d = project_to_face(st, face, np.array([[1.0, 2.0, 0.5], [1.0, 2.0, 2.5]]), 100)
    assert abs(u[0] - 49.5) < 1e-6 and abs(v[0] - 49.5) < 1e-6 and abs(d[0] - 1.0) < 1e-9
    assert np.isnan(u[1])  # behind the camera

    # Rotation +90 deg about x turns the optical axis -Z_cam into scanner +y; with a yaw of 90 degrees
    # (world = Rz(-yaw) scanner) the face looks along world +x.
    q = [math.cos(math.pi / 4), math.sin(math.pi / 4), 0.0, 0.0]
    face = Face(0, q, 100, 100, 50.0, 49.5, 49.5)
    st = Station("s", [face], position=[0.0, 0.0, 0.0], yaw_deg=90.0)
    u, v, _ = project_to_face(st, face, np.array([[2.0, 0.0, 0.0], [2.0, 0.0, 0.5]]), 100)
    assert abs(u[0] - 49.5) < 1e-6 and abs(v[0] - 49.5) < 1e-6
    assert v[1] < v[0]  # higher in the world is higher in the image (smaller v)


def test_visibility_hides_points_behind_a_surface():
    u = np.array([50.0, 50.5, 80.0])
    v = np.array([50.0, 50.2, 80.0])
    depth = np.array([2.0, 3.0, 3.0])  # second point is behind the first; third is alone
    vis = _visible(u, v, depth, size=100, zres=50)
    assert vis.tolist() == [True, False, True]
