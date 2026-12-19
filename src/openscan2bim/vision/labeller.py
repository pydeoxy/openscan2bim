"""Lift 2D instance masks from the scanner photos onto the point cloud.

For every reliable station and cube face: segment the photo with text prompts, project the points into the
face, keep the points that are visible (a coarse z-buffer, so a mask on a door does not also label the wall
behind it), and add each mask's score to the class votes of the points under it. Every visible point also
collects an observation weight, so the share of views that called a point "radiator" decides, not a single
confident view. Labelled points are then grouped into 3D clusters per class; clusters too small for their
class are dropped, the rest become candidate objects with an IFC class.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import ndimage

from openscan2bim.segmentation.labels import ALL_CLASS_NAMES
from openscan2bim.vision.e57_images import FaceReader, Station, project_to_face
from openscan2bim.vision.vocab import VOCABULARY, VisionClass

Progress = Callable[[str], None]


@dataclass
class VisionLabels:
    labels: np.ndarray  # (N,) label id from ALL_LABELS, -1 = no vision label
    confidence: np.ndarray  # (N,) winning vote share in [0, 1]
    observed: np.ndarray  # (N,) bool: seen by at least one face
    objects: list[dict] = field(default_factory=list)
    seconds: float = 0.0
    faces: int = 0

    def counts(self) -> dict[str, int]:
        ids, n = np.unique(self.labels[self.labels >= 0], return_counts=True)
        return {ALL_CLASS_NAMES[i]: int(c) for i, c in zip(ids, n)}

    def summary(self) -> str:
        per = {}
        for o in self.objects:
            per[o["label"]] = per.get(o["label"], 0) + 1
        lines = [f"{k}: {v} objects" for k, v in sorted(per.items(), key=lambda kv: -kv[1])]
        return f"{self.observed.mean() * 100:.0f}% of points seen in {self.faces} photos\n" + "\n".join(lines)


def _visible(u, v, depth, size: int, zres: int = 256, rel: float = 0.03, abs_tol: float = 0.04) -> np.ndarray:
    """Points not hidden behind nearer points, from a coarse z-buffer closed with a 3 x 3 minimum filter."""
    s = zres / size
    iu = np.clip((u * s).astype(int), 0, zres - 1)
    iv = np.clip((v * s).astype(int), 0, zres - 1)
    zb = np.full((zres, zres), np.inf, np.float32)
    np.minimum.at(zb, (iv, iu), depth.astype(np.float32))
    zb = ndimage.minimum_filter(zb, size=3)
    return depth <= zb[iv, iu] * (1 + rel) + abs_tol


def label_points(
    xyz: np.ndarray,
    e57_path: str | Path,
    stations: list[Station],
    segmenter,
    vocab: list[VisionClass] = VOCABULARY,
    face_size: int = 1024,
    max_range: float = 12.0,
    min_share: float = 0.25,
    min_votes: float = 0.12,
    progress: Progress = lambda _: None,
) -> VisionLabels:
    """Vision labels for ``xyz`` (points in the E57 frame)."""
    t0 = time.perf_counter()
    classes = sorted({c.label: c for c in vocab}.values(), key=lambda c: c.id)
    col = {c.label: i for i, c in enumerate(classes)}
    n = len(xyz)
    votes = np.zeros((n, len(classes)), np.float32)
    obs = np.zeros(n, np.float32)
    reader = FaceReader(e57_path)
    use = [s for s in stations if s.reliable and s.position is not None]
    nfaces = 0
    for si, st in enumerate(use):
        near = np.flatnonzero(np.linalg.norm(xyz - np.asarray(st.position), axis=1) < max_range)
        pts = xyz[near]
        for face in st.faces:
            u, v, depth = project_to_face(st, face, pts, face_size)
            inside = np.isfinite(u)
            if inside.sum() < 100:
                continue
            idx, u, v, depth = near[inside], u[inside], v[inside], depth[inside]
            vis = _visible(u, v, depth, face_size)
            idx, u, v, depth = idx[vis], u[vis].astype(int), v[vis].astype(int), depth[vis]
            img = reader.read(face, face_size)
            lit = img[v, u].sum(-1) > 0.05  # the scanner's own nadir disc is painted black
            idx, u, v, depth = idx[lit], u[lit], v[lit], depth[lit]
            w = 1.0 / (1.0 + (depth / 5.0) ** 2)  # near views see more detail
            np.add.at(obs, idx, w)
            masks = segmenter(img)
            # one class per pixel: higher-scoring masks win where masks overlap
            lab = np.full((face_size, face_size), -1, np.int16)
            score = np.zeros((face_size, face_size), np.float32)
            for m in sorted(masks, key=lambda m: m.score):
                mask = ndimage.binary_dilation(m.mask, iterations=m.cls.dilate_px) if m.cls.dilate_px else m.mask
                lab[mask] = col[m.cls.label]
                score[mask] = m.score
            hit = lab[v, u] >= 0
            np.add.at(votes, (idx[hit], lab[v[hit], u[hit]]), score[v[hit], u[hit]] * w[hit])
            nfaces += 1
        progress(f"Vision labels: station {si + 1}/{len(use)} ({nfaces} photos)")

    share = votes / np.maximum(obs, 1e-6)[:, None]
    best = share.argmax(1)
    conf = share[np.arange(n), best]
    keep = (conf >= min_share) & (votes[np.arange(n), best] >= min_votes)
    ids = np.array([c.id for c in classes])
    labels = np.where(keep, ids[best], -1).astype(np.int16)
    objects = _objects(xyz, labels, conf, classes)
    return VisionLabels(labels, np.where(keep, conf, 0).astype(np.float32), obs > 0, objects,
                        time.perf_counter() - t0, nfaces)


def _local_floor(xyz: np.ndarray, at: np.ndarray, radius: float = 1.0) -> float:
    near = np.linalg.norm(xyz[:, :2] - at[:2], axis=1) < radius
    return float(np.percentile(xyz[near, 2], 2)) if near.any() else float(xyz[:, 2].min())


def _objects(xyz: np.ndarray, labels: np.ndarray, conf: np.ndarray, classes: list[VisionClass],
             eps: float = 0.06, door_max_lift: float = 0.6) -> list[dict]:
    """Cluster each class into objects; points of clusters below the class's ``min_points`` lose the label.

    Detectors often call a dark, door-sized window a door. A door reaches the floor, so a "door" whose
    bottom is more than ``door_max_lift`` above the floor under it becomes a window.
    """
    import open3d as o3d

    by_label = {c.label: c for c in classes}
    out = []
    for c in classes:
        sel = np.flatnonzero(labels == c.id)
        if len(sel) == 0:
            continue
        pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz[sel].astype(np.float64)))
        cl = np.asarray(pcd.cluster_dbscan(eps=eps, min_points=3))
        for k in range(cl.max() + 1 if len(cl) else 0):
            members = sel[cl == k]
            if len(members) < c.min_points:
                labels[members] = -1
                continue
            p = xyz[members]
            kind = c
            if c.label == "door" and "window" in by_label and \
                    p[:, 2].min() - _local_floor(xyz, p.mean(0)) > door_max_lift:
                kind = by_label["window"]
                labels[members] = kind.id
            out.append({"id": f"{kind.label}-{len(out) + 1}", "label": kind.label, "ifc_class": kind.ifc_class,
                        "points": len(members), "confidence": round(float(conf[members].mean()), 3),
                        "centroid": p.mean(0).round(3).tolist(), "min": p.min(0).round(3).tolist(),
                        "max": p.max(0).round(3).tolist()})
        labels[sel[cl < 0]] = -1
    return out
