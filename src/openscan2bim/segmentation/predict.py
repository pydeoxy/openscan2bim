"""Semantic segmentation inference with PointNet++.

Reproduces the preprocessing the checkpoints were trained/validated with (shift to min corner,
3 cm voxel grid, per-axis [0, 1] normalised xyz as features, whole-room context). Very large
clouds are split into overlapping XY tiles to bound GPU memory. Predictions are transferred
back to every input point by nearest neighbour.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch
from torch_geometric.data import Data

from openscan2bim.scan2bim.cloud import PointCloud
from openscan2bim.segmentation.labels import CLASS_NAMES, NUM_CLASSES
from openscan2bim.segmentation.model import load_model


@dataclass
class SegmentationResult:
    labels: np.ndarray  # (N,) per input point
    confidence: np.ndarray  # (N,) max softmax prob
    counts: dict[str, int]
    seconds: float
    model_points: int
    device: str

    def summary(self) -> str:
        total = int(sum(self.counts.values()))
        lines = [f"{name}: {n} points ({100 * n / max(total, 1):.1f}%)" for name, n in self.counts.items() if n]
        return "\n".join(lines)


def _normalize_corner(points: np.ndarray) -> np.ndarray:
    shifted = points - points.min(axis=0)
    scale = shifted.max(axis=0)
    scale[scale == 0] = 1
    return shifted / scale


def _voxel_downsample_o3d(xyz: np.ndarray, rgb: np.ndarray | None, voxel: float):
    """Voxel-average (same as open3d voxel_down_sample) plus, for each input point, its voxel index."""
    import open3d as o3d

    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz))
    if rgb is not None:
        pcd.colors = o3d.utility.Vector3dVector(rgb.astype(np.float64))
    down, _, traced = pcd.voxel_down_sample_and_trace(voxel, pcd.get_min_bound(), pcd.get_max_bound())
    trace = np.empty(len(xyz), dtype=np.int64)
    for i, members in enumerate(traced):
        trace[np.asarray(members)] = i
    down_rgb = np.asarray(down.colors, dtype=np.float32) if rgb is not None else None
    return np.asarray(down.points), down_rgb, trace


@torch.inference_mode()
def _infer(model, pos: np.ndarray, feats: np.ndarray, device: torch.device, passes: int = 1) -> np.ndarray:
    data = Data(
        x=torch.from_numpy(feats.astype(np.float32)),
        pos=torch.from_numpy(pos.astype(np.float32)),
        batch=torch.zeros(len(pos), dtype=torch.long),
    ).to(device)
    acc = None
    for _ in range(passes):
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            p = model(data).float().exp()
        acc = p if acc is None else acc + p
    return (acc / passes).cpu().numpy()


def segment(
    pc: PointCloud,
    checkpoint: str,
    voxel: float = 0.03,
    max_points_per_pass: int = 1_200_000,
    tile_size: float = 20.0,
    sampler: str = "auto",
    passes: int = 3,
    device: str | None = None,
) -> SegmentationResult:
    """Segment ``pc``.

    sampler: "fps" (exact, as trained; slow above ~200k points), "random" (fast) or "auto"
    (fps below 150k model points, else random). passes: test-time passes averaged when random.
    """
    t0 = time.perf_counter()
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = load_model(checkpoint, dev)

    xyz = pc.xyz - pc.xyz.min(axis=0)
    down, down_rgb, trace = _voxel_downsample_o3d(xyz, pc.rgb, voxel)
    if sampler == "auto":
        sampler = "fps" if len(down) < 150_000 else "random"
    model.set_sampler(sampler)
    passes = passes if sampler == "random" else 1

    def features(points, rgb):
        norm = _normalize_corner(points)
        if model.in_features == 6:
            col = rgb if rgb is not None else np.zeros_like(norm)
            return np.concatenate([col, norm], axis=1)
        return norm

    probs = np.zeros((len(down), NUM_CLASSES), dtype=np.float32)
    if len(down) <= max_points_per_pass:
        probs = _infer(model, down, features(down, down_rgb), dev, passes)
    else:
        # Overlapping XY tiles; each point takes the prediction from the tile whose centre is nearest.
        overlap = 2.0
        lo, hi = down[:, :2].min(axis=0), down[:, :2].max(axis=0)
        nx, ny = (np.ceil((hi - lo) / tile_size).astype(int)).clip(min=1)
        best = np.full(len(down), np.inf)
        for ix in range(nx):
            for iy in range(ny):
                tmin = lo + np.array([ix, iy]) * tile_size
                tmax = tmin + tile_size
                inside = np.all((down[:, :2] >= tmin - overlap) & (down[:, :2] < tmax + overlap), axis=1)
                idx = np.flatnonzero(inside)
                if len(idx) < 100:
                    continue
                pts = down[idx] - down[idx].min(axis=0)
                p = _infer(model, pts, features(pts, None if down_rgb is None else down_rgb[idx]), dev, passes)
                dist = np.linalg.norm(down[idx, :2] - (tmin + tmax) / 2, axis=1)
                better = dist < best[idx]
                probs[idx[better]] = p[better]
                best[idx[better]] = dist[better]
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    down_labels = probs.argmax(axis=1)
    down_conf = probs.max(axis=1)

    # Transfer to every input point through the voxel each one fell into.
    labels = down_labels[trace].astype(np.int16)
    conf = down_conf[trace].astype(np.float32)

    counts = {name: int((labels == i).sum()) for i, name in enumerate(CLASS_NAMES)}
    del model
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return SegmentationResult(labels, conf, counts, time.perf_counter() - t0, len(down), str(dev))
