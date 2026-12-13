"""Semantic segmentation inference with PointNet++.

Reproduces the preprocessing the checkpoints were trained with: shift to min corner, 3 cm voxel grid,
per-axis [0, 1] room-normalised xyz as features, and 1 x 1 m full-height blocks of 4096 points whose
positions are normalised per block (the S3DIS protocol). Overlapping blocks vote. Predictions are
transferred back to every input point through its voxel.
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


def normalize_block(pos: np.ndarray) -> np.ndarray:
    """PyG ``NormalizeScale`` as used when the S3DIS checkpoints were trained: centre, then max |coord| = 1."""
    pos = pos - pos.mean(axis=0)
    return pos / (np.abs(pos).max() / 0.999999)


def block_chunks(xyz: np.ndarray, block: float = 1.0, stride: float = 0.5, npoints: int = 4096,
                 rng: np.random.Generator | None = None) -> list[np.ndarray]:
    """Index sets of ``npoints`` covering every point with block x block m full-height columns every ``stride``.

    Columns holding more than ``npoints`` points are split into several random chunks; short chunks are
    padded with other points of the same column.
    """
    rng = rng or np.random.default_rng(0)
    lo, hi = xyz[:, :2].min(axis=0), xyz[:, :2].max(axis=0)
    xs = np.arange(lo[0], max(hi[0] - block, lo[0]) + stride, stride)
    ys = np.arange(lo[1], max(hi[1] - block, lo[1]) + stride, stride)
    order = np.argsort(xyz[:, 0])
    sx = xyz[order, 0]
    chunks = []
    for x0 in xs:
        a, b = np.searchsorted(sx, [x0, x0 + block])
        cand = order[a:b]
        for y0 in ys:
            idx = cand[(xyz[cand, 1] >= y0) & (xyz[cand, 1] < y0 + block)]
            if len(idx) < 100:
                continue
            perm = rng.permutation(idx)
            for k in range(int(np.ceil(len(perm) / npoints))):
                part = perm[k * npoints:(k + 1) * npoints]
                if len(part) < npoints:
                    part = np.concatenate([part, rng.choice(idx, npoints - len(part))])
                chunks.append(part)
    return chunks


@torch.inference_mode()
def _infer_blocks(model, pos: np.ndarray, feats: np.ndarray, device: torch.device, batch: int = 32) -> np.ndarray:
    """Block-wise inference as the checkpoints were trained (S3DIS protocol); overlapping blocks vote."""
    from torch_geometric.data import Batch

    probs = np.zeros((len(pos), NUM_CLASSES), dtype=np.float32)
    hits = np.zeros(len(pos), dtype=np.int32)
    chunks = block_chunks(pos)
    for i in range(0, len(chunks), batch):
        group = chunks[i:i + batch]
        data = Batch.from_data_list([
            Data(pos=torch.from_numpy(normalize_block(pos[c]).astype(np.float32)),
                 x=torch.from_numpy(feats[c].astype(np.float32))) for c in group]).to(device)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            p = model(data).float().exp().cpu().numpy()
        flat = np.concatenate(group)
        np.add.at(probs, flat, p)
        np.add.at(hits, flat, 1)
    return probs / np.maximum(hits, 1)[:, None]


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
    protocol: str = "blocks",
) -> SegmentationResult:
    """Segment ``pc``.

    protocol: "blocks" (default) feeds 1 x 1 m full-height columns of 4096 points with per-block normalised
    positions, the way the S3DIS checkpoints were trained; overlapping columns vote. "whole" feeds the whole
    cloud (or 20 m tiles) at once in metres, the older behaviour. On the SmartLab scan the base checkpoint
    scores mIoU 0.44 with blocks against 0.36 whole.
    sampler / passes apply to "whole" only: "fps" (exact; slow above ~200k points), "random" (fast) or
    "auto" (fps below 150k model points, else random); passes = test-time passes averaged when random.
    """
    t0 = time.perf_counter()
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = load_model(checkpoint, dev)

    xyz = pc.xyz - pc.xyz.min(axis=0)
    down, down_rgb, trace = _voxel_downsample_o3d(xyz, pc.rgb, voxel)
    if protocol == "blocks":
        model.set_sampler("fps")
        col = down_rgb if down_rgb is not None else np.zeros_like(down)
        feats = _normalize_corner(down)
        if model.in_features == 6:
            feats = np.concatenate([col, feats], axis=1)
        probs = _infer_blocks(model, down, feats, dev)
        return _finish(probs, trace, model, dev, t0, len(down))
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
    return _finish(probs, trace, model, dev, t0, len(down))


def _finish(probs: np.ndarray, trace: np.ndarray, model, dev: torch.device, t0: float, n_model: int
            ) -> SegmentationResult:
    down_labels = probs.argmax(axis=1)
    down_conf = probs.max(axis=1)

    # Transfer to every input point through the voxel each one fell into.
    labels = down_labels[trace].astype(np.int16)
    conf = down_conf[trace].astype(np.float32)

    counts = {name: int((labels == i).sum()) for i, name in enumerate(CLASS_NAMES)}
    del model
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return SegmentationResult(labels, conf, counts, time.perf_counter() - t0, n_model, str(dev))
