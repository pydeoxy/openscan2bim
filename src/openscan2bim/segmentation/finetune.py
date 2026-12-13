"""Fine-tune PointNet++ for one building.

``finetune_on_scan`` (used by the app): the real scan, labelled from its own reconstruction
(``pseudo_label.py``). On the SmartLab scan this raises held-out mIoU from 0.44 to 0.56.

``finetune_from_ifc`` (sim-to-real): IFC elements are meshed with IfcOpenShell, surface-sampled with
partial noise, labelled through ``IFC_LABEL_RULES``. On SmartLab it did not beat the S3DIS base model.

Both train on 1 x 1 m full-height blocks of 4096 points with per-block normalised positions and
room-normalised xyz features: the protocol of the S3DIS base checkpoint and of ``predict.segment``.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torch_geometric.transforms as T
from torch.utils.data import Dataset, random_split
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from openscan2bim.segmentation.labels import NAME_TO_ID, NUM_CLASSES
from openscan2bim.segmentation.model import load_model
from openscan2bim.segmentation.predict import _infer_blocks, normalize_block

Progress = Callable[[str], None]

# IFC class -> label. A list holds (name keyword, label) rules tried in order, then a default label.
IFC_LABEL_RULES: dict[str, int | list] = {
    "IfcCovering": [("1125344", NAME_TO_ID["beam"]), NAME_TO_ID["ceiling"]],
    "IfcSlab": [("roof", NAME_TO_ID["ceiling"]), NAME_TO_ID["floor"]],
    "IfcRoof": NAME_TO_ID["ceiling"],
    "IfcStair": NAME_TO_ID["floor"],
    "IfcWall": NAME_TO_ID["wall"],
    "IfcWallStandardCase": NAME_TO_ID["wall"],
    "IfcCurtainWall": NAME_TO_ID["window"],
    "IfcBeam": NAME_TO_ID["beam"],
    "IfcColumn": NAME_TO_ID["column"],
    "IfcWindow": NAME_TO_ID["window"],
    "IfcDoor": NAME_TO_ID["door"],
    "IfcFurnishingElement": [
        ("table", NAME_TO_ID["table"]),
        ("chair", NAME_TO_ID["chair"]),
        ("sofa", NAME_TO_ID["sofa"]),
        ("case", NAME_TO_ID["bookcase"]),
        ("shelf", NAME_TO_ID["bookcase"]),
        ("board", NAME_TO_ID["board"]),
        ("cabinet", NAME_TO_ID["board"]),
        NAME_TO_ID["clutter"],
    ],
    "IfcBuildingElementProxy": [("plaza", NAME_TO_ID["sofa"]), NAME_TO_ID["clutter"]],
    "IfcDistributionElement": NAME_TO_ID["clutter"],
}


def label_for(element) -> int:
    for ifc_class, spec in IFC_LABEL_RULES.items():
        if element.is_a() != ifc_class:
            continue
        if isinstance(spec, int):
            return spec
        name = (element.Name or "").lower()
        default = NAME_TO_ID["clutter"]
        for rule in spec:
            if isinstance(rule, tuple):
                if rule[0] in name:
                    return rule[1]
            else:
                default = rule
        return default
    return -1


def sample_mesh(verts: np.ndarray, faces: np.ndarray, spacing: float, noise_ratio=0.25, noise_fraction=0.2,
                rng: np.random.Generator | None = None) -> np.ndarray:
    """Area-weighted uniform surface sampling (``spacing`` in metres) with noise on a fraction of points."""
    rng = rng or np.random.default_rng()
    tris = verts[faces]
    areas = 0.5 * np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1)
    if areas.sum() <= 0:
        return np.empty((0, 3))
    n = max(int(areas.sum() / spacing**2), 1)
    chosen = tris[rng.choice(len(tris), size=n, p=areas / areas.sum())]
    u, v = rng.random((n, 1)), rng.random((n, 1))
    flip = (u + v) > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    pts = u * chosen[:, 0] + v * chosen[:, 1] + (1 - u - v) * chosen[:, 2]
    k = int(n * noise_fraction)
    if k:
        amp = spacing * noise_ratio
        sel = rng.choice(n, size=k, replace=False)
        pts[sel] += rng.uniform(-amp, amp, size=(k, 3))
    return pts


def simulate_from_ifc(ifc_path: str | Path, spacing: float = 0.01, progress: Progress = print):
    """Return (xyz, labels) sampled from every labelled IFC element with geometry."""
    import ifcopenshell
    import ifcopenshell.geom

    model = ifcopenshell.open(str(ifc_path))
    settings = ifcopenshell.geom.settings()
    settings.set("use-world-coords", True)
    elements = [e for cls in IFC_LABEL_RULES for e in model.by_type(cls, include_subtypes=False)]
    progress(f"Sampling {len(elements)} IFC elements at {spacing * 1000:.0f} mm spacing")
    rng = np.random.default_rng(0)
    xyz, labels = [], []
    for el in elements:
        if el.Representation is None:
            continue
        lab = label_for(el)
        if lab < 0:
            continue
        try:
            shape = ifcopenshell.geom.create_shape(settings, el)
        except Exception:
            continue
        verts = np.asarray(shape.geometry.verts).reshape(-1, 3)
        faces = np.asarray(shape.geometry.faces).reshape(-1, 3)
        pts = sample_mesh(verts, faces, spacing, rng=rng)
        xyz.append(pts)
        labels.append(np.full(len(pts), lab, dtype=np.int16))
    if not xyz:
        raise ValueError("No labelled geometry found in the IFC file.")
    xyz = np.concatenate(xyz)
    return xyz - xyz.min(axis=0), np.concatenate(labels)


def make_blocks(xyz: np.ndarray, labels: np.ndarray, block=1.0, npoints=4096, rng=None):
    """Cut into block³ cells of exactly ``npoints`` points. Features = whole-cloud normalised xyz."""
    rng = rng or np.random.default_rng(0)
    norm = (xyz - xyz.min(0)) / np.where(np.ptp(xyz, 0) == 0, 1, np.ptp(xyz, 0))
    keys = np.floor(xyz / block).astype(np.int64)
    order = np.lexsort(keys.T[::-1])
    keys_sorted = keys[order]
    splits = np.flatnonzero(np.any(np.diff(keys_sorted, axis=0) != 0, axis=1)) + 1
    pos_blocks, feat_blocks, lab_blocks = [], [], []
    for idx in np.split(order, splits):
        if len(idx) < 64:
            continue
        pick = rng.choice(idx, npoints, replace=len(idx) < npoints)
        pos_blocks.append(normalize_block(xyz[pick]))
        feat_blocks.append(norm[pick])
        lab_blocks.append(labels[pick])
    return (np.stack(pos_blocks).astype(np.float32), np.stack(feat_blocks).astype(np.float32),
            np.stack(lab_blocks).astype(np.int64))


class BlockDataset(Dataset):
    def __init__(self, pos, feats, labels, transform=None):
        self.pos, self.feats, self.labels, self.transform = pos, feats, labels, transform

    def __len__(self):
        return len(self.pos)

    def __getitem__(self, i):
        d = Data(pos=torch.from_numpy(self.pos[i]), x=torch.from_numpy(self.feats[i]),
                 y=torch.from_numpy(self.labels[i]))
        return self.transform(d) if self.transform else d


def finetune_from_ifc(
    ifc_path: str | Path,
    base_checkpoint: str | Path,
    out_checkpoint: str | Path,
    epochs: int = 25,
    batch_size: int = 16,
    lr: float = 1e-4,
    progress: Progress = print,
) -> dict:
    from torchmetrics import JaccardIndex

    t0 = time.perf_counter()
    xyz, labels = simulate_from_ifc(ifc_path, progress=progress)
    pos, feats, labs = make_blocks(xyz, labels)
    progress(f"Simulated {len(xyz):,} points -> {len(pos)} training blocks")

    full = BlockDataset(pos, feats, labs)
    n_train = int(0.8 * len(full))
    train_idx, test_idx = random_split(range(len(full)), [n_train, len(full) - n_train],
                                       generator=torch.Generator().manual_seed(0))
    aug = T.Compose([T.RandomJitter(0.01), T.RandomRotate(15, axis=0), T.RandomRotate(15, axis=1),
                     T.RandomRotate(15, axis=2)])
    train_ds = BlockDataset(pos[list(train_idx)], feats[list(train_idx)], labs[list(train_idx)], aug)
    test_ds = BlockDataset(pos[list(test_idx)], feats[list(test_idx)], labs[list(test_idx)])
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(str(base_checkpoint), device)
    model.set_sampler("fps")
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=0.01)
    history = []
    for epoch in range(1, epochs + 1):
        te = time.perf_counter()
        model.train()
        loss_sum = correct = total = 0
        for data in train_loader:
            data = data.to(device)
            opt.zero_grad()
            out = model(data)
            loss = F.nll_loss(out, data.y)
            loss.backward()
            opt.step()
            loss_sum += loss.item()
            correct += out.argmax(1).eq(data.y).sum().item()
            total += data.num_nodes
        model.eval()
        jac = JaccardIndex(num_classes=NUM_CLASSES, task="multiclass").to(device)
        with torch.no_grad():
            for data in test_loader:
                data = data.to(device)
                jac.update(model(data).argmax(-1), data.y)
        row = {"epoch": epoch, "loss": loss_sum / len(train_loader), "acc": correct / total,
               "miou": jac.compute().item(), "seconds": time.perf_counter() - te}
        history.append(row)
        progress(f"Epoch {epoch}/{epochs}  loss {row['loss']:.3f}  acc {row['acc']:.3f}  mIoU {row['miou']:.3f}")

    Path(out_checkpoint).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"epoch": epochs, "model_state_dict": model.state_dict(), "history": history,
                "source_ifc": Path(ifc_path).name}, out_checkpoint)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {"checkpoint": str(out_checkpoint), "history": history, "seconds": time.perf_counter() - t0}


def _val_strip(xyz: np.ndarray, fraction: float) -> np.ndarray:
    """A strip across the longer plan axis, held out from training and used to report accuracy."""
    ax = int(np.argmax(np.ptp(xyz[:, :2], axis=0)))
    return xyz[:, ax] < np.quantile(xyz[:, ax], fraction)


def _iou(pred: np.ndarray, gt: np.ndarray) -> dict[str, float]:
    from openscan2bim.segmentation.labels import CLASS_NAMES

    out = {}
    for k in np.unique(gt[gt >= 0]):
        union = np.sum((pred == k) | (gt == k))
        out[CLASS_NAMES[k]] = float(np.sum((pred == k) & (gt == k)) / union) if union else 0.0
    return out


def finetune_on_scan(
    xyz: np.ndarray,
    labels: np.ndarray,
    base_checkpoint: str | Path,
    out_checkpoint: str | Path,
    epochs: int = 30,
    lr: float = 3e-4,
    xy_shift: float = 1.0,
    val_fraction: float = 0.2,
    blocks_per_epoch: int = 640,
    batch_size: int = 16,
    progress: Progress = print,
    seed: int = 0,
) -> dict:
    """Fine-tune on a labelled real scan (labels -1 = unknown, ignored).

    A strip of ``val_fraction`` of the plan is held out entirely (not even used as context) and scored every
    5 epochs. ``xy_shift`` randomly offsets the room-normalised x/y features per block so the network cannot
    simply memorise where things are in this room and has to use shape and height instead (held-out mIoU on
    SmartLab: 0.48 without, 0.51 with 0.3, 0.56 with 1.0).
    Rare classes are weighted by sqrt(wall points / class points), clipped to [1, 5].
    """
    from torch_geometric.data import Batch

    from openscan2bim.segmentation.labels import CLASS_NAMES

    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    xyz = xyz - xyz.min(axis=0)
    feats = (xyz / np.where(xyz.max(axis=0) == 0, 1, xyz.max(axis=0))).astype(np.float32)
    labels = labels.astype(np.int64)
    val = _val_strip(xyz, val_fraction) if val_fraction > 0 else np.zeros(len(xyz), bool)
    tx, tf, tl = xyz[~val], feats[~val], labels[~val]
    if (tl >= 0).sum() < 10_000:
        raise ValueError("Too few labelled points to fine-tune on.")
    lo, hi = tx[:, :2].min(axis=0), tx[:, :2].max(axis=0)
    order = np.argsort(tx[:, 0])
    sx = tx[order, 0]

    counts = np.bincount(tl[tl >= 0], minlength=NUM_CLASSES).astype(float)
    ref = counts[NAME_TO_ID["wall"]] or counts.max()
    w = np.ones(NUM_CLASSES)
    w[counts > 0] = np.clip(np.sqrt(ref / counts[counts > 0]), 1.0, 5.0)
    for k in ("table", "chair", "sofa", "bookcase", "board"):  # taken over from the previous model: unverified
        w[NAME_TO_ID[k]] = min(w[NAME_TO_ID[k]], 2.0)

    def block(size=1.0, npoints=4096):
        for _ in range(50):
            x0 = rng.uniform(lo[0] - 0.3, hi[0] - size + 0.3)
            y0 = rng.uniform(lo[1] - 0.3, hi[1] - size + 0.3)
            a, b = np.searchsorted(sx, [x0, x0 + size])
            cand = order[a:b]
            idx = cand[(tx[cand, 1] >= y0) & (tx[cand, 1] < y0 + size)]
            if len(idx) >= 500 and (tl[idx] >= 0).mean() > 0.3:
                pick = rng.choice(idx, npoints, replace=len(idx) < npoints)
                f = tf[pick].copy()
                if xy_shift:
                    f[:, :2] += rng.uniform(-xy_shift, xy_shift, 2).astype(np.float32)
                return Data(pos=torch.from_numpy(normalize_block(tx[pick]).astype(np.float32)),
                            x=torch.from_numpy(f), y=torch.from_numpy(tl[pick]))
        raise ValueError("Could not find labelled blocks; is the scan preprocessed and reconstructed?")

    aug = T.Compose([T.RandomJitter(0.01), T.RandomRotate(15, axis=0), T.RandomRotate(15, axis=1),
                     T.RandomRotate(15, axis=2)])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(str(base_checkpoint), device)
    model.set_sampler("fps")
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    weights = torch.tensor(w, dtype=torch.float32, device=device)
    progress(f"Fine-tuning on {int((tl >= 0).sum()):,} labelled scan points; "
             f"{int((labels[val] >= 0).sum()):,} held out for validation")
    history = []
    steps = max(blocks_per_epoch // batch_size, 1)
    for epoch in range(1, epochs + 1):
        te = time.perf_counter()
        model.train()
        loss_sum = 0.0
        for _ in range(steps):
            data = Batch.from_data_list([aug(block()) for _ in range(batch_size)]).to(device)
            opt.zero_grad()
            loss = F.nll_loss(model(data), data.y, weight=weights, ignore_index=-1)
            loss.backward()
            opt.step()
            loss_sum += loss.item()
        sched.step()
        row = {"epoch": epoch, "loss": loss_sum / steps, "seconds": time.perf_counter() - te}
        if val.any() and (epoch % 5 == 0 or epoch == epochs):
            model.eval()
            pred = _infer_blocks(model, xyz, feats, device).argmax(axis=1)
            m = val & (labels >= 0)
            per = _iou(pred[m], labels[m])
            row["val_iou"] = per
            row["miou"] = float(np.mean(list(per.values())))
        history.append(row)
        msg = f"Epoch {epoch}/{epochs}  loss {row['loss']:.3f}"
        if "miou" in row:
            msg += f"  held-out mIoU {row['miou']:.3f}"
        progress(msg)

    Path(out_checkpoint).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"epoch": epochs, "model_state_dict": model.state_dict(), "history": history,
                "source": "real scan, pseudo-labels", "protocol": "blocks",
                "class_names": CLASS_NAMES}, out_checkpoint)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {"checkpoint": str(out_checkpoint), "history": history, "seconds": time.perf_counter() - t0}
