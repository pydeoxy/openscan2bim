"""Quality assurance: scan-vs-model deviation, LOA classification, plan drawing, Markdown report."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from openscan2bim.scan2bim.cloud import PointCloud
from openscan2bim.scan2bim.reconstruct import BuildingModel

# USIBD Level of Accuracy bands (upper bound of the 95% deviation, metres).
LOA_BANDS = [("LOA50", 0.001), ("LOA40", 0.005), ("LOA30", 0.015), ("LOA20", 0.05), ("LOA10", math.inf)]


@dataclass
class ElementDeviation:
    guid: str
    name: str
    ifc_class: str
    points: int
    mean: float
    p95: float
    loa: str
    support: float = 1.0  # share of the element's surface with a scan point within 5 cm


@dataclass
class QAReport:
    points_compared: int
    coverage: float  # share of scan points within the association distance of the model
    mean: float
    median: float
    p95: float
    loa: str
    bands: dict[str, float]  # share of points per LOA band
    elements: list[ElementDeviation]
    model_support: float = 1.0  # share of the model surface with a scan point within 5 cm (reverse check)
    unsupported: list[str] = field(default_factory=list)  # elements with almost no scan evidence

    def summary(self) -> str:
        text = (f"{self.points_compared:,} scan points compared; {100 * self.coverage:.1f}% explained by the model. "
                f"Deviation mean {1000 * self.mean:.1f} mm, median {1000 * self.median:.1f} mm, "
                f"95th pct {1000 * self.p95:.1f} mm -> overall {self.loa}. "
                f"{100 * self.model_support:.0f}% of the model surface is backed by scan points")
        if self.unsupported:
            text += f"; no scan evidence for {', '.join(self.unsupported[:8])}"
        return text + "."


def _loa(p95: float) -> str:
    return next(name for name, ub in LOA_BANDS if p95 <= ub)


def _sample_ifc(ifc_path: str | Path, spacing: float = 0.02):
    """Surface samples (source frame) with the index of the element they belong to."""
    import ifcopenshell
    import ifcopenshell.geom

    from openscan2bim.segmentation.finetune import sample_mesh

    f = ifcopenshell.open(str(ifc_path))
    settings = ifcopenshell.geom.settings()
    settings.set("use-world-coords", True)
    pts, owner, elements = [], [], []
    rng = np.random.default_rng(0)
    for e in f.by_type("IfcElement"):
        if e.is_a("IfcOpeningElement") or not e.Representation:
            continue
        try:
            shape = ifcopenshell.geom.create_shape(settings, e)
        except Exception:
            continue
        v = np.asarray(shape.geometry.verts).reshape(-1, 3)
        t = np.asarray(shape.geometry.faces).reshape(-1, 3)
        s = sample_mesh(v, t, spacing, noise_fraction=0.0, rng=rng)
        if len(s):
            pts.append(s)
            owner.append(np.full(len(s), len(elements)))
            elements.append(e)
    return np.concatenate(pts), np.concatenate(owner), elements


def deviation_analysis(pc: PointCloud, ifc_path: str | Path, max_distance: float = 0.3,
                       max_points: int = 400_000) -> tuple[QAReport, np.ndarray]:
    """Distances from scan points (source frame) to the model surface. Returns report + per-point distance."""
    xyz = all_xyz = pc.xyz
    if pc.labels is not None:  # compare only points of classes the model represents
        from openscan2bim.segmentation.labels import NAME_TO_ID

        keep = np.isin(pc.labels, [NAME_TO_ID[n] for n in ("ceiling", "floor", "wall", "beam", "column", "window",
                                                          "door", "table", "chair", "sofa", "bookcase", "board")])
        xyz = xyz[keep]
    if pc.meta.get("to_source"):
        T = np.array(pc.meta["to_source"])
        xyz = xyz @ T[:3, :3].T + T[:3, 3]
        all_xyz = all_xyz @ T[:3, :3].T + T[:3, 3]
    samples, owner, elements = _sample_ifc(ifc_path)
    # Reverse check over every scan point: model surface that nothing in the scan supports is invented.
    # Walls are scanned from one side only, so about half of an exterior wall's surface is unsupported.
    back, _ = cKDTree(all_xyz).query(samples, k=1, distance_upper_bound=0.05, workers=-1)
    backed = np.isfinite(back)
    dist, idx = cKDTree(samples).query(xyz, k=1, distance_upper_bound=max_distance, workers=-1)
    associated = np.isfinite(dist)
    d = dist[associated]
    if len(d) > max_points:
        d = np.random.default_rng(0).choice(d, max_points, replace=False)
    if len(d) == 0:
        raise ValueError("No scan points lie near the model; check that both share a coordinate frame.")
    p95 = float(np.percentile(d, 95))
    bands, prev = {}, -1.0
    for name, ub in sorted(LOA_BANDS, key=lambda b: b[1]):  # finest band first
        bands[name] = round(float(((d > prev) & (d <= ub)).mean()), 4)
        prev = ub

    per = []
    own = owner[idx[associated]]
    dd = dist[associated]
    support = np.bincount(owner, weights=backed, minlength=len(elements)) / np.maximum(
        np.bincount(owner, minlength=len(elements)), 1)
    unsupported = [e.Name or e.GlobalId for i, e in enumerate(elements)
                   if support[i] < 0.1 and not e.is_a("IfcDoor") and not e.is_a("IfcWindow")]
    for i, e in enumerate(elements):
        m = own == i
        if m.sum() < 20:
            continue
        p = float(np.percentile(dd[m], 95))
        per.append(ElementDeviation(e.GlobalId, e.Name or "", e.is_a(), int(m.sum()),
                                    round(float(dd[m].mean()), 4), round(p, 4), _loa(p), round(float(support[i]), 3)))
    per.sort(key=lambda x: -x.p95)
    report = QAReport(len(xyz), round(float(associated.mean()), 4), round(float(d.mean()), 4),
                      round(float(np.median(d)), 4), round(p95, 4), _loa(p95), bands, per,
                      round(float(backed.mean()), 4), unsupported)
    full = np.where(associated, dist, np.nan).astype(np.float32)
    if pc.labels is not None:
        out = np.full(len(pc), np.nan, dtype=np.float32)
        out[keep] = full
        full = out
    return report, full


def deviation_colors(dist: np.ndarray, vmax: float = 0.05) -> np.ndarray:
    """Green (0) -> yellow -> red (>= vmax); grey for points not explained by the model."""
    t = np.clip(np.nan_to_num(dist, nan=-1) / vmax, 0, 1)
    rgb = np.column_stack([np.clip(2 * t, 0, 1), np.clip(2 - 2 * t, 0, 1), np.zeros_like(t)])
    rgb[np.isnan(dist)] = 0.55
    return rgb.astype(np.float32)


def plan_drawing(pc: PointCloud | None, model: BuildingModel, path: str | Path, storey: str | None = None) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    st = next((s for s in model.storeys if s.id == storey), model.storeys[0] if model.storeys else None)
    fig, ax = plt.subplots(figsize=(10, 10))
    if pc is not None and st is not None:
        z = pc.xyz[:, 2]
        band = (z > st.elevation + 0.9) & (z < st.elevation + 1.4)
        P = pc.xyz[band][:: max(1, band.sum() // 150_000)]
        ax.scatter(P[:, 0], P[:, 1], s=0.08, c="#9a9a9a", linewidths=0)
    for s in model.slabs:
        if s.kind == "floor" and (st is None or s.storey == st.id):
            q = np.array(s.polygon + [s.polygon[0]])
            ax.plot(q[:, 0], q[:, 1], color="#6b8e23", lw=1, ls="--")
    for w in model.walls:
        if st is not None and w.storey != st.id:
            continue
        s, e = np.array(w.start), np.array(w.end)
        d = (e - s) / max(w.length, 1e-9)
        n = np.array([-d[1], d[0]]) * w.thickness / 2
        q = np.array([s + n, e + n, e - n, s - n, s + n])
        ax.fill(q[:, 0], q[:, 1], color="#3b6ea8" if w.thickness_measured else "#d9822b", alpha=0.75, lw=0)
        ax.annotate(w.id, (s + e) / 2, fontsize=7, ha="center", va="center")
    for o in model.openings:
        w = next((x for x in model.walls if x.id == o.wall), None)
        if w is None or (st is not None and w.storey != st.id):
            continue
        s = np.array(w.start)
        d = (np.array(w.end) - s) / max(w.length, 1e-9)
        a, b = s + d * o.offset, s + d * (o.offset + o.width)
        ax.plot([a[0], b[0]], [a[1], b[1]], color="#c0392b" if o.kind == "door" else "#17a2b8", lw=5)
    for el in model.elements:
        if st is not None and el.storey != st.id:
            continue
        c, s_ = math.cos(el.yaw), math.sin(el.yaw)
        L, W = el.size[0] / 2, el.size[1] / 2
        corners = np.array([[L, W], [-L, W], [-L, -W], [L, -W], [L, W]]) @ np.array([[c, s_], [-s_, c]])
        corners += el.center[:2]
        ax.plot(corners[:, 0], corners[:, 1], color="#555", lw=1)
    ax.set_aspect("equal")
    ax.set_title(f"{model.name} - {st.name if st else ''}  (blue: measured walls, orange: one-sided)")
    ax.grid(alpha=0.2)
    path = Path(path)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return path


def write_report(path: str | Path, model: BuildingModel, qa: QAReport | None, extras: dict | None = None) -> Path:
    lines = [f"# Scan-to-BIM report: {model.name}", "", "## Model", model.summary(), ""]
    for n in model.notes:
        lines.append(f"- {n}")
    if qa:
        lines += ["", "## Accuracy", qa.summary(), "", "| LOA band | share of points |", "|---|---|"]
        lines += [f"| {k} | {100 * v:.1f}% |" for k, v in qa.bands.items()]
        lines += ["", "### Elements with the largest deviation", "",
                  "| element | class | points | mean (mm) | p95 (mm) | LOA | surface backed by scan |",
                  "|---|---|---|---|---|---|---|"]
        lines += [f"| {e.name} | {e.ifc_class} | {e.points} | {1000 * e.mean:.1f} | {1000 * e.p95:.1f} | {e.loa} "
                  f"| {100 * e.support:.0f}% |" for e in qa.elements[:15]]
    if extras:
        lines += ["", "## Run details", "", "```json", json.dumps(extras, indent=2, default=str), "```"]
    Path(path).write_text("\n".join(lines), encoding="utf-8")
    return Path(path)


def qa_to_dict(qa: QAReport) -> dict:
    return asdict(qa)
