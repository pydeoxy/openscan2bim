"""Parametric reconstruction: labelled, aligned point cloud -> BuildingModel (JSON-serialisable).

Strategy (geometry first, semantics as evidence):
  storeys   up/down-facing horizontal point histograms (+ floor/ceiling labels)
  walls     vertical planar faces found per dominant direction (offset histograms), split into
            segments along the face, paired back-to-back into walls (axis + thickness);
            single-sided faces get an assumed thickness. Ends are snapped at junctions.
  openings  door/window labelled clusters on a wall + lintel-topped gaps in the wall face
  slabs     floor/ceiling occupancy grid -> closed polygon
  columns, beams, furniture  DBSCAN clusters of the respective labels -> oriented boxes
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import numpy as np
from scipy import ndimage
from scipy.signal import find_peaks

from openscan2bim.scan2bim.cloud import PointCloud
from openscan2bim.segmentation.labels import NAME_TO_ID

WALLISH = [NAME_TO_ID[n] for n in ("wall", "window", "door", "board", "column")]


# ---------------------------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------------------------
@dataclass
class Storey:
    id: str
    name: str
    elevation: float  # floor top z
    height: float  # floor -> ceiling


@dataclass
class Wall:
    id: str
    storey: str
    start: list[float]  # axis start (x, y)
    end: list[float]
    thickness: float
    base: float
    height: float
    thickness_measured: bool
    confidence: float
    point_count: int

    @property
    def length(self) -> float:
        return float(np.hypot(self.end[0] - self.start[0], self.end[1] - self.start[1]))


@dataclass
class Opening:
    id: str
    wall: str
    kind: str  # door | window
    offset: float  # distance from wall start along axis to opening start
    width: float
    sill: float  # height above wall base
    height: float
    confidence: float
    source: str  # semantic | gap


@dataclass
class Slab:
    id: str
    storey: str
    kind: str  # floor | ceiling
    polygon: list[list[float]]
    z: float  # top of floor slab / underside of ceiling
    thickness: float
    confidence: float


@dataclass
class BoxElement:
    id: str
    storey: str
    kind: str  # column | beam | table | chair | sofa | bookcase | board
    center: list[float]  # x, y, z of box centre
    size: list[float]  # length (along yaw), width, height
    yaw: float  # radians
    confidence: float
    point_count: int


@dataclass
class BuildingModel:
    name: str = "Scanned building"
    storeys: list[Storey] = field(default_factory=list)
    walls: list[Wall] = field(default_factory=list)
    openings: list[Opening] = field(default_factory=list)
    slabs: list[Slab] = field(default_factory=list)
    elements: list[BoxElement] = field(default_factory=list)
    to_source: list[list[float]] | None = None  # aligned frame -> scan frame
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> BuildingModel:
        return cls(
            name=d.get("name", "Scanned building"),
            storeys=[Storey(**s) for s in d.get("storeys", [])],
            walls=[Wall(**w) for w in d.get("walls", [])],
            openings=[Opening(**o) for o in d.get("openings", [])],
            slabs=[Slab(**s) for s in d.get("slabs", [])],
            elements=[BoxElement(**e) for e in d.get("elements", [])],
            to_source=d.get("to_source"),
            notes=d.get("notes", []),
        )

    def summary(self) -> str:
        kinds: dict[str, int] = {}
        for e in self.elements:
            kinds[e.kind] = kinds.get(e.kind, 0) + 1
        doors = sum(o.kind == "door" for o in self.openings)
        windows = sum(o.kind == "window" for o in self.openings)
        parts = [
            f"{len(self.storeys)} storey(s)",
            f"{len(self.walls)} walls ({sum(w.length for w in self.walls):.1f} m total)",
            f"{doors} doors",
            f"{windows} windows",
            f"{len(self.slabs)} slabs/ceilings",
        ] + [f"{n} {k}{'s' if n > 1 else ''}" for k, n in sorted(kinds.items())]
        return ", ".join(parts)


@dataclass
class ReconstructionParams:
    min_wall_length: float = 0.5
    min_wall_coverage: float = 0.35  # fraction of face area (length x height) observed
    face_tolerance: float = 0.03  # m, point-to-plane band
    max_wall_thickness: float = 0.6
    min_wall_thickness: float = 0.05
    default_thickness: float = 0.2  # for single-sided faces
    gap_merge: float = 0.8  # merge face segments separated by less than this (m)
    snap_distance: float = 0.6  # extend wall ends up to this to meet another wall
    slab_thickness: float = 0.2
    grid: float = 0.1  # slab occupancy grid (m)


# ---------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------
def _smooth_hist(values: np.ndarray, bin_size: float, lo: float | None = None, hi: float | None = None,
                 sigma: float = 1.5, weights=None):
    lo = values.min() if lo is None else lo
    hi = values.max() if hi is None else hi
    bins = max(int(math.ceil((hi - lo) / bin_size)), 1)
    hist, edges = np.histogram(values, bins=bins, range=(lo, lo + bins * bin_size), weights=weights)
    return ndimage.gaussian_filter1d(hist.astype(float), sigma), edges


def _peaks(hist: np.ndarray, **kw) -> np.ndarray:
    """find_peaks that also reports maxima in the first/last bin (outermost walls, lowest floor)."""
    pk, _ = find_peaks(np.concatenate([[0.0], hist, [0.0]]), **kw)
    return pk - 1


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) index pairs of True runs."""
    padded = np.concatenate([[False], mask, [False]])
    d = np.diff(padded.astype(int))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1), strict=True))


def _dbscan(points: np.ndarray, eps: float, min_samples: int) -> np.ndarray:
    from sklearn.cluster import DBSCAN

    if len(points) == 0:
        return np.empty(0, dtype=int)
    return DBSCAN(eps=eps, min_samples=min_samples, n_jobs=-1).fit_predict(points)


def _voxel_idx(xyz: np.ndarray, size: float) -> np.ndarray:
    keys = np.floor(xyz / size).astype(np.int64)
    _, idx = np.unique(keys, axis=0, return_index=True)
    return idx


# ---------------------------------------------------------------------------------------------
# Storeys
# ---------------------------------------------------------------------------------------------
def detect_storeys(pc: PointCloud) -> list[Storey]:
    z, n = pc.xyz[:, 2], pc.normals
    labels = pc.labels
    up = n[:, 2] > 0.9
    down = n[:, 2] < -0.9
    w_up = np.ones(up.sum())
    w_down = np.ones(down.sum())
    if labels is not None:  # favour points labelled floor / ceiling
        w_up += 2 * (labels[up] == NAME_TO_ID["floor"])
        w_down += 2 * (labels[down] == NAME_TO_ID["ceiling"])
    lo, hi = z.min(), z.max()
    h_up, e = _smooth_hist(z[up], 0.02, lo, hi, weights=w_up)
    h_down, _ = _smooth_hist(z[down], 0.02, lo, hi, weights=w_down)
    centers = (e[:-1] + e[1:]) / 2

    floors = _peaks(h_up, height=0.25 * h_up.max(), distance=int(2.0 / 0.02))
    if len(floors) == 0:
        floors = np.array([int(np.argmax(h_up))])
    storeys = []
    floor_z = sorted(centers[floors])
    for i, fz in enumerate(floor_z):
        top = floor_z[i + 1] if i + 1 < len(floor_z) else hi + 0.05
        band = (centers > fz + 1.8) & (centers < top)
        if band.any() and h_down[band].max() > 0:
            cz = centers[band][np.argmax(h_down[band])]
        else:
            cz = min(top, fz + 2.7)
        storeys.append(Storey(f"S{i}", f"Level {i}", round(float(fz), 3), round(float(cz - fz), 3)))
    return storeys


# ---------------------------------------------------------------------------------------------
# Walls
# ---------------------------------------------------------------------------------------------
@dataclass
class _Face:
    theta: float  # direction of face normal axis (radians, [0, pi))
    d: float  # offset along axis
    sign: int  # +1: room on +d side, -1: room on -d side, 0: unknown
    t0: float
    t1: float
    coverage: float
    semantic: float
    count: int
    gaps: list[tuple[float, float]]  # merged gaps (t0, t1) that look like door openings


def _dominant_directions(normals: np.ndarray, min_share=0.06, max_dirs=6) -> list[float]:
    """Dominant wall-normal axes in [0, pi), found on a circular histogram (wraps at 180 deg)."""
    ang = np.mod(np.arctan2(normals[:, 1], normals[:, 0]), np.pi)
    hist, _ = np.histogram(ang, bins=180, range=(0, np.pi))
    smooth = ndimage.gaussian_filter1d(hist.astype(float), 1.5, mode="wrap")
    tiled = np.concatenate([smooth, smooth, smooth])
    peaks, _ = find_peaks(tiled, height=min_share * smooth.sum() / 10, distance=15)
    peaks = sorted({int(pk % 180) for pk in peaks if 180 <= pk < 360}, key=lambda b: -smooth[b])
    chosen: list[int] = []
    for b in peaks:
        if all(min(abs(b - c), 180 - abs(b - c)) >= 15 for c in chosen):
            chosen.append(b)
    refined = []
    for b in chosen[:max_dirs]:
        c = np.radians(b + 0.5)
        diff = np.angle(np.exp(2j * (ang - c))) / 2  # signed distance modulo 180 deg
        near = np.abs(diff) < np.radians(4)
        refined.append(float(np.mod(c + np.median(diff[near]), np.pi)) if near.any() else float(c))
    return refined


def _faces_for_storey(pc: PointCloud, st: Storey, p: ReconstructionParams) -> list[_Face]:
    z = pc.xyz[:, 2]
    n = pc.normals
    sel = (np.abs(n[:, 2]) < 0.25) & (z > st.elevation + 0.05) & (z < st.elevation + st.height - 0.05)
    xyz, nrm = pc.xyz[sel], n[sel]
    lab = pc.labels[sel] if pc.labels is not None else None
    faces: list[_Face] = []
    for theta in _dominant_directions(nrm):
        axis = np.array([math.cos(theta), math.sin(theta)])
        tang = np.array([-axis[1], axis[0]])
        cosang = nrm[:, :2] @ axis
        aligned = np.abs(cosang) > math.cos(math.radians(12))
        if aligned.sum() < 200:
            continue
        P, C = xyz[aligned], cosang[aligned]
        L = lab[aligned] if lab is not None else None
        d = P[:, :2] @ axis
        t = P[:, :2] @ tang
        hist, edges = _smooth_hist(d, 0.01, sigma=1.0)
        peaks = _peaks(hist, height=max(50, 0.02 * hist.max()), distance=5)
        for pk in peaks:
            d0 = (edges[pk] + edges[pk + 1]) / 2
            band = np.abs(d - d0) < p.face_tolerance
            if band.sum() < 100:
                continue
            d0 = float(np.median(d[band]))
            faces.extend(_split_face(theta, d0, 0, t[band], P[band, 2],
                                     None if L is None else L[band], st, p))
    return faces


def _split_face(theta, d0, sgn, t, z, lab, st: Storey, p: ReconstructionParams) -> list[_Face]:
    """Split a plane into wall segments along t using column occupancy, merging small gaps."""
    cell = 0.05
    zc = 0.1
    t_lo = t.min()
    ti = ((t - t_lo) / cell).astype(int)
    zi = np.clip(((z - st.elevation) / zc).astype(int), 0, None)
    nt, nz = ti.max() + 1, max(int(st.height / zc), 1)
    occ = np.zeros((nt, nz + 1), dtype=bool)
    occ[ti, np.clip(zi, 0, nz)] = True
    col_cov = occ[:, :nz].mean(axis=1)
    filled = col_cov > 0.15
    segs = _runs(filled)
    # Merge segments separated by small gaps; remember door-like gaps (open below, closed above).
    merged: list[list] = []
    for a, b in segs:
        if merged and (a - merged[-1][1]) * cell < p.gap_merge:
            gap = (merged[-1][1], a)
            merged[-1][1] = b
            merged[-1][2].append(gap)
        else:
            merged.append([a, b, []])
    out = []
    lintel_z = int(2.1 / zc)
    for a, b, gaps in merged:
        length = (b - a) * cell
        if length < p.min_wall_length:
            continue
        cov = float(occ[a:b, :nz].mean())
        if cov < p.min_wall_coverage * 0.5:
            continue
        in_seg = (ti >= a) & (ti < b)
        sem = float(np.isin(lab[in_seg], WALLISH).mean()) if lab is not None else 0.5
        # Tall, well covered faces are walls even if the classifier disagrees; weak ones need labels.
        if cov < p.min_wall_coverage and sem < 0.3:
            continue
        door_gaps = []
        # Door: columns empty below 2 m but with a lintel / wall above the door head.
        low = occ[a:b, :int(2.0 / zc)].mean(axis=1)
        high = occ[a:b, lintel_z + 1:nz].mean(axis=1) if lintel_z + 1 < nz else np.zeros(b - a)
        for r0, r1 in _runs((low < 0.1) & (high > 0.3)):
            if 0.6 <= (r1 - r0) * cell <= 2.0:
                door_gaps.append((t_lo + (a + r0) * cell, t_lo + (a + r1) * cell))
        for g0, g1 in gaps:
            width = (g1 - g0) * cell
            if 0.6 <= width <= 2.0 and lintel_z < nz:
                above = occ[max(g0 - 1, 0):g1 + 1, lintel_z:nz].mean()
                if above > 0.3:
                    door_gaps.append((t_lo + g0 * cell, t_lo + g1 * cell))
        out.append(_Face(theta, d0, sgn, t_lo + a * cell, t_lo + b * cell, cov, sem, int(in_seg.sum()), door_gaps))
    return out


class _Footprint:
    """Occupancy grid of floor/ceiling points, used to tell the room side of a wall face."""

    def __init__(self, xy: np.ndarray, cell: float = 0.1):
        self.cell = cell
        self.lo = xy.min(axis=0) - cell if len(xy) else np.zeros(2)
        ij = np.floor((xy - self.lo) / cell).astype(int) if len(xy) else np.zeros((0, 2), int)
        shape = ij.max(axis=0) + 2 if len(xy) else np.array([1, 1])
        self.grid = np.zeros(shape, dtype=bool)
        self.grid[ij[:, 0], ij[:, 1]] = True
        self.grid = ndimage.binary_closing(self.grid, structure=np.ones((3, 3)))

    def inside(self, pts: np.ndarray) -> np.ndarray:
        ij = np.floor((pts - self.lo) / self.cell).astype(int)
        ok = (ij >= 0).all(axis=1) & (ij[:, 0] < self.grid.shape[0]) & (ij[:, 1] < self.grid.shape[1])
        out = np.zeros(len(pts), dtype=bool)
        out[ok] = self.grid[ij[ok, 0], ij[ok, 1]]
        return out


def _room_side(f: _Face, foot: _Footprint) -> int:
    axis = np.array([math.cos(f.theta), math.sin(f.theta)])
    tang = np.array([-axis[1], axis[0]])
    ts = np.linspace(f.t0, f.t1, 12)[1:-1]
    base = axis * f.d + ts[:, None] * tang
    plus = foot.inside(base + axis * 0.35).sum()
    minus = foot.inside(base - axis * 0.35).sum()
    if plus == minus:
        return 0
    return 1 if plus > minus else -1


def _pair_faces(faces: list[_Face], st: Storey, p: ReconstructionParams, start_id: int,
                storey_xy: np.ndarray, foot: _Footprint):
    walls: list[Wall] = []
    gaps_by_wall: dict[str, list[tuple[float, float]]] = {}
    used = set()
    order = sorted(range(len(faces)), key=lambda i: -(faces[i].t1 - faces[i].t0))
    for i in order:
        if i in used:
            continue
        f = faces[i]
        axis = np.array([math.cos(f.theta), math.sin(f.theta)])
        tang = np.array([-axis[1], axis[0]])
        best, best_score = None, 0.0
        for j, g in enumerate(faces):
            if j == i or j in used or abs(g.theta - f.theta) > 1e-6:
                continue
            thk = abs(f.d - g.d)
            if not (p.min_wall_thickness <= thk <= p.max_wall_thickness):
                continue
            o0, o1 = max(f.t0, g.t0), min(f.t1, g.t1)
            overlap = o1 - o0
            short = min(f.t1 - f.t0, g.t1 - g.t0)
            if overlap <= 0 or overlap / short < 0.5:
                continue
            # The wall core is not scanned: require the slab between the faces to be (nearly) empty.
            lo_d, hi_d = sorted((f.d, g.d))
            dd = storey_xy @ axis
            tt = storey_xy @ tang
            between = (dd > lo_d + 0.025) & (dd < hi_d - 0.025) & (tt > o0) & (tt < o1)
            expected = overlap * max(thk - 0.05, 0.01) / 0.05**2  # cells of a fully filled slab
            if between.sum() > 0.3 * expected:
                continue
            score = overlap - 2 * thk
            if score > best_score:
                best, best_score = j, score
        if best is not None:
            g = faces[best]
            used.update({i, best})
            axis_d, thk, measured = (f.d + g.d) / 2, abs(f.d - g.d), True
            t0, t1 = min(f.t0, g.t0), max(f.t1, g.t1)
            conf = 0.5 + 0.25 * min(f.coverage, g.coverage) + 0.25 * max(f.semantic, g.semantic)
            count = f.count + g.count
            gaps = f.gaps + g.gaps
        else:
            used.add(i)
            thk, measured = p.default_thickness, False
            side = _room_side(f, foot) or 1
            axis_d = f.d - side * thk / 2  # material is behind the face, away from the room
            t0, t1 = f.t0, f.t1
            conf = 0.3 + 0.2 * f.coverage + 0.2 * f.semantic
            count, gaps = f.count, f.gaps
        s = axis * axis_d + tang * t0
        e = axis * axis_d + tang * t1
        wid = f"W{start_id + len(walls)}"
        walls.append(Wall(wid, st.id, s.round(4).tolist(), e.round(4).tolist(), round(float(thk), 3),
                          st.elevation, st.height, measured, round(float(min(conf, 1.0)), 2), count))
        gaps_by_wall[wid] = [(g0 - t0, g1 - t0) for g0, g1 in gaps]
    return walls, gaps_by_wall


def _remove_overlapping_walls(walls: list[Wall]) -> list[Wall]:
    """Drop walls that lie inside a thicker/longer parallel wall (e.g. furniture faces near walls)."""
    keep = []
    for w in sorted(walls, key=lambda w: -w.length):
        d = np.subtract(w.end, w.start) / max(w.length, 1e-9)
        nrm = np.array([-d[1], d[0]])
        dup = False
        for k in keep:
            kd = np.subtract(k.end, k.start) / max(k.length, 1e-9)
            if abs(abs(float(np.dot(d, kd))) - 1) > 1e-3:
                continue
            dist = abs(float(np.dot(np.subtract(w.start, k.start), nrm)))
            if dist > (w.thickness + k.thickness) / 2 + 0.05:
                continue
            proj = [float(np.dot(np.subtract(pt, k.start), kd)) for pt in (w.start, w.end)]
            inside = min(max(proj), k.length) - max(min(proj), 0)
            if inside > 0.6 * w.length:
                dup = True
                break
        if not dup:
            keep.append(w)
    return keep


def _snap_junctions(walls: list[Wall], p: ReconstructionParams) -> None:
    """Extend/trim wall ends to meet non-parallel walls whose axis is within ``snap_distance``."""
    for w in walls:
        for end_idx in (0, 1):
            pt = np.array(w.start if end_idx == 0 else w.end)
            other_pt = np.array(w.end if end_idx == 0 else w.start)
            d = pt - other_pt
            d /= max(np.linalg.norm(d), 1e-9)
            best, best_dist = None, p.snap_distance
            for o in walls:
                if o is w or o.storey != w.storey:
                    continue
                od = np.subtract(o.end, o.start)
                olen = np.linalg.norm(od)
                od /= max(olen, 1e-9)
                denom = d[0] * od[1] - d[1] * od[0]
                if abs(denom) < 0.2:  # nearly parallel
                    continue
                # Solve pt + s*d = o.start + u*od
                diff = np.subtract(o.start, pt)
                s = (diff[0] * od[1] - diff[1] * od[0]) / denom
                u = (diff[0] * d[1] - diff[1] * d[0]) / denom
                if -p.snap_distance <= s <= p.snap_distance and -p.snap_distance <= u <= olen + p.snap_distance:
                    if abs(s) < best_dist:
                        best, best_dist = (s, o), abs(s)
            if best is not None:
                s, o = best
                new = pt + d * (s + o.thickness / 2)  # run to the far face so corners close
                if end_idx == 0:
                    w.start = new.round(4).tolist()
                else:
                    w.end = new.round(4).tolist()


# ---------------------------------------------------------------------------------------------
# Openings
# ---------------------------------------------------------------------------------------------
def _openings(pc: PointCloud, walls: list[Wall], gaps: dict, storeys: dict[str, Storey]) -> list[Opening]:
    out: list[Opening] = []
    if pc.labels is not None:
        for kind in ("door", "window"):
            sel = pc.labels == NAME_TO_ID[kind]
            P = pc.xyz[sel]
            if len(P) < 30:
                continue
            for w in walls:
                d = np.subtract(w.end, w.start) / max(w.length, 1e-9)
                nrm = np.array([-d[1], d[0]])
                rel = P[:, :2] - np.array(w.start)
                t = rel @ d
                off = np.abs(rel @ nrm)
                zr = P[:, 2] - w.base
                m = (off < w.thickness / 2 + 0.3) & (t > 0) & (t < w.length) & (zr > -0.05) & (zr < w.height)
                if m.sum() < 30:
                    continue
                pts = np.column_stack([t[m], zr[m]])
                pts = pts[_voxel_idx(np.column_stack([pts, np.zeros(len(pts))]), 0.03)]
                cl = _dbscan(pts, 0.12, 15)
                for c in set(cl) - {-1}:
                    q = pts[cl == c]
                    (t0, z0), (t1, z1) = np.percentile(q, 2, axis=0), np.percentile(q, 98, axis=0)
                    width, height = t1 - t0, z1 - z0
                    if kind == "door":
                        z0, height = 0.0, max(z1, 1.9)
                        ok = 0.6 <= width <= 2.5 and height <= w.height
                    else:
                        ok = 0.3 <= width <= 4.0 and 0.3 <= height <= w.height - 0.1
                    if ok:
                        density = len(q) / max(width * height / 0.03**2, 1)
                        out.append(Opening("", w.id, kind, round(float(t0), 3), round(float(width), 3),
                                           round(float(z0), 3), round(float(min(height, w.height - 0.05)), 3),
                                           round(float(min(0.4 + density, 0.95)), 2), "semantic"))
    for w in walls:
        for g0, g1 in gaps.get(w.id, []):
            if g0 < 0 or g1 > w.length:
                continue
            out.append(Opening("", w.id, "door", round(float(g0), 3), round(float(g1 - g0), 3), 0.0,
                               round(min(2.1, w.height - 0.05), 3), 0.5, "gap"))
    # De-duplicate overlapping openings on the same wall, keep the most confident.
    out.sort(key=lambda o: -o.confidence)
    kept: list[Opening] = []
    for o in out:
        if any(k.wall == o.wall and min(k.offset + k.width, o.offset + o.width) - max(k.offset, o.offset) > 0.2
               for k in kept):
            continue
        kept.append(o)
    for i, o in enumerate(kept):
        o.id = f"O{i}"
    return kept


# ---------------------------------------------------------------------------------------------
# Slabs
# ---------------------------------------------------------------------------------------------
def _grid_polygon(xy: np.ndarray, cell: float):
    import shapely

    if len(xy) < 50:
        return None
    lo = xy.min(axis=0) - cell
    ij = np.floor((xy - lo) / cell).astype(int)
    grid = np.zeros(ij.max(axis=0) + 2, dtype=bool)
    grid[ij[:, 0], ij[:, 1]] = True
    grid = ndimage.binary_closing(grid, structure=np.ones((7, 7)))
    grid = ndimage.binary_fill_holes(grid)
    lab, n = ndimage.label(grid)
    if n == 0:
        return None
    sizes = ndimage.sum(grid, lab, range(1, n + 1))
    grid = lab == (np.argmax(sizes) + 1)
    ii, jj = np.nonzero(grid)
    boxes = shapely.box(lo[0] + ii * cell, lo[1] + jj * cell, lo[0] + (ii + 1) * cell, lo[1] + (jj + 1) * cell)
    poly = shapely.union_all(boxes).simplify(cell * 1.5)
    if poly.geom_type == "MultiPolygon":
        poly = max(poly.geoms, key=lambda g: g.area)
    return shapely.Polygon(poly.exterior)  # drop holes


def _slabs(pc: PointCloud, storeys: list[Storey], walls: list[Wall], p: ReconstructionParams) -> list[Slab]:
    """One floor slab + one ceiling per storey, outlined by floor/ceiling coverage plus the wall footprint."""
    out = []
    z, nz = pc.xyz[:, 2], pc.normals[:, 2]
    for st in storeys:
        horiz = (np.abs(nz) > 0.8) & (
            (np.abs(z - st.elevation) < 0.1) | (np.abs(z - st.elevation - st.height) < 0.1))
        xy = [pc.xyz[horiz, :2]]
        for w in (w for w in walls if w.storey == st.id):
            n = max(int(w.length / (p.grid / 2)), 2)
            d = np.subtract(w.end, w.start) / max(w.length, 1e-9)
            nrm = np.array([-d[1], d[0]])
            ts = np.linspace(0, w.length, n)[:, None]
            for off in np.linspace(-w.thickness / 2, w.thickness / 2, 3):
                xy.append(np.array(w.start) + ts * d + off * nrm)
        poly = _grid_polygon(np.concatenate(xy), p.grid)
        if poly is None:
            continue
        coords = [[round(x, 3), round(y, 3)] for x, y in list(poly.exterior.coords)[:-1]]
        cov = float(horiz.sum() * (pc.meta.get("voxel", 0.02) ** 2) / max(2 * poly.area, 1e-6))
        conf = round(min(0.5 + cov / 2, 0.95), 2)
        out.append(Slab(f"F{st.id}", st.id, "floor", coords, st.elevation, p.slab_thickness, conf))
        out.append(Slab(f"C{st.id}", st.id, "ceiling", coords, round(st.elevation + st.height, 3), 0.02, conf))
    return out


# ---------------------------------------------------------------------------------------------
# Columns, beams, furniture
# ---------------------------------------------------------------------------------------------
def _boxes(pc: PointCloud, storeys: list[Storey]) -> list[BoxElement]:
    import shapely

    if pc.labels is None:
        return []
    out: list[BoxElement] = []
    spec = {  # kind: (eps, min points, max horizontal size)
        "column": (0.15, 150, 1.5), "beam": (0.15, 150, 30.0),
        "table": (0.1, 80, 4.0), "chair": (0.08, 60, 1.2), "sofa": (0.1, 100, 3.5),
        "bookcase": (0.1, 100, 4.0), "board": (0.1, 80, 5.0),
    }
    for kind, (eps, min_pts, max_size) in spec.items():
        sel = pc.labels == NAME_TO_ID[kind]
        P = pc.xyz[sel]
        if len(P) < min_pts:
            continue
        P = P[_voxel_idx(P, 0.04)]
        for st in storeys:
            Q = P[(P[:, 2] >= st.elevation - 0.05) & (P[:, 2] <= st.elevation + st.height + 0.05)]
            if len(Q) < min_pts // 4:
                continue
            cl = _dbscan(Q, eps, max(min_pts // 6, 8))
            for c in set(cl) - {-1}:
                q = Q[cl == c]
                if len(q) < min_pts // 4:
                    continue
                rect = shapely.MultiPoint(q[:, :2]).minimum_rotated_rectangle
                if rect.geom_type != "Polygon":
                    continue
                xy = np.asarray(rect.exterior.coords)[:4]
                e1, e2 = xy[1] - xy[0], xy[2] - xy[1]
                l1, l2 = np.linalg.norm(e1), np.linalg.norm(e2)
                if l2 > l1:
                    e1, l1, l2 = e2, l2, l1
                z0, z1 = np.percentile(q[:, 2], [1, 99])
                h = z1 - z0
                if l1 > max_size or l1 < 0.15 or h < 0.1:
                    continue
                if kind == "column" and h < 0.6 * st.height:
                    continue
                if kind == "beam" and (l1 / max(l2, 1e-3) < 3 or z0 < st.elevation + 0.6 * st.height):
                    continue
                c_xy = xy.mean(axis=0)
                out.append(BoxElement("", st.id, kind, [round(float(c_xy[0]), 3), round(float(c_xy[1]), 3),
                                                        round(float((z0 + z1) / 2), 3)],
                                      [round(float(l1), 3), round(float(max(l2, 0.05)), 3), round(float(h), 3)],
                                      round(float(math.atan2(e1[1], e1[0])), 4), 0.6, int(len(q))))
    for i, e in enumerate(out):
        e.id = f"{e.kind[:2].upper()}{i}"
    return out


# ---------------------------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------------------------
def reconstruct(pc: PointCloud, params: ReconstructionParams | None = None, name: str = "Scanned building"
                ) -> BuildingModel:
    if pc.normals is None:
        raise ValueError("Run preprocessing first (normals are required).")
    p = params or ReconstructionParams()
    model = BuildingModel(name=name, to_source=pc.meta.get("to_source"))
    model.storeys = detect_storeys(pc)
    st_by_id = {s.id: s for s in model.storeys}
    all_gaps: dict = {}
    for st in model.storeys:
        faces = _faces_for_storey(pc, st, p)
        z = pc.xyz[:, 2]
        in_st = (z > st.elevation + 0.4) & (z < st.elevation + st.height - 0.4)
        mid_xy = pc.xyz[in_st, :2]
        storey_xy = mid_xy[_voxel_idx(np.column_stack([mid_xy, np.zeros(len(mid_xy))]), 0.05)]  # 2D cells
        horiz = (np.abs(pc.normals[:, 2]) > 0.8) & (
            (np.abs(z - st.elevation) < 0.06) | (np.abs(z - st.elevation - st.height) < 0.06))
        foot = _Footprint(pc.xyz[horiz, :2])
        walls, gaps = _pair_faces(faces, st, p, len(model.walls), storey_xy, foot)
        walls = _remove_overlapping_walls(walls)
        _snap_junctions(walls, p)
        model.walls.extend(walls)
        all_gaps.update(gaps)
    remapped = {}
    for i, w in enumerate(model.walls):  # contiguous ids after filtering
        remapped[f"W{i}"] = all_gaps.get(w.id, [])
        w.id = f"W{i}"
    all_gaps = remapped
    model.openings = _openings(pc, model.walls, all_gaps, st_by_id)
    model.slabs = _slabs(pc, model.storeys, model.walls, p)
    model.elements = _boxes(pc, model.storeys)
    if pc.labels is None:
        model.notes.append("No semantic labels: openings, columns, beams and furniture were not detected.")
    single = sum(not w.thickness_measured for w in model.walls)
    if single:
        model.notes.append(f"{single} wall(s) seen from one side only; thickness set to {p.default_thickness} m.")
    return model
