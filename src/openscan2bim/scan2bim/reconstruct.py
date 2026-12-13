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
DOOR_MAX_HEAD = 2.6  # m above the storey floor; a door's lintel shows up below this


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
    role: str = "main"  # main | raised (raised floor) | suspended (lowered ceiling)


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
    min_wall_top: float = 2.0  # a wall face must be continuous from here to 0.4 m higher (furniture stops lower)
    pair_min_overlap_long: float = 0.4  # paired faces must overlap this share of the longer face
    level_min_share: float = 0.03  # a secondary floor/ceiling height needs this share of horizontal points
    level_min_area: float = 1.5  # m2, smallest raised-floor / lowered-ceiling region
    door_max_sill: float = 0.3  # openings starting higher than this above the floor are windows
    max_occluded: float = 0.5  # reject a face gap when objects in front of the wall cover more of it than this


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
    openings: list[dict]  # {t0, t1 (along the face), kind, sill, height} found in the face occupancy
    weak: bool = False  # empty just above furniture height: kept only where it continues a wall line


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
    return _drop_isolated_weak_faces(faces)


def _drop_isolated_weak_faces(faces: list[_Face], reach: float = 0.15) -> list[_Face]:
    """Keep a weak face (nothing just above furniture height) only if wall faces continue it at both ends.

    A cabinet under a bulkhead and a wall niche with a tall window look alike in their own plane; the niche is
    part of a wall line (neighbouring faces end where it starts), the cabinet stands on its own.
    """
    strong = [f for f in faces if not f.weak]

    def joined(f: _Face, t: float) -> bool:
        return any(abs(g.theta - f.theta) < 1e-6 and abs(g.d - f.d) < reach
                   and min(abs(g.t0 - t), abs(g.t1 - t)) < reach for g in strong)

    return strong + [f for f in faces if f.weak and joined(f, f.t0) and joined(f, f.t1)]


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
    head0, head1 = int(1.9 / zc), min(round(DOOR_MAX_HEAD / zc), nz)

    def lintel_over(g0: int, g1: int) -> bool:
        # A doorway under a suspended ceiling shows only a short lintel, too little to fill its columns.
        return head0 < head1 and bool(occ[g0:g1, head0:head1].any(axis=1).mean() > 0.6)

    for a, b in segs:
        gap = (a - merged[-1][1]) * cell if merged else math.inf
        if merged and (gap < p.gap_merge or (gap <= 2.5 and lintel_over(merged[-1][1], a))):
            gap = (merged[-1][1], a)
            merged[-1][1] = b
            merged[-1][2].append(gap)
        else:
            merged.append([a, b, []])
    out = []
    # Walls run up to the ceiling; cabinets, radiators and other furniture faces stop well below it. Test a band
    # just above furniture height rather than the face's top, which a bulkhead in the same plane can supply.
    top = min(p.min_wall_top, st.height - 0.5)
    band = slice(int(top / zc), max(int((top + 0.4) / zc), int(top / zc) + 1))
    for a, b, _gaps in merged:
        length = (b - a) * cell
        if length < p.min_wall_length:
            continue
        cov = float(occ[a:b, :nz].mean())
        if cov < p.min_wall_coverage * 0.5:
            continue
        weak = bool(occ[a:b, band].any(axis=1).mean() < 0.3)
        in_seg = (ti >= a) & (ti < b)
        sem = float(np.isin(lab[in_seg], WALLISH).mean()) if lab is not None else 0.5
        # Tall, well covered faces are walls even if the classifier disagrees; weak ones need labels.
        if cov < p.min_wall_coverage and sem < 0.3:
            continue
        openings = [{**o, "t0": t_lo + (a + o["c0"]) * cell, "t1": t_lo + (a + o["c1"]) * cell}
                    for o in _face_openings(occ[a:b, :nz], zc, cell, p)]
        out.append(_Face(theta, d0, sgn, t_lo + a * cell, t_lo + b * cell, cov, sem, int(in_seg.sum()), openings,
                         weak))
    return out


def _face_openings(occ: np.ndarray, zc: float, cell: float, p: ReconstructionParams) -> list[dict]:
    """Doors and windows in a wall face from its occupancy grid (columns along the face x height cells).

    An opening is a run of columns whose largest empty vertical interval is at least 0.8 m tall and has wall
    above it (lintel). Glass returns few points, so windows look like this too: an interval that starts
    above ``door_max_sill`` with wall below it (the sill) is a window, one that starts at the floor (or at a
    raised-floor threshold) is a door. Sill and head heights are measured, not assumed.
    """
    ncol, nz = occ.shape
    if nz < 10:
        return []
    # Ignore single stray returns (glass, door leaves); OR keeps the border cells that closing erodes.
    empty = ~occ | ndimage.binary_closing(~occ, structure=np.ones((1, 3)))
    start = np.full(ncol, -1)
    end = np.full(ncol, -1)
    for c in range(ncol):
        runs = [(r0, r1) for r0, r1 in _runs(empty[c]) if r1 < nz and occ[c, r1:].any()]  # wall above
        if runs:
            r0, r1 = max(runs, key=lambda r: r[1] - r[0])
            if (r1 - r0) * zc >= 0.8:
                start[c], end[c] = r0, r1
    found = []
    for c0, c1 in _runs(start >= 0):
        s0, s1 = np.median(start[c0:c1]) * zc, np.median(end[c0:c1]) * zc
        width = (c1 - c0) * cell
        if s0 <= p.door_max_sill:
            sill = s0 if s0 >= 0.15 else 0.0  # raised-floor threshold vs. floor level
            # Taller "doors" are wall hidden behind furniture or full-height passages, not door openings.
            if 0.6 <= width <= 2.5 and 1.8 <= s1 - sill and s1 <= DOOR_MAX_HEAD:
                found.append({"c0": c0, "c1": c1, "kind": "door", "sill": round(float(sill), 3),
                              "height": round(float(s1 - sill), 3)})
        elif 0.3 <= width <= 4.0 and occ[c0:c1, :round(s0 / zc)].any():
            found.append({"c0": c0, "c1": c1, "kind": "window", "sill": round(float(s0), 3),
                          "height": round(float(s1 - s0), 3)})
    return found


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
            long = max(f.t1 - f.t0, g.t1 - g.t0)
            # A short plane just behind a long face (window recess, radiator niche) is not the wall's back face.
            if overlap <= 0 or overlap / short < 0.5 or overlap / long < p.pair_min_overlap_long:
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
            gaps = f.openings + g.openings
        else:
            used.add(i)
            thk, measured = p.default_thickness, False
            side = _room_side(f, foot) or 1
            axis_d = f.d - side * thk / 2  # material is behind the face, away from the room
            t0, t1 = f.t0, f.t1
            conf = 0.3 + 0.2 * f.coverage + 0.2 * f.semantic
            count, gaps = f.count, f.openings
        s = axis * axis_d + tang * t0
        e = axis * axis_d + tang * t1
        wid = f"W{start_id + len(walls)}"
        walls.append(Wall(wid, st.id, s.round(4).tolist(), e.round(4).tolist(), round(float(thk), 3),
                          st.elevation, st.height, measured, round(float(min(conf, 1.0)), 2), count))
        # Absolute plan positions: wall ends move later (merging, snapping), so offsets are taken at the end.
        gaps_by_wall[wid] = [{**o, "p0": (axis * axis_d + tang * o["t0"]).tolist(),
                              "p1": (axis * axis_d + tang * o["t1"]).tolist()} for o in gaps]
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
def _wall_frame_points(pc: PointCloud, w: Wall, reach: float = 0.8) -> np.ndarray:
    """Points within ``reach`` of the wall faces as (t along wall, signed offset from axis, z above base)."""
    d = np.subtract(w.end, w.start) / max(w.length, 1e-9)
    rel = pc.xyz[:, :2] - np.array(w.start)
    t, o = rel @ d, rel @ np.array([-d[1], d[0]])
    m = (t > -0.1) & (t < w.length + 0.1) & (np.abs(o) < w.thickness / 2 + reach)
    return np.column_stack([t[m], o[m], pc.xyz[m, 2] - w.base])


def _occluded_share(near: np.ndarray, w: Wall, t0: float, t1: float, sill: float, height: float,
                    cell: float = 0.05, zc: float = 0.1) -> float:
    """Share of an opening's (t, z) cells hidden by points in front of or behind the wall body.

    A real opening is free space: at most a door leaf or a chair shows up in it. A face gap left by a
    whiteboard, shelf or pipe run in front of the wall is covered by those objects instead.
    """
    t, o, z = near.T
    m = ((t > t0) & (t < t1) & (z > sill + 0.05) & (z < sill + height - 0.05)
         & (np.abs(o) > w.thickness / 2 + 0.04))
    nt, nzc = max(int((t1 - t0) / cell), 1), max(int((height - 0.1) / zc), 1)
    if not m.any():
        return 0.0
    ti = np.clip(((t[m] - t0) / cell).astype(int), 0, nt - 1)
    zi = np.clip(((z[m] - sill - 0.05) / zc).astype(int), 0, nzc - 1)
    grid = np.zeros((nt, nzc), dtype=bool)
    grid[ti, zi] = True
    return float(grid.mean())


def _openings(pc: PointCloud, walls: list[Wall], gaps: dict, storeys: dict[str, Storey],
              max_occluded: float = 0.5) -> list[Opening]:
    out: list[Opening] = []
    frames: dict[str, np.ndarray] = {}

    def occluded(w: Wall, t0: float, t1: float, sill: float, height: float) -> bool:
        if w.id not in frames:
            frames[w.id] = _wall_frame_points(pc, w)
        return _occluded_share(frames[w.id], w, t0, t1, sill, height) > max_occluded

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
                    if ok and not occluded(w, float(t0), float(t0 + width), float(z0), float(height)):
                        density = len(q) / max(width * height / 0.03**2, 1)
                        out.append(Opening("", w.id, kind, round(float(t0), 3), round(float(width), 3),
                                           round(float(z0), 3), round(float(min(height, w.height - 0.05)), 3),
                                           round(float(min(0.4 + density, 0.95)), 2), "semantic"))
    for w in walls:
        d = np.subtract(w.end, w.start) / max(w.length, 1e-9)
        for g in gaps.get(w.id, []):
            g0, g1 = sorted(float(np.dot(np.subtract(g[k], w.start), d)) for k in ("p0", "p1"))
            g0, g1 = max(g0, 0.0), min(g1, w.length)
            if g1 - g0 < 0.3:
                continue
            if occluded(w, g0, g1, g["sill"], g["height"]):
                continue  # the face is hidden behind a board, shelf or pipes, not open
            out.append(Opening("", w.id, g["kind"], round(g0, 3), round(g1 - g0, 3), g["sill"],
                               round(min(g["height"], w.height - g["sill"] - 0.05), 3), 0.5, "gap"))
    # De-duplicate overlapping openings on the same wall. Openings measured in the wall face come first: their
    # edges are exact, while label clusters spread over frames, leaves and whatever stands in the doorway.
    out.sort(key=lambda o: (o.source != "gap", -o.confidence))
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
        out += _secondary_levels(pc, st, p)
    return out


def _level_heights(z: np.ndarray, min_share: float) -> list[float]:
    """Heights of horizontal surfaces holding at least ``min_share`` of the points (peaks 6 cm apart or more)."""
    if len(z) < 100:
        return []
    hist, edges = _smooth_hist(z, 0.01, sigma=1.0)
    centers = (edges[:-1] + edges[1:]) / 2
    levels = []
    for pk in _peaks(hist, height=0.01 * hist.max(), distance=6):
        band = np.abs(z - centers[pk]) < 0.03
        if band.mean() >= min_share:
            levels.append(float(np.median(z[band])))
    return levels


def _level_regions(xy: np.ndarray, owner: np.ndarray, n_levels: int, cell: float, min_area: float):
    """Per level, the plan polygons of the cells where that level has most points."""
    import shapely

    lo = xy.min(axis=0) - cell
    ij = np.floor((xy - lo) / cell).astype(int)
    shape = tuple(ij.max(axis=0) + 2)
    counts = np.zeros((n_levels, *shape))
    np.add.at(counts, (owner, ij[:, 0], ij[:, 1]), 1)
    win = counts.argmax(axis=0)
    has = counts.sum(axis=0) > 0
    regions = {}
    for k in range(n_levels):
        g = has & (win == k)
        g = ndimage.binary_opening(g, structure=np.ones((3, 3)))  # drop light fittings, ducts, sills
        g = ndimage.binary_fill_holes(ndimage.binary_closing(g, structure=np.ones((5, 5))))
        lab, n = ndimage.label(g)
        polys = []
        for r in range(1, n + 1):
            ii, jj = np.nonzero(lab == r)
            if len(ii) * cell**2 < min_area:
                continue
            boxes = shapely.box(lo[0] + ii * cell, lo[1] + jj * cell, lo[0] + (ii + 1) * cell, lo[1] + (jj + 1) * cell)
            poly = shapely.union_all(boxes).simplify(cell * 1.5)
            geoms = poly.geoms if poly.geom_type == "MultiPolygon" else [poly]
            polys += [shapely.Polygon(gm.exterior) for gm in geoms if gm.area >= min_area]
        regions[k] = polys
    return regions


def _secondary_levels(pc: PointCloud, st: Storey, p: ReconstructionParams) -> list[Slab]:
    """Raised floors and lowered (suspended) ceilings inside a storey, one element per region."""
    z, nz = pc.xyz[:, 2] - st.elevation, pc.normals[:, 2]
    out = []
    specs = (  # kind, mask, height of the main level, role
        ("floor", (nz > 0.9) & (z > -0.1) & (z < 0.55), 0.0, "raised"),  # access floors; desks are higher
        ("ceiling", (nz < -0.9) & (z > 1.8) & (z < st.height + 0.1), st.height, "suspended"),
    )
    for kind, m, main, role in specs:
        zz, xy = z[m], pc.xyz[m, :2]
        levels = [lv for lv in _level_heights(zz, p.level_min_share) if abs(lv - main) > 0.06]
        if not levels:
            continue
        levels = [main] + levels
        dz = np.abs(zz[:, None] - np.array(levels)[None, :])
        owner, near = dz.argmin(axis=1), dz.min(axis=1) < 0.04
        regions = _level_regions(xy[near], owner[near], len(levels), p.grid, p.level_min_area)
        for k, lv in enumerate(levels[1:], start=1):
            for poly in regions.get(k, []):
                coords = [[round(x, 3), round(y, 3)] for x, y in list(poly.exterior.coords)[:-1]]
                sid = f"{'F' if kind == 'floor' else 'C'}{st.id}-{sum(s.kind == kind for s in out) + 1}"
                if kind == "floor":  # raised access floor: from the structural slab up to its walking surface
                    out.append(Slab(sid, st.id, kind, coords, round(st.elevation + lv, 3),
                                    round(max(lv, 0.03), 3), 0.6, role))
                else:
                    out.append(Slab(sid, st.id, kind, coords, round(st.elevation + lv, 3), 0.02, 0.6, role))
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
    model.openings = _openings(pc, model.walls, all_gaps, st_by_id, p.max_occluded)
    model.slabs = _slabs(pc, model.storeys, model.walls, p)
    model.elements = _boxes(pc, model.storeys)
    if pc.labels is None:
        model.notes.append("No semantic labels: openings, columns, beams and furniture were not detected.")
    single = sum(not w.thickness_measured for w in model.walls)
    if single:
        model.notes.append(f"{single} wall(s) seen from one side only; thickness set to {p.default_thickness} m.")
    return model
