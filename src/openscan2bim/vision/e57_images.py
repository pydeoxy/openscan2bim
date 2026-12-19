"""Scanner photos stored in an E57 file, and recovery of their station poses from the coloured cloud.

Terrestrial scanners store one cube map per station: six 90 degree pinhole faces (``images2D``). Exports of a
registered, merged cloud (e.g. Leica Cyclone Register360 "single" E57) often keep only each face's canonical
rotation and drop the station's position and heading. Since the cloud was coloured from these very photos,
the pose can be recovered: render the cloud as an equirectangular panorama from a candidate position and
correlate it with the station's photo panorama over all headings (one FFT over longitude). Candidates are a
free-space grid searched on the GPU, then refined locally.

Conventions: world frame = the E57 point frame (z up). A face's stored rotation maps camera -> scanner frame,
with the optical axis along -Z_cam and image y along +Y_cam (OpenGL). The scanner frame is the world frame
rotated by ``yaw`` about z and translated to ``position`` (scanners self-level, so no tilt is estimated).
"""

from __future__ import annotations

import io
import json
import math
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.spatial.transform import Rotation

Progress = Callable[[str], None]


@dataclass
class Face:
    index: int  # position in images2D
    rotation: list[float]  # quaternion w, x, y, z: camera -> scanner frame
    width: int
    height: int
    focal_px: float
    cx: float
    cy: float


@dataclass
class Station:
    name: str
    faces: list[Face]
    position: list[float] | None = None  # world xyz of the scanner centre
    yaw_deg: float = 0.0  # world direction = Rz(-yaw) @ scanner direction
    score: float = 0.0  # panorama NCC at the solution
    consistency: float = 0.0  # colour correlation of nearby points with the photo
    margin: float = 0.0  # consistency drop when the pose is perturbed (peakedness)
    reliable: bool = False
    extra: dict = field(default_factory=dict)

    def cam_to_world(self, face: Face) -> np.ndarray:
        """3x3 rotation taking camera coordinates of ``face`` to world coordinates."""
        w, x, y, z = face.rotation
        r_face = Rotation.from_quat([x, y, z, w]).as_matrix()
        return _rz(-math.radians(self.yaw_deg)) @ r_face


def _rz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


# ---------------------------------------------------------------------------------------------- reading
def _open(path):
    import pye57

    return pye57.E57(str(path))


def list_stations(path: str | Path) -> list[Station]:
    """Stations (grouped by image name) with their pinhole faces; empty if the file holds no images."""
    e = _open(path)
    root = e.root
    if not root.isDefined("images2D"):
        return []
    imgs = root["images2D"]
    groups: dict[str, list[Face]] = defaultdict(list)
    for i in range(imgs.childCount()):
        im = imgs[i]
        if not im.isDefined("pinholeRepresentation"):
            continue
        p = im["pose"]["rotation"] if im.isDefined("pose") else None
        q = [p[k].value() for k in "wxyz"] if p is not None else [1.0, 0.0, 0.0, 0.0]
        ph = im["pinholeRepresentation"]
        f = ph["focalLength"].value() / ph["pixelWidth"].value()
        name = im["name"].value() if im.isDefined("name") else f"image{i}"
        groups[name].append(Face(i, q, int(ph["imageWidth"].value()), int(ph["imageHeight"].value()), f,
                                 ph["principalPointX"].value(), ph["principalPointY"].value()))
    return [Station(n, faces) for n, faces in groups.items()]


def has_images(path: str | Path) -> bool:
    try:
        return Path(path).suffix.lower() == ".e57" and bool(list_stations(path))
    except (OSError, RuntimeError, ValueError):  # unreadable or malformed file: treat as having no photos
        return False


class FaceReader:
    """Decodes face JPEGs from an open E57 (keeps the file open)."""

    def __init__(self, path: str | Path):
        self.e57 = _open(path)
        self.imgs = self.e57.root["images2D"]

    def read(self, face: Face, size: int | None = None) -> np.ndarray:
        """RGB float32 in [0, 1], resized to ``size`` x ``size`` (pixel scale changes accordingly)."""
        ph = self.imgs[face.index]["pinholeRepresentation"]
        blob = ph["jpegImage"] if ph.isDefined("jpegImage") else ph["pngImage"]
        buf = np.zeros(blob.byteCount(), np.uint8)
        blob.read(buf, 0, blob.byteCount())
        img = Image.open(io.BytesIO(buf.tobytes())).convert("RGB")
        if size:
            img = img.resize((size, size), Image.BILINEAR)
        return np.asarray(img, np.float32) / 255.0


# ------------------------------------------------------------------------------------------- panoramas
def _pano_dirs(w: int) -> np.ndarray:
    h = w // 2
    lon = (np.arange(w) + 0.5) / w * 2 * np.pi - np.pi
    lat = np.pi / 2 - (np.arange(h) + 0.5) / h * np.pi
    lon, lat = np.meshgrid(lon, lat)
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1).reshape(-1, 3)


def photo_panorama(reader: FaceReader, station: Station, width: int, face_size: int = 1024) -> np.ndarray:
    """Equirectangular panorama (H, W, 3) of a station in its own scanner frame (yaw not applied)."""
    d = _pano_dirs(width)
    out = np.zeros((len(d), 3), np.float32)
    for face in station.faces:
        w, x, y, z = face.rotation
        c = d @ Rotation.from_quat([x, y, z, w]).as_matrix()  # scanner -> camera
        depth = -c[:, 2]
        ok = depth > 1e-6
        s = face_size / face.width
        u = c[ok, 0] / depth[ok] * face.focal_px * s + face.cx * s
        v = -c[ok, 1] / depth[ok] * face.focal_px * s + face.cy * s
        inb = (u >= 0) & (u < face_size) & (v >= 0) & (v < face_size)
        img = reader.read(face, face_size)
        idx = np.flatnonzero(ok)[inb]
        out[idx] = img[v[inb].astype(int), u[inb].astype(int)]
    return out.reshape(width // 2, width, 3)


class CloudRenderer:
    """Batched equirectangular z-buffer rendering of a grey-level point cloud on the GPU."""

    def __init__(self, xyz: np.ndarray, gray: np.ndarray, device: torch.device):
        self.dev = device
        self.p = torch.as_tensor(xyz, dtype=torch.float32, device=device)
        self.g = torch.as_tensor(gray, dtype=torch.float32, device=device)

    def render(self, centres: torch.Tensor, width: int, near: float = 0.15, far: float = 1e9):
        """centres (B, 3) -> gray (B, H, W), mask (B, H, W)."""
        h = width // 2
        b = len(centres)
        v = self.p[None] - centres[:, None]  # B, N, 3
        r = v.norm(dim=-1)
        lon = torch.atan2(v[..., 1], v[..., 0])
        lat = torch.asin((v[..., 2] / r.clamp_min(1e-6)).clamp(-1, 1))
        x = ((lon + math.pi) / (2 * math.pi) * width).long().clamp(0, width - 1)
        y = ((math.pi / 2 - lat) / math.pi * h).long().clamp(0, h - 1)
        lin = (torch.arange(b, device=self.dev)[:, None] * (h * width) + y * width + x).reshape(-1)
        r = r.reshape(-1)
        valid = (r > near) & (r < far)
        r = torch.where(valid, r, torch.full_like(r, float("inf")))
        dmin = torch.full((b * h * width,), float("inf"), device=self.dev)
        dmin.scatter_reduce_(0, lin, r, reduce="amin")
        win = valid & (r <= dmin[lin])
        img = torch.zeros(b * h * width, device=self.dev)
        gray = self.g.repeat(b)
        img[lin[win]] = gray[win]
        mask = torch.isfinite(dmin)
        return img.view(b, h, width), mask.view(b, h, width)


def masked_ncc_yaw(photo: torch.Tensor, cloud: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Masked NCC between cloud panoramas (B, H, W) and the photo panorama (H, W) for every longitude shift.

    Returns (best ncc (B,), best shift in columns (B,)); shift k means cloud column j matches photo column j + k.
    Rows near the poles (nadir mask, ceiling glare) are dropped.
    """
    h, w = photo.shape
    band = slice(h // 8, h * 7 // 8)
    a = photo[band][None]
    m = mask[:, band].float()
    bb = cloud[:, band] * m
    fa, fa2 = torch.fft.rfft(a, dim=-1), torch.fft.rfft(a * a, dim=-1)

    def corr(x, fy):
        return torch.fft.irfft(torch.fft.rfft(x, dim=-1).conj() * fy, n=w, dim=-1).sum(1)

    n = m.sum((1, 2)).clamp_min(1)[:, None]
    sb = bb.sum((1, 2))[:, None]
    sbb = (bb * bb).sum((1, 2))[:, None]
    sa, saa, sab = corr(m, fa), corr(m, fa2), corr(bb, fa)
    cov = sab - sa * sb / n
    va = (saa - sa * sa / n).clamp_min(1e-9)
    vb = (sbb - sb * sb / n).clamp_min(1e-9)
    cc = cov / torch.sqrt(va * vb)
    # Masked NCC alone rewards poses at the edge of the cloud whose view is half empty; a true indoor pose
    # sees points almost everywhere, so scale by the covered share of the panorama.
    coverage = m.mean((1, 2))[:, None]
    cc = cc * coverage.sqrt()
    best, k = cc.max(dim=1)
    return best, k


# ----------------------------------------------------------------------------------------- pose search
def _free_candidates(xyz: np.ndarray, step: float, clearance: float, zs: np.ndarray) -> np.ndarray:
    from scipy.spatial import cKDTree

    tree = cKDTree(xyz)
    lo, hi = xyz.min(0), xyz.max(0)
    gx, gy = np.arange(lo[0] + step, hi[0], step), np.arange(lo[1] + step, hi[1], step)
    g = np.stack(np.meshgrid(gx, gy, zs, indexing="ij"), -1).reshape(-1, 3)
    d, _ = tree.query(g, distance_upper_bound=clearance)
    g = g[~np.isfinite(d)]
    # must have something below (a floor) and above (a ceiling) within 4 m: inside the building
    below = tree.query(g - [0, 0, 1.0], distance_upper_bound=1.2)[0]
    return g[np.isfinite(below)]


def _consistency(renderer: CloudRenderer, photo: torch.Tensor, pos, yaw_deg: float) -> float:
    """Correlation between nearby (0.5-3.5 m) point grey values and the photo at the given pose."""
    w = photo.shape[1]
    img, m = renderer.render(torch.as_tensor(np.array([pos]), dtype=torch.float32, device=renderer.dev), w,
                             near=0.5, far=3.5)
    shift = round(yaw_deg / 360 * w)
    ph = torch.roll(photo, -shift, dims=1)
    h = photo.shape[0]
    m = m[0].clone()
    m[: h // 6] = False
    m[-h // 6:] = False
    if m.sum() < 500:
        return 0.0
    a, b = ph[m], img[0][m]
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-9))


def recover_poses(
    e57_path: str | Path,
    xyz: np.ndarray,
    rgb: np.ndarray,
    progress: Progress = lambda _: None,
    device: str | None = None,
    stations: list[Station] | None = None,
) -> list[Station]:
    """Find position and heading of every image station of ``e57_path`` in the frame of ``xyz``.

    ``xyz``/``rgb`` should be the cloud in the E57 frame, downsampled to about 1.5-2 cm.
    """
    import open3d as o3d

    t0 = time.perf_counter()
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    stations = stations if stations is not None else list_stations(e57_path)
    reader = FaceReader(e57_path)
    gray = rgb.mean(1).astype(np.float32)

    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz.astype(np.float64)))
    pcd.colors = o3d.utility.Vector3dVector(np.repeat(gray[:, None], 3, 1).astype(np.float64))
    coarse = pcd.voxel_down_sample(0.05)
    cxyz = np.asarray(coarse.points, np.float32)
    coarse_r = CloudRenderer(cxyz, np.asarray(coarse.colors)[:, 0], dev)
    fine_r = CloudRenderer(xyz, gray, dev)

    # Heights: most setups stand on a tripod at a similar height, and registration software typically puts the
    # first setup at z = 0, so a band around z = 0 is searched first. Stations that stay unreliable (raised
    # under a ceiling, or in a low room) are searched again over the full floor-to-ceiling range.
    floor_z, ceil_z = np.percentile(cxyz[:, 2], [1, 99])
    passes = [("tripod band", np.arange(-0.6, 0.61, 0.1)),
              ("full height", np.arange(floor_z + 0.3, ceil_z - 0.15, 0.1))]
    renderers = (coarse_r, fine_r)
    for pi, (label, zs) in enumerate(passes):
        todo = [st for st in stations if not st.reliable]
        if not todo:
            break
        cands = _free_candidates(cxyz, 0.15, 0.15, zs)
        progress(f"Pose search ({label}): {len(todo)} stations, {len(cands):,} candidate positions")
        for st in todo:
            ts = time.perf_counter()
            res = _search_station(reader, st, cands, renderers, dev)
            if pi == 0 or res.margin > st.margin or (res.reliable and not st.reliable):
                st.position, st.yaw_deg, st.score = res.position, res.yaw_deg, res.score
                st.consistency, st.margin, st.reliable = res.consistency, res.margin, res.reliable
            progress(f"Station {stations.index(st) + 1}/{len(stations)}: ncc {st.score:.2f}, consistency "
                     f"{st.consistency:.2f} (margin {st.margin:+.2f}) {'ok' if st.reliable else 'UNRELIABLE'} "
                     f"[{time.perf_counter() - ts:.0f} s]")
    progress(f"Pose search done in {time.perf_counter() - t0:.0f} s: "
             f"{sum(s.reliable for s in stations)}/{len(stations)} reliable")
    return stations


def _search_station(reader: FaceReader, st: Station, cands: np.ndarray, renderers, dev) -> Station:
    """Coarse grid search over ``cands`` on the GPU, then local refinement of the best few."""
    coarse_r, fine_r = renderers
    cand_t = torch.as_tensor(cands, dtype=torch.float32, device=dev)
    batch = max(8, int(2.5e7 // max(len(coarse_r.p), 1)))
    ph_c = torch.as_tensor(photo_panorama(reader, st, 256, 512).mean(-1), device=dev)
    scores = torch.empty(len(cands), device=dev)
    for i in range(0, len(cands), batch):
        img, m = coarse_r.render(cand_t[i:i + batch], 256)
        scores[i:i + batch] = masked_ncc_yaw(ph_c, img, m)[0]
    top = torch.topk(scores, min(8, len(cands))).indices.tolist()

    ph_f = torch.as_tensor(photo_panorama(reader, st, 1024, 1024).mean(-1), device=dev)
    best = (-2.0, None, 0)
    for ti in top:
        c = cands[ti].astype(np.float64)
        cur = _score_one(fine_r, ph_f, c)
        step = 0.08
        while step >= 0.01:
            offs = np.vstack([np.eye(3), -np.eye(3)]) * step
            trial = torch.as_tensor(c + offs, dtype=torch.float32, device=dev)
            img, m = fine_r.render(trial, 1024)
            s, k = masked_ncc_yaw(ph_f, img, m)
            j = int(torch.argmax(s))
            if float(s[j]) > cur[0]:
                c, cur = c + offs[j], (float(s[j]), int(k[j]))
            else:
                step /= 2
        if cur[0] > best[0]:
            best = (cur[0], c, cur[1])
    score, pos, shift = best
    out = Station(st.name, st.faces, [float(v) for v in pos], shift / 1024 * 360.0, score)
    out.consistency = _consistency(fine_r, ph_f, pos, out.yaw_deg)
    perturbed = [_consistency(fine_r, ph_f, pos + d, out.yaw_deg) for d in
                 ([0.1, 0, 0], [-0.1, 0, 0], [0, 0.1, 0], [0, -0.1, 0])]
    perturbed += [_consistency(fine_r, ph_f, pos, out.yaw_deg + a) for a in (-2.0, 2.0)]
    out.margin = out.consistency - max(perturbed)
    out.reliable = out.consistency > 0.3 and out.margin > 0.03
    return out


def _score_one(r: CloudRenderer, photo: torch.Tensor, c) -> tuple[float, int]:
    img, m = r.render(torch.as_tensor(np.array([c]), dtype=torch.float32, device=r.dev), photo.shape[1])
    s, k = masked_ncc_yaw(photo, img, m)
    return float(s[0]), int(k[0])


# ------------------------------------------------------------------------------------------------ cache
def save_stations(stations: list[Station], path: str | Path) -> None:
    Path(path).write_text(json.dumps([asdict(s) for s in stations], indent=1), encoding="utf-8")


def load_stations(path: str | Path) -> list[Station]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [Station(**{**d, "faces": [Face(**f) for f in d["faces"]]}) for d in data]


# --------------------------------------------------------------------------------------- face projection
def project_to_face(station: Station, face: Face, xyz: np.ndarray, size: int):
    """Pixel coordinates (u, v) and depth of world points in ``face`` resized to ``size``; NaN outside."""
    r = station.cam_to_world(face)
    c = (xyz - np.asarray(station.position)) @ r  # world -> camera
    depth = -c[:, 2]
    s = size / face.width
    with np.errstate(divide="ignore", invalid="ignore"):
        u = c[:, 0] / depth * face.focal_px * s + face.cx * s
        v = -c[:, 1] / depth * face.focal_px * s + face.cy * s
    inside = (depth > 0.05) & (u >= 0) & (u < size) & (v >= 0) & (v < size)
    u[~inside] = np.nan
    v[~inside] = np.nan
    return u, v, depth
