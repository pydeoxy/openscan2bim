"""Point cloud container and readers/writers for E57, LAS/LAZ, PLY, PCD, XYZ/PTS."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SUPPORTED_EXTENSIONS = {".e57", ".las", ".laz", ".ply", ".pcd", ".xyz", ".xyzrgb", ".pts", ".npz"}


@dataclass
class PointCloud:
    xyz: np.ndarray  # (N, 3) float64, metres
    rgb: np.ndarray | None = None  # (N, 3) float32 in [0, 1]
    normals: np.ndarray | None = None  # (N, 3) float32
    labels: np.ndarray | None = None  # (N,) int16 semantic class
    instances: np.ndarray | None = None  # (N,) int32 instance id (-1 = none)
    meta: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.xyz)

    def subset(self, idx: np.ndarray) -> PointCloud:
        def pick(a):
            return None if a is None else a[idx]

        return PointCloud(
            self.xyz[idx], pick(self.rgb), pick(self.normals), pick(self.labels), pick(self.instances),
            dict(self.meta),
        )

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        return self.xyz.min(axis=0), self.xyz.max(axis=0)

    # ---- open3d bridge -------------------------------------------------------------
    def to_o3d(self):
        import open3d as o3d

        pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(self.xyz))
        if self.rgb is not None:
            pcd.colors = o3d.utility.Vector3dVector(self.rgb.astype(np.float64))
        if self.normals is not None:
            pcd.normals = o3d.utility.Vector3dVector(self.normals.astype(np.float64))
        return pcd

    @classmethod
    def from_o3d(cls, pcd) -> PointCloud:
        xyz = np.asarray(pcd.points, dtype=np.float64)
        rgb = np.asarray(pcd.colors, dtype=np.float32) if pcd.has_colors() else None
        nrm = np.asarray(pcd.normals, dtype=np.float32) if pcd.has_normals() else None
        return cls(xyz, rgb, nrm)

    # ---- native format -------------------------------------------------------------
    def save_npz(self, path: str | Path) -> Path:
        path = Path(path)
        arrays = {"xyz": self.xyz}
        for name in ("rgb", "normals", "labels", "instances"):
            value = getattr(self, name)
            if value is not None:
                arrays[name] = value
        import json

        arrays["meta"] = np.array(json.dumps(self.meta))
        np.savez_compressed(path, **arrays)
        return path

    @classmethod
    def load_npz(cls, path: str | Path) -> PointCloud:
        import json

        with np.load(path, allow_pickle=False) as z:
            get = lambda k: z[k] if k in z.files else None  # noqa: E731
            meta = json.loads(str(z["meta"])) if "meta" in z.files else {}
            return cls(z["xyz"], get("rgb"), get("normals"), get("labels"), get("instances"), meta)


def read_point_cloud(path: str | Path) -> PointCloud:
    """Read any supported format into a PointCloud (xyz in metres)."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported point cloud format '{ext}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}")
    if not path.exists():
        raise FileNotFoundError(path)

    if ext == ".npz":
        pc = PointCloud.load_npz(path)
    elif ext in {".las", ".laz"}:
        pc = _read_las(path)
    elif ext == ".e57":
        pc = _read_e57(path)
    else:
        import open3d as o3d

        pcd = o3d.io.read_point_cloud(str(path))
        if len(pcd.points) == 0:
            raise ValueError(f"No points could be read from {path.name}")
        pc = PointCloud.from_o3d(pcd)
    pc.meta.setdefault("source", path.name)
    return pc


def _read_las(path: Path) -> PointCloud:
    import laspy

    las = laspy.read(path)
    xyz = np.column_stack([las.x, las.y, las.z]).astype(np.float64)
    rgb = None
    if {"red", "green", "blue"} <= set(las.point_format.dimension_names):
        rgb = np.column_stack([las.red, las.green, las.blue]).astype(np.float32)
        scale = 65535.0 if rgb.max() > 255 else 255.0
        rgb /= scale
    return PointCloud(xyz, rgb)


def _read_e57(path: Path) -> PointCloud:
    import pye57

    e57 = pye57.E57(str(path))
    xyzs, rgbs = [], []
    for i in range(e57.scan_count):
        try:
            data = e57.read_scan(i, colors=True, ignore_missing_fields=True, transform=True)
        except Exception:  # scans without color fields
            data = e57.read_scan(i, colors=False, ignore_missing_fields=True, transform=True)
        xyz = np.column_stack([data["cartesianX"], data["cartesianY"], data["cartesianZ"]])
        xyzs.append(xyz)
        if "colorRed" in data:
            rgbs.append(np.column_stack([data["colorRed"], data["colorGreen"], data["colorBlue"]]) / 255.0)
    xyz = np.concatenate(xyzs).astype(np.float64)
    rgb = np.concatenate(rgbs).astype(np.float32) if len(rgbs) == len(xyzs) else None
    return PointCloud(xyz, rgb)


def write_ply(pc: PointCloud, path: str | Path, colors: np.ndarray | None = None) -> Path:
    import open3d as o3d

    pcd = pc.to_o3d()
    if colors is not None:
        pcd.colors = o3d.utility.Vector3dVector(np.asarray(colors, dtype=np.float64))
    o3d.io.write_point_cloud(str(path), pcd)
    return Path(path)
