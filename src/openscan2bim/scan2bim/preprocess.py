"""Preprocessing: downsample, denoise, normals, gravity + Manhattan alignment.

The output cloud lives in an *aligned frame*: z up, floor at z≈0 is not enforced (storeys are
detected later), and the dominant wall direction is rotated onto the x axis. ``meta["to_source"]``
stores the 4x4 matrix that maps aligned coordinates back to the original scan coordinates.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from openscan2bim.scan2bim.cloud import PointCloud


@dataclass
class PreprocessReport:
    input_points: int
    output_points: int
    removed_outliers: int
    tilt_correction_deg: float
    yaw_correction_deg: float
    bounds_min: list[float]
    bounds_max: list[float]

    def summary(self) -> str:
        size = np.subtract(self.bounds_max, self.bounds_min)
        return (
            f"{self.input_points:,} -> {self.output_points:,} points "
            f"({self.removed_outliers:,} outliers removed). Tilt corrected {self.tilt_correction_deg:.2f}°, "
            f"walls aligned by rotating {self.yaw_correction_deg:.2f}°. "
            f"Extent {size[0]:.2f} x {size[1]:.2f} x {size[2]:.2f} m."
        )


def _rotation_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Rotation matrix taking unit vector a onto unit vector b."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v, c = np.cross(a, b), float(np.dot(a, b))
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * (1 / (1 + c))


def estimate_up(normals: np.ndarray) -> np.ndarray:
    """Refine the up vector from near-vertical normals (floors/ceilings), assuming roughly z-up input."""
    nz = normals[np.abs(normals[:, 2]) > 0.9]
    if len(nz) < 100:
        return np.array([0.0, 0.0, 1.0])
    nz = nz * np.sign(nz[:, 2:3])
    up = np.median(nz, axis=0)
    return up / np.linalg.norm(up)


def dominant_yaw(normals: np.ndarray) -> float:
    """Dominant wall orientation (radians, modulo 90°) from horizontal normals."""
    h = normals[np.abs(normals[:, 2]) < 0.2]
    if len(h) < 100:
        return 0.0
    ang = np.arctan2(h[:, 1], h[:, 0])
    # Map to [0, 90°) and use the circular mean of 4*angle.
    a4 = 4 * ang
    return float(np.arctan2(np.sin(a4).mean(), np.cos(a4).mean()) / 4)


def preprocess(
    pc: PointCloud,
    voxel: float = 0.02,
    outlier_neighbors: int = 20,
    outlier_std: float = 2.0,
    normal_radius: float = 0.08,
    align: bool = True,
) -> tuple[PointCloud, PreprocessReport]:
    import open3d as o3d

    n_in = len(pc)
    pcd = pc.to_o3d().voxel_down_sample(voxel)
    n_down = len(pcd.points)
    pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=outlier_neighbors, std_ratio=outlier_std)
    removed = n_down - len(pcd.points)
    pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=normal_radius, max_nn=30))

    xyz = np.asarray(pcd.points)
    normals = np.asarray(pcd.normals)
    centroid = xyz.mean(axis=0)

    transform = np.eye(4)
    tilt = yaw = 0.0
    if align:
        up = estimate_up(normals)
        r_tilt = _rotation_between(up, np.array([0.0, 0.0, 1.0]))
        tilt = float(np.degrees(np.arccos(np.clip(up[2], -1, 1))))
        n_tilted = normals @ r_tilt.T
        yaw_rad = dominant_yaw(n_tilted)
        yaw = float(np.degrees(yaw_rad))
        c, s = np.cos(-yaw_rad), np.sin(-yaw_rad)
        r_yaw = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        rot = r_yaw @ r_tilt
        transform[:3, :3] = rot
        xyz = (xyz - centroid) @ rot.T
        normals = normals @ rot.T
        transform[:3, 3] = -rot @ centroid
    else:
        xyz = xyz - centroid
        transform[:3, 3] = -centroid

    # Orient normals towards the local interior: for indoor scans, towards the centroid in xy.
    out = PointCloud(xyz, None, normals.astype(np.float32))
    o = out.to_o3d()
    o.orient_normals_towards_camera_location(np.array([0.0, 0.0, 0.0]))
    out.normals = np.asarray(o.normals, dtype=np.float32)
    if pcd.has_colors():
        out.rgb = np.asarray(pcd.colors, dtype=np.float32)
    out.meta = dict(pc.meta)
    out.meta["to_source"] = np.linalg.inv(transform).tolist()
    out.meta["voxel"] = voxel

    lo, hi = out.bounds()
    report = PreprocessReport(n_in, len(out), removed, tilt, yaw, lo.round(3).tolist(), hi.round(3).tolist())
    return out, report
