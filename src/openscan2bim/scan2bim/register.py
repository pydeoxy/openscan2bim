"""Register a design IFC to a preprocessed scan (plan rotation/mirror + translation, floor height).

Wall surfaces of the IFC at 1-2 m height are matched to the scan's vertical points at the same height with
2D ICP from every 90-degree rotation, with and without mirroring, and a few start offsets. Assumes the scan
is gravity-aligned (preprocessing does this) and the IFC is a plan-orthogonal model of the same building.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from openscan2bim.scan2bim.cloud import PointCloud


@dataclass
class Registration:
    matrix: list[list[float]]  # 4x4: IFC world coordinates -> scan (aligned) frame
    fitness: float  # share of IFC wall samples with a scan point within the final ICP distance
    rmse: float  # metres, over those samples
    rotation_deg: int
    mirrored: bool

    def apply(self, pts: np.ndarray) -> np.ndarray:
        T = np.asarray(self.matrix)
        return pts @ T[:3, :3].T + T[:3, 3]


def ifc_wall_samples(ifc_path, spacing: float = 0.03) -> np.ndarray:
    import ifcopenshell
    import ifcopenshell.geom

    from openscan2bim.segmentation.finetune import sample_mesh

    settings = ifcopenshell.geom.settings()
    settings.set("use-world-coords", True)
    f = ifcopenshell.open(str(ifc_path))
    rng = np.random.default_rng(0)
    pts = []
    for el in f.by_type("IfcWall"):
        try:
            shape = ifcopenshell.geom.create_shape(settings, el)
        except Exception:  # noqa: BLE001 - skip elements IfcOpenShell cannot mesh
            continue
        v = np.asarray(shape.geometry.verts).reshape(-1, 3)
        t = np.asarray(shape.geometry.faces).reshape(-1, 3)
        pts.append(sample_mesh(v, t, spacing, noise_fraction=0.0, rng=rng))
    if not pts:
        raise ValueError("The IFC has no wall geometry to register with.")
    return np.concatenate(pts)


def register_ifc(ifc_path, pc: PointCloud, floor_z: float) -> Registration:
    """``floor_z``: the scan's storey floor (the IFC's z = 0 is mapped onto it)."""
    import open3d as o3d

    if pc.normals is None:
        raise ValueError("Run preprocessing first (normals are required).")
    walls = ifc_wall_samples(ifc_path)
    walls = walls[(walls[:, 2] > walls[:, 2].min() + 1.0) & (walls[:, 2] < walls[:, 2].min() + 2.0)]
    band = (np.abs(pc.normals[:, 2]) < 0.3) & (pc.xyz[:, 2] > floor_z + 1.0) & (pc.xyz[:, 2] < floor_z + 2.0)

    def flat(p):
        q = np.zeros((len(p), 3))
        q[:, :2] = p[:, :2]
        return o3d.geometry.PointCloud(o3d.utility.Vector3dVector(q)).voxel_down_sample(0.03)

    src, tgt = flat(walls), flat(pc.xyz[band])
    S, Tp = np.asarray(src.points), np.asarray(tgt.points)
    est = o3d.pipelines.registration.TransformationEstimationPointToPoint()
    best = None
    for mirror in (False, True):
        for k in range(4):
            a = k * np.pi / 2
            R = np.eye(3)
            R[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
            if mirror:
                R = R @ np.diag([-1.0, 1, 1])
            sp = S @ R.T
            centre = (Tp.min(0) + Tp.max(0))[:2] / 2 - (sp.min(0) + sp.max(0))[:2] / 2
            for dx in (-0.5, 0.0, 0.5):
                for dy in (-0.5, 0.0, 0.5):
                    init = np.eye(4)
                    init[:3, :3] = R
                    init[:2, 3] = centre + [dx, dy]
                    r = o3d.pipelines.registration.registration_icp(
                        src, tgt, 0.25, init, est, o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=60))
                    r = o3d.pipelines.registration.registration_icp(
                        src, tgt, 0.06, r.transformation, est,
                        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=100))
                    score = r.fitness - 5 * r.inlier_rmse
                    if best is None or score > best[0]:
                        best = (score, r, k, mirror)
    _, r, k, mirror = best
    T = np.array(r.transformation)
    T[2, :] = [0, 0, 1, floor_z]
    return Registration(T.tolist(), round(float(r.fitness), 3), round(float(r.inlier_rmse), 4), 90 * k, mirror)
