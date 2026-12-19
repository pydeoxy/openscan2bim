"""Recover the station poses of the photos in an E57 file and save them as JSON.

    uv run python scripts/recover_e57_poses.py docs/scan.e57 data/dev/scan_stations.json [--resume]

--resume keeps the reliable stations of an existing output file and searches only the others again.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import open3d as o3d

from openscan2bim.scan2bim.cloud import read_point_cloud
from openscan2bim.vision.e57_images import load_stations, recover_poses, save_stations


def main(src: str, out: str, resume: bool = False) -> None:
    t = time.perf_counter()
    pc = read_point_cloud(src)
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pc.xyz))
    pcd.colors = o3d.utility.Vector3dVector(pc.rgb.astype(np.float64))
    d = pcd.voxel_down_sample(0.015)
    print(f"read {len(pc):,} points -> {len(d.points):,} in {time.perf_counter() - t:.0f} s", flush=True)
    prior = load_stations(out) if resume and Path(out).exists() else None
    stations = recover_poses(src, np.asarray(d.points, np.float32), np.asarray(d.colors, np.float32),
                             progress=lambda m: print(m, flush=True), stations=prior)
    save_stations(stations, out)
    print("saved", out)


if __name__ == "__main__":
    main(*sys.argv[1:3], resume="--resume" in sys.argv)
