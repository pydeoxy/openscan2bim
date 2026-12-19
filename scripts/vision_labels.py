"""Label a preprocessed cloud from the scanner photos in its E57 file (poses from recover_e57_poses.py).

    uv run --extra vision python scripts/vision_labels.py data/dev/smartlab_pre.npz \
        docs/SmartLab_2024_E57_Single_5mm.e57 data/dev/smartlab_stations.json data/dev/smartlab_vision \
        [--detector owlv2|grounding-dino]

Writes <out>.npz (labels, confidence, observed per point), <out>_objects.json and <out>.ply (label colours,
unlabelled points grey) for inspection.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from openscan2bim.scan2bim.cloud import PointCloud, write_ply
from openscan2bim.segmentation.labels import colors_for
from openscan2bim.vision.e57_images import load_stations
from openscan2bim.vision.labeller import label_points
from openscan2bim.vision.segmenters import PromptSegmenter


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cloud")
    ap.add_argument("e57")
    ap.add_argument("stations")
    ap.add_argument("out")
    ap.add_argument("--detector", default="owlv2")
    a = ap.parse_args()

    pc = PointCloud.load_npz(a.cloud)
    t = np.array(pc.meta.get("to_source", np.eye(4)))
    xyz_src = pc.xyz @ t[:3, :3].T + t[:3, 3]
    stations = load_stations(a.stations)
    t0 = time.perf_counter()
    seg = PromptSegmenter(a.detector)
    print(f"models loaded in {time.perf_counter() - t0:.0f} s", flush=True)
    res = label_points(xyz_src, a.e57, stations, seg, progress=lambda m: print(m, flush=True))
    print(f"labelled in {res.seconds:.0f} s\n{res.summary()}")
    print(json.dumps(res.counts(), indent=1))

    np.savez_compressed(a.out + ".npz", labels=res.labels, confidence=res.confidence, observed=res.observed)
    with open(a.out + "_objects.json", "w", encoding="utf-8") as f:
        json.dump({"detector": a.detector, "objects": res.objects}, f, indent=1)
    col = np.full((len(pc), 3), 0.6, np.float32)
    lab = res.labels >= 0
    col[lab] = colors_for(res.labels[lab])
    write_ply(pc, a.out + ".ply", colors=col)


if __name__ == "__main__":
    main()
