"""Score vision labels against a design IFC registered to the scan.

    uv run python scripts/eval_vision_labels.py data/dev/smartlab_pre.npz data/dev/model.json \
        docs/smartLab.ifc data/dev/smartlab_vision.npz [--baseline data/dev/smartlab_seg.npz]

Per element group (doors, windows, pipes, ducts, lights, wall devices, furniture, stairs):
  observable  design elements whose registered box (grown by 10 cm) holds >= 20 scan points; elements hidden in
              walls or above ceilings cannot be labelled from photos and are left out
  recall      share of observable elements holding >= ``hit`` points labelled with one of the group's classes
  precision   share of the points labelled with the group's classes that lie inside some element of the group;
              a lower bound wherever the design omits objects (furniture, loose equipment)
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from openscan2bim.scan2bim.cloud import PointCloud
from openscan2bim.scan2bim.register import register_ifc
from openscan2bim.segmentation.labels import ALL_NAME_TO_ID

GROUPS = {
    # group: (label names, hit threshold in points, element selector)
    "door": (["door"], 30, lambda e, t: e.is_a("IfcDoor")),
    "window": (["window"], 30, lambda e, t: e.is_a("IfcWindow")),
    "stair": (["stair"], 30, lambda e, t: e.is_a("IfcStair")),
    "pipe": (["pipe"], 5, lambda e, t: (e.is_a("IfcFlowSegment") and t.startswith("Pipe"))
             or e.is_a("IfcFlowFitting") or e.is_a("IfcFlowController")),
    "duct": (["duct"], 10, lambda e, t: (e.is_a("IfcFlowSegment") and "Duct" in t)
             or e.is_a("IfcFlowTreatmentDevice")),
    "light": (["light"], 3, lambda e, t: e.is_a("IfcFlowTerminal") and any(k in t for k in ("Light", "Lumin", "Lamp"))),
    "wall device": (["socket_switch", "sensor"], 2, lambda e, t: e.is_a("IfcDistributionControlElement")
                    or (e.is_a("IfcBuildingElementProxy") and any(k in t for k in ("Control", "Junction", "Touch")))),
    "furniture": (["table", "chair", "sofa", "bookcase", "cabinet", "board"], 30,
                  lambda e, t: e.is_a("IfcFurnishingElement")),
}


def element_boxes(ifc_path, reg, grow: float = 0.10):
    import ifcopenshell
    import ifcopenshell.geom

    settings = ifcopenshell.geom.settings()
    settings.set("use-world-coords", True)
    f = ifcopenshell.open(str(ifc_path))
    boxes = {g: [] for g in GROUPS}
    for el in f.by_type("IfcElement"):
        t = el.ObjectType or el.Name or ""
        groups = [g for g, (_, _, sel) in GROUPS.items() if sel(el, t)]
        if not groups:
            continue
        try:
            v = np.asarray(ifcopenshell.geom.create_shape(settings, el).geometry.verts).reshape(-1, 3)
        except Exception:  # noqa: BLE001, S112 - skip elements IfcOpenShell cannot mesh
            continue
        v = reg.apply(v)
        for g in groups:
            boxes[g].append((v.min(0) - grow, v.max(0) + grow))
    return boxes


def inside(xyz: np.ndarray, lo, hi) -> np.ndarray:
    return np.all((xyz >= lo) & (xyz <= hi), axis=1)


def score(xyz, labels, boxes) -> dict:
    out = {}
    for g, (names, hit, _) in GROUPS.items():
        ids = [ALL_NAME_TO_ID[n] for n in names]
        lab = np.isin(labels, ids)
        observable = found = 0
        in_any = np.zeros(len(xyz), bool)
        for lo, hi in boxes[g]:
            m = inside(xyz, lo, hi)
            in_any |= m
            if m.sum() >= 20:
                observable += 1
                found += int((lab & m).sum() >= hit)
        out[g] = {"design": len(boxes[g]), "observable": observable, "found": found,
                  "recall": round(found / observable, 3) if observable else None,
                  "labelled_points": int(lab.sum()),
                  "precision": round(float((lab & in_any).sum() / lab.sum()), 3) if lab.sum() else None}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cloud")
    ap.add_argument("model")
    ap.add_argument("ifc")
    ap.add_argument("vision")
    ap.add_argument("--baseline", help="segmented .npz whose labels (PointNet++) are scored the same way")
    a = ap.parse_args()

    pc = PointCloud.load_npz(a.cloud)
    with open(a.model, encoding="utf-8") as f:
        model = json.load(f)
    floor_z = min(s["elevation"] for s in model["storeys"])
    reg = register_ifc(a.ifc, pc, floor_z)
    print(f"registration: fitness {reg.fitness}, rmse {reg.rmse} m, rotation {reg.rotation_deg}")
    boxes = element_boxes(a.ifc, reg)

    vis = np.load(a.vision)["labels"]
    rows = {"vision": score(pc.xyz, vis, boxes)}
    if a.baseline:
        base = PointCloud.load_npz(a.baseline)
        assert len(base) == len(pc), "baseline must label the same points"
        rows["pointnet"] = score(pc.xyz, base.labels, boxes)

    print(f"{'group':12} {'design':>6} {'observ':>6} | " + " | ".join(f"{k:^27}" for k in rows))
    print(f"{'':12} {'':>6} {'':>6} | " + " | ".join(f"{'found':>6} {'recall':>6} {'prec':>6} {'pts':>6}" for _ in rows))
    for g in GROUPS:
        first = rows["vision"][g]
        cells = []
        for r in rows.values():
            s = r[g]
            rec = "-" if s["recall"] is None else f"{s['recall']:.2f}"
            prec = "-" if s["precision"] is None else f"{s['precision']:.2f}"
            cells.append(f"{s['found']:>6} {rec:>6} {prec:>6} {s['labelled_points']:>6}")
        print(f"{g:12} {first['design']:>6} {first['observable']:>6} | " + " | ".join(cells))
    with open(a.vision.replace(".npz", "_eval.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
