"""S3DIS-style 13-class label set used by all segmentation models."""

from __future__ import annotations

import numpy as np

LABELS: dict[int, tuple[str, tuple[float, float, float]]] = {
    0: ("ceiling", (1.0, 0.0, 0.0)),
    1: ("floor", (0.0, 1.0, 0.0)),
    2: ("wall", (0.0, 0.0, 1.0)),
    3: ("beam", (1.0, 1.0, 0.0)),
    4: ("column", (1.0, 0.0, 1.0)),
    5: ("window", (0.0, 1.0, 1.0)),
    6: ("door", (0.5, 0.5, 0.5)),
    7: ("table", (1.0, 0.5, 0.0)),
    8: ("chair", (0.5, 0.0, 1.0)),
    9: ("sofa", (0.5, 1.0, 0.5)),
    10: ("bookcase", (0.5, 0.5, 1.0)),
    11: ("board", (1.0, 0.5, 0.5)),
    12: ("clutter", (0.0, 0.0, 0.0)),
}

NUM_CLASSES = len(LABELS)
CLASS_NAMES = [LABELS[i][0] for i in range(NUM_CLASSES)]
COLOR_MAP = np.array([LABELS[i][1] for i in range(NUM_CLASSES)], dtype=np.float32)
NAME_TO_ID = {name: i for i, name in enumerate(CLASS_NAMES)}

STRUCTURAL = {"ceiling", "floor", "wall", "beam", "column", "window", "door"}
FURNITURE = {"table", "chair", "sofa", "bookcase", "board"}

# Building-element classes beyond S3DIS, produced by the multi-view vision labeller (never by PointNet++,
# whose output stays 0..12). Ids are stable: append, never renumber.
EXTENDED_LABELS: dict[int, tuple[str, tuple[float, float, float]]] = {
    13: ("radiator", (0.90, 0.30, 0.10)),
    14: ("light", (1.00, 0.95, 0.40)),
    15: ("pipe", (0.80, 0.55, 0.20)),
    16: ("duct", (0.60, 0.70, 0.75)),
    17: ("air_terminal", (0.30, 0.80, 0.90)),
    18: ("cable_tray", (0.45, 0.45, 0.20)),
    19: ("electrical_panel", (0.85, 0.20, 0.55)),
    20: ("socket_switch", (0.95, 0.60, 0.80)),
    21: ("sensor", (0.40, 0.90, 0.40)),
    22: ("fire_equipment", (0.95, 0.10, 0.10)),
    23: ("tank", (0.70, 0.20, 0.20)),
    24: ("sanitary", (0.70, 0.90, 1.00)),
    25: ("cabinet", (0.55, 0.35, 0.15)),
    26: ("screen", (0.15, 0.15, 0.35)),
    27: ("stair", (0.60, 0.40, 0.70)),
    28: ("railing", (0.35, 0.60, 0.35)),
}
ALL_LABELS = {**LABELS, **EXTENDED_LABELS}
ALL_CLASS_NAMES = [ALL_LABELS[i][0] for i in range(len(ALL_LABELS))]
ALL_NAME_TO_ID = {name: i for i, name in enumerate(ALL_CLASS_NAMES)}
ALL_COLOR_MAP = np.array([ALL_LABELS[i][1] for i in range(len(ALL_LABELS))], dtype=np.float32)


def colors_for(labels: np.ndarray) -> np.ndarray:
    """RGB colors in [0, 1] for an array of label ids (base or extended)."""
    return ALL_COLOR_MAP[np.asarray(labels, dtype=np.int64)]


def labels_from_colors(colors: np.ndarray) -> np.ndarray:
    """Nearest-color lookup, for clouds whose labels were stored as colors."""
    d = np.linalg.norm(colors[:, None, :] - COLOR_MAP[None, :, :], axis=2)
    return d.argmin(axis=1)
