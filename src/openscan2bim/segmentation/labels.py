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


def colors_for(labels: np.ndarray) -> np.ndarray:
    """RGB colors in [0, 1] for an array of label ids."""
    return COLOR_MAP[np.asarray(labels, dtype=np.int64)]


def labels_from_colors(colors: np.ndarray) -> np.ndarray:
    """Nearest-color lookup, for clouds whose labels were stored as colors."""
    d = np.linalg.norm(colors[:, None, :] - COLOR_MAP[None, :, :], axis=2)
    return d.argmin(axis=1)
