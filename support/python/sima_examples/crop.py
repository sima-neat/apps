"""Crop one detected object from a frame, for a model that looks at the object alone.

Python only: no C++ example crops an object for another model.
"""

from __future__ import annotations

import numpy as np

MIN_CROP_SIDE = 8
# Share of the box's size kept around it, so the crop shows the object's edges.
CROP_MARGIN = 0.08


def crop_box(frame: np.ndarray, box) -> np.ndarray | None:
    """The box's pixels with a small margin, or None when too little of it is in the frame for
    the model to read."""
    height, width = frame.shape[:2]
    pad_x, pad_y = (box.x2 - box.x1) * CROP_MARGIN, (box.y2 - box.y1) * CROP_MARGIN
    x1 = max(0, int(box.x1 - pad_x))
    y1 = max(0, int(box.y1 - pad_y))
    x2 = min(width, int(box.x2 + pad_x))
    y2 = min(height, int(box.y2 + pad_y))
    if x2 - x1 < MIN_CROP_SIDE or y2 - y1 < MIN_CROP_SIDE:
        return None
    return np.ascontiguousarray(frame[y1:y2, x1:x2])
