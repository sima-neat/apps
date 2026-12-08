"""Greedy non-maximum suppression on the host, for the models whose boxes Neat does not decode.

Mirrors support/cpp/sima_examples/nms.h.
"""

from __future__ import annotations

import numpy as np


def box_iou(box, boxes) -> np.ndarray:
    """The intersection over union of `box` with each row of `boxes`, all as x1, y1, x2, y2 in
    one unit. A box with x2 < x1 or y2 < y1 has no area, and an empty union gives 0."""
    box = np.asarray(box, dtype=np.float32)
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    overlap_w = np.maximum(0.0, np.minimum(box[2], boxes[:, 2]) - np.maximum(box[0], boxes[:, 0]))
    overlap_h = np.maximum(0.0, np.minimum(box[3], boxes[:, 3]) - np.maximum(box[1], boxes[:, 1]))
    overlap = overlap_w * overlap_h
    area = np.maximum(0.0, box[2] - box[0]) * np.maximum(0.0, box[3] - box[1])
    areas = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    union = area + areas - overlap
    return np.divide(overlap, union, out=np.zeros_like(overlap), where=union > 0)


def keep_after_nms(boxes, scores, nms_iou: float, max_detections: int) -> np.ndarray:
    """The indices of the boxes greedy non-maximum suppression keeps, highest score first.

    `boxes` is N x 4, as x1, y1, x2, y2 in one unit, pixels or normalized, and `scores` holds N
    scores. Equal scores keep their input order. A box is dropped when its overlap with a kept
    box is above `nms_iou`. The search stops once `max_detections` boxes are kept.
    """
    boxes = np.asarray(boxes, dtype=np.float32)
    scores = np.asarray(scores, dtype=np.float32)
    if boxes.ndim != 2 or boxes.shape[1] != 4:
        raise ValueError(f"keep_after_nms needs N x 4 boxes, got shape {boxes.shape}")
    if scores.shape != (len(boxes),):
        raise ValueError(f"keep_after_nms needs {len(boxes)} scores, got shape {scores.shape}")
    if max_detections < 1:
        raise ValueError(f"keep_after_nms needs max_detections of 1 or more, got {max_detections}")
    order = np.argsort(-scores, kind="stable")
    keep: list[int] = []
    while order.size > 0 and len(keep) < max_detections:
        best, order = order[0], order[1:]
        keep.append(int(best))
        order = order[box_iou(boxes[best], boxes[order]) <= nms_iou]
    return np.array(keep, dtype=np.intp)
