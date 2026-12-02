"""The Insight metadata entries of one frame: objects or poses in frame pixels. The segments
come from the shared `sima_examples.segmentation_egress`.

Mirrors src/cpp/utils/insight_metadata.h, so both implementations send the same JSON.
"""

from __future__ import annotations

import math

import numpy as np
from sima_examples.segmentation_egress import round_confidence

UNKNOWN_LABEL = "unknown"
# The order in which the BoxDecode pose payload emits the 17 COCO keypoints. Insight joins the
# skeleton by these names.
COCO_KEYPOINT_NAMES = (
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
    "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle",
)


def round_pixel(value: float) -> int:
    """Rounds half away from zero, as C++ std::lround does."""
    return math.floor(value + 0.5) if value >= 0 else math.ceil(value - 0.5)


def label(labels: list[str], class_id: int) -> str:
    return labels[class_id] if 0 <= class_id < len(labels) else UNKNOWN_LABEL


def objects(boxes, labels: list[str], frame_w: int, frame_h: int) -> list[dict]:
    """The `objects` entries of `boxes`, `pyneat.detections.Box` records in frame pixels."""
    entries = []
    for index, box in enumerate(boxes, start=1):
        x = max(0, int(box.x1))
        y = max(0, int(box.y1))
        width = max(0, min(int(box.x2 - box.x1), frame_w - x))
        height = max(0, min(int(box.y2 - box.y1), frame_h - y))
        entries.append(
            {
                "id": f"obj_{index}",
                "label": label(labels, int(box.class_id)),
                "confidence": round_confidence(box.score),
                "bbox": [float(x), float(y), float(width), float(height)],
            }
        )
    return entries


def poses(boxes: np.ndarray, keypoints: np.ndarray) -> list[dict]:
    """The `poses` entries of `boxes` [N, 6] in frame pixels and their `keypoints` [N, 17, 3]
    (x, y, visibility)."""
    if len(boxes) != len(keypoints):
        raise RuntimeError(
            f"pose decode returned {len(boxes)} boxes but {len(keypoints)} keypoint sets"
        )
    entries = []
    for index, (box, points) in enumerate(zip(boxes, keypoints), start=1):
        entries.append(
            {
                "id": f"pose_{index}",
                "label": "person",
                "confidence": round_confidence(box[4]),
                "bbox": [
                    round_pixel(box[0]),
                    round_pixel(box[1]),
                    round_pixel(max(0.0, box[2] - box[0])),
                    round_pixel(max(0.0, box[3] - box[1])),
                ],
                "keypoints": [
                    {
                        "name": name,
                        "x": round_pixel(x),
                        "y": round_pixel(y),
                        "confidence": round_confidence(visibility),
                    }
                    for name, (x, y, visibility) in zip(COCO_KEYPOINT_NAMES, points)
                ],
            }
        )
    return entries
