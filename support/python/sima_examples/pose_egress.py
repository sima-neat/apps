"""Build the `poses` entries Insight draws as COCO skeletons.

Mirrors `sima_examples::pose_egress` in support/cpp/sima_examples/pose_egress.h, so the C++ and
Python examples send the same JSON.
"""

from __future__ import annotations

import math

import numpy as np

# The order in which the BoxDecode pose payload emits the 17 COCO keypoints. Insight joins the
# skeleton by these names.
COCO_KEYPOINT_NAMES = (
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
    "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle",
)


def round_confidence(value: float) -> float:
    """A score rounded to three decimals, as C++ rounds it."""
    return math.floor(float(value) * 1000.0 + 0.5) / 1000.0


def round_pixel(value: float) -> int:
    """Rounds half away from zero, as C++ std::lround does."""
    return math.floor(value + 0.5) if value >= 0 else math.ceil(value - 0.5)


def poses(boxes: np.ndarray, keypoints: np.ndarray) -> list[dict]:
    """The `poses` entries of `boxes` [N, 6] (x1, y1, x2, y2, score, class_id) in frame pixels
    and their `keypoints` [N, 17, 3] (x, y, visibility). A pose has no `id`, because Insight
    colors a pose by its `id` and an index in one frame would change a person's color."""
    if len(boxes) != len(keypoints):
        raise RuntimeError(
            f"pose decode returned {len(boxes)} boxes but {len(keypoints)} keypoint sets"
        )
    return [
        {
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
        for box, points in zip(boxes, keypoints)
    ]


def decoded_poses(decoded) -> list[dict]:
    """The `poses` entries of one `pyneat.decode_pose` result. A frame with nobody found has
    zero rows."""
    return poses(
        decoded.boxes.to_numpy().reshape(-1, 6),
        decoded.keypoints.to_numpy().reshape(-1, len(COCO_KEYPOINT_NAMES), 3),
    )
