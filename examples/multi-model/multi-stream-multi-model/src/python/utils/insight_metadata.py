"""The Insight metadata entries of one frame: objects in frame pixels. The segments come from
the shared `sima_examples.segmentation_egress`, and the poses from `sima_examples.pose_egress`.

Mirrors src/cpp/utils/insight_metadata.h, so both implementations send the same JSON.
"""

from __future__ import annotations

from sima_examples.segmentation_egress import round_confidence

UNKNOWN_LABEL = "unknown"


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
