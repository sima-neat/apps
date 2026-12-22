"""Draw what Insight shows: the segments on their image, and depth in color."""

from __future__ import annotations

import cv2
import numpy as np

OUTLINE_BGR = (0, 255, 0)


def draw_segments(bgr: np.ndarray, segments: list[dict]) -> None:
    """Draw each segment's outline, label, and score on the image itself."""
    for segment in segments:
        outline = np.array(segment["mask"], dtype=np.int32)
        cv2.polylines(bgr, [outline], True, OUTLINE_BGR, 2)
        x, y = segment["bbox"][:2]
        text = f"{segment['label']} {segment['confidence']:.2f}"
        # The text stays inside the image for a segment at the top edge.
        cv2.putText(
            bgr, text, (x, max(y - 6, 16)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, OUTLINE_BGR, 2
        )


def color_depth(depth: np.ndarray) -> np.ndarray:
    """Depth as a BGR image in the Inferno colormap, scaled within the image, nearer brighter."""
    scaled = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
    return cv2.applyColorMap(255 - scaled, cv2.COLORMAP_INFERNO)
