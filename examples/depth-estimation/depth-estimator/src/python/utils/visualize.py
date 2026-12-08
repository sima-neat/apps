"""The saved depth view: the image, its depth, and the model's confidence side by side.
src/cpp/utils/visualize.h does the same in C++."""

from __future__ import annotations

import cv2
import numpy as np


def plane(values: np.ndarray) -> np.ndarray:
    """One output map as a height x width float array, without the model's size-1 axes."""
    squeezed = np.squeeze(values)
    if squeezed.ndim != 2:
        raise ValueError(f"expected a 2-D map, got shape {list(values.shape)}")
    return squeezed.astype(np.float32)


def scaled_to_8bit(values: np.ndarray) -> np.ndarray:
    """The map scaled from its own minimum and maximum to 0-255; a flat map is all 0."""
    low, high = float(values.min()), float(values.max())
    if not high > low:
        return np.zeros(values.shape, dtype=np.uint8)
    return np.rint((values - low) * (255.0 / (high - low))).astype(np.uint8)


def depth_panel(depth: np.ndarray) -> np.ndarray:
    """Depth in the Inferno colormap, nearer brighter."""
    return cv2.applyColorMap(255 - scaled_to_8bit(depth), cv2.COLORMAP_INFERNO)


def confidence_panel(confidence: np.ndarray) -> np.ndarray:
    """Confidence in gray, higher brighter."""
    return cv2.cvtColor(scaled_to_8bit(confidence), cv2.COLOR_GRAY2BGR)


def input_panel(bgr: np.ndarray, width: int, height: int) -> np.ndarray:
    """The part of the image the model sees: scaled to cover width x height, center cut out."""
    scale = max(width / bgr.shape[1], height / bgr.shape[0])
    size = (max(width, int(bgr.shape[1] * scale + 0.5)), max(height, int(bgr.shape[0] * scale + 0.5)))
    resized = cv2.resize(bgr, size, interpolation=cv2.INTER_AREA)
    x, y = (size[0] - width) // 2, (size[1] - height) // 2
    return resized[y : y + height, x : x + width]


def depth_view(bgr: np.ndarray, depth: np.ndarray, confidence: np.ndarray) -> np.ndarray:
    """The image, depth, and confidence panels side by side, each the size of the depth map."""
    if confidence.shape != depth.shape:
        raise ValueError(
            f"depth is {depth.shape[1]} x {depth.shape[0]}, "
            f"but confidence is {confidence.shape[1]} x {confidence.shape[0]}"
        )
    height, width = depth.shape
    return np.hstack(
        [input_panel(bgr, width, height), depth_panel(depth), confidence_panel(confidence)]
    )
