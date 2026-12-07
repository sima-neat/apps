"""A decoded camera frame as RGB, and the crop of one track from it.

NV12 converts through the shared `sima_examples.nv12` helper. NV16 is here because only a 4:2:2
USB camera produces it, and no other example reads one.
"""

from __future__ import annotations

import cv2
import numpy as np
import pyneat
from sima_examples.nv12 import nv12_to_rgb

MIN_CROP_SIDE = 8
# Share of the box's size kept around it, so the crop shows the object's edges.
CROP_MARGIN = 0.08


def to_rgb(frame: pyneat.Tensor) -> np.ndarray:
    """A decoded frame as an HxWx3 uint8 RGB array: NV12 from a MIPI camera or a 4:2:0 USB
    camera, NV16 from a 4:2:2 one."""
    if frame.image_format() == pyneat.PixelFormat.NV16:
        return cv2.cvtColor(_packed_422(frame), cv2.COLOR_YUV2RGB_YUY2)
    return nv12_to_rgb(frame)


def crop(frame: np.ndarray, box) -> np.ndarray | None:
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


def _packed_422(frame: pyneat.Tensor) -> np.ndarray:
    """NV16's two planes interleaved into packed 4:2:2 (Y0 U0 Y1 V0), which OpenCV reads. Each
    plane is read at its own offset and stride, so every row keeps its own chroma."""
    # Core candidate: pyneat has no NV16 plane view.
    payload = np.frombuffer(frame.copy_payload_bytes(), dtype=np.uint8)
    planes = {plane.role: plane for plane in frame.planes}
    width, height = frame.width(), frame.height()

    def rows(role: pyneat.PlaneRole) -> np.ndarray:
        plane = planes[role]
        # A plane with no strides is compact: each row is the frame's width.
        stride = plane.strides_bytes[0] if plane.strides_bytes else width
        end = plane.byte_offset + stride * height
        return payload[plane.byte_offset : end].reshape((height, stride))[:, :width]

    return np.dstack([rows(pyneat.PlaneRole.Y), rows(pyneat.PlaneRole.UV)])
