"""Read the planes of a decoded NV12 frame on the host, and convert the frame to RGB or BGR.

C++ reads the same planes with no copy through `Tensor::map_nv12_read()`, as
support/cpp/sima_examples/example_utils.h `nv12_to_bgr` does.
"""

from __future__ import annotations

import numpy as np


def nv12_planes(frame) -> tuple[np.ndarray, np.ndarray]:
    """The Y (H, W) and interleaved UV (H/2, W/2, 2) planes of a decoded NV12 `pyneat.Tensor`,
    read past the decoder's row padding."""
    # Core candidate: pyneat has no NV12 plane view, and copy_payload_bytes copies the frame twice.
    if not frame.is_nv12():
        raise RuntimeError("the decoded frame is not NV12")
    data = np.frombuffer(frame.copy_payload_bytes(), dtype=np.uint8)
    width, height = frame.width(), frame.height()
    planes = {plane.role.name: plane for plane in frame.planes}
    y_plane, uv_plane = planes["Y"], planes["UV"]
    y_stride = y_plane.strides_bytes[0] if y_plane.strides_bytes else width
    uv_stride = uv_plane.strides_bytes[0] if uv_plane.strides_bytes else width
    y = np.lib.stride_tricks.as_strided(
        data[y_plane.byte_offset :], (height, width), (y_stride, 1), writeable=False
    )
    uv = np.lib.stride_tricks.as_strided(
        data[uv_plane.byte_offset :],
        (height // 2, width // 2, 2),
        (uv_stride, 2, 1),
        writeable=False,
    )
    return y, uv


def nv12_to_rgb(frame) -> np.ndarray:
    """A decoded NV12 `pyneat.Tensor` as an (H, W, 3) uint8 RGB image."""
    import cv2  # Imported here so reading the planes needs no OpenCV.

    return cv2.cvtColorTwoPlane(*nv12_planes(frame), cv2.COLOR_YUV2RGB_NV12)


def nv12_to_bgr(frame) -> np.ndarray:
    """A decoded NV12 `pyneat.Tensor` as an (H, W, 3) uint8 BGR image, OpenCV's channel order."""
    import cv2

    return cv2.cvtColorTwoPlane(*nv12_planes(frame), cv2.COLOR_YUV2BGR_NV12)
