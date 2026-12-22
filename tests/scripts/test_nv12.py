"""Contract tests for support/python/sima_examples/nv12.py, the NV12 plane reader and RGB and
BGR conversions of the examples that crop decoded frames on the host.

The cases need numpy and skip where it is missing, as in the contract job. The conversion
cases also need OpenCV.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")

APPS_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(APPS_ROOT / "support" / "python"))

from sima_examples.nv12 import nv12_planes, nv12_to_bgr, nv12_to_rgb  # noqa: E402


def padded_frame(width: int, height: int, stride: int, uv_offset: int, nv12: bool = True):
    """A stand-in NV12 tensor whose rows and UV plane start are padded, as a decoder pads them at
    1080p: Y bytes count up, UV bytes count down, and padding bytes are 0xEE."""
    data = np.full(uv_offset + stride * (height // 2), 0xEE, dtype=np.uint8)
    y = (np.arange(height * width) % 200).astype(np.uint8).reshape(height, width)
    uv = (255 - np.arange(height // 2 * width) % 200).astype(np.uint8).reshape(height // 2, width)
    data[: stride * height].reshape(height, stride)[:, :width] = y
    data[uv_offset:].reshape(height // 2, stride)[:, :width] = uv
    plane = lambda name, offset: SimpleNamespace(  # noqa: E731
        role=SimpleNamespace(name=name), byte_offset=offset, strides_bytes=[stride]
    )
    frame = SimpleNamespace(
        is_nv12=lambda: nv12,
        copy_payload_bytes=lambda: data.tobytes(),
        width=lambda: width,
        height=lambda: height,
        planes=[plane("Y", 0), plane("UV", uv_offset)],
    )
    return frame, y, uv.reshape(height // 2, width // 2, 2)


def test_planes_skip_the_row_padding_and_start_at_their_offsets():
    # 1080p decodes to 2048-byte rows, and the UV plane starts after 1088 rows.
    frame, y, uv = padded_frame(1920, 1080, 2048, 2048 * 1088)
    y_plane, uv_plane = nv12_planes(frame)
    assert y_plane.shape == (1080, 1920) and uv_plane.shape == (540, 960, 2)
    assert np.array_equal(y_plane, y)
    assert np.array_equal(uv_plane, uv)


def test_a_frame_that_is_not_nv12_is_refused():
    frame, _, _ = padded_frame(64, 32, 64, 64 * 32, nv12=False)
    with pytest.raises(RuntimeError):
        nv12_planes(frame)


@pytest.mark.parametrize(("convert", "red_channel"), [(nv12_to_rgb, 0), (nv12_to_bgr, 2)])
def test_a_padded_frame_converts_without_its_padding(convert, red_channel):
    """A red NV12 frame is one flat color, so any padding byte read as a pixel shows as a
    different value, and a swapped channel order puts the red in another channel."""
    pytest.importorskip("cv2")
    width, height, stride = 64, 32, 96
    data = np.full(stride * height + stride * (height // 2), 0xEE, dtype=np.uint8)
    data[: stride * height].reshape(height, stride)[:, :width] = 81
    uv = data[stride * height :].reshape(height // 2, stride)[:, :width]
    uv[:, 0::2], uv[:, 1::2] = 90, 240
    plane = lambda name, offset: SimpleNamespace(  # noqa: E731
        role=SimpleNamespace(name=name), byte_offset=offset, strides_bytes=[stride]
    )
    frame = SimpleNamespace(
        is_nv12=lambda: True,
        copy_payload_bytes=lambda: data.tobytes(),
        width=lambda: width,
        height=lambda: height,
        planes=[plane("Y", 0), plane("UV", stride * height)],
    )
    image = convert(frame)
    assert image.shape == (height, width, 3) and image.dtype == np.uint8
    assert np.all(image == image[0, 0]), "padding bytes reached the image"
    others = [channel for channel in range(3) if channel != red_channel]
    assert image[0, 0, red_channel] > 250 and np.all(image[0, 0, others] < 5)
