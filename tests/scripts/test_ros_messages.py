"""Contract tests for support/python/sima_examples/ros_messages.py, the images and JSON results of
the ROS 2 examples.

Stand-in messages carry the fields of `sensor_msgs/Image` and `std_msgs/Header`, so the cases need
no ROS. They need numpy and skip where it is missing, as in the contract job. The rgb8 case also
needs OpenCV.
"""

from __future__ import annotations

import array
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")

APPS_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(APPS_ROOT / "support" / "python"))

from sima_examples.ros_messages import bgr_pixels, stamped_json, write_image  # noqa: E402

HEADER = SimpleNamespace(stamp=SimpleNamespace(sec=12, nanosec=34), frame_id='cam "a"')


def image_message(pixels, encoding: str, padding: int = 0):
    """An 8-bit 3-channel image whose rows end in `padding` bytes of 0xEE."""
    height, width = pixels.shape[:2]
    rows = np.full((height, width * 3 + padding), 0xEE, dtype=np.uint8)
    rows[:, : width * 3] = pixels.reshape(height, width * 3)
    return SimpleNamespace(
        height=height, width=width, encoding=encoding, step=width * 3 + padding,
        data=array.array("B", rows.tobytes()),
    )


def numbered_pixels(height: int = 4, width: int = 6):
    return np.arange(height * width * 3, dtype=np.uint8).reshape(height, width, 3)


def test_write_image_fills_a_color_image_and_leaves_the_header():
    # A crop is a view with gaps between its rows, which the message must not hold.
    pixels = numbered_pixels()[1:3, 2:5]
    message = SimpleNamespace(header=HEADER)
    write_image(message, pixels, "bgr8")
    assert (message.height, message.width, message.step) == (2, 3, 9)
    assert (message.encoding, message.is_bigendian) == ("bgr8", 0)
    assert isinstance(message.data, array.array) and message.data.typecode == "B"
    assert message.data.tobytes() == pixels.tobytes()
    assert message.header is HEADER


def test_write_image_fills_a_float_depth_image():
    depth = np.array([[0.5, 1.5, 2.5], [3.5, 4.5, 5.5]], dtype=np.float32)
    message = SimpleNamespace()
    write_image(message, depth, "32FC1")
    assert (message.height, message.width, message.step) == (2, 3, 12)
    assert np.array_equal(np.frombuffer(message.data, np.float32).reshape(2, 3), depth)


def test_bgr_pixels_views_a_bgr_image_without_a_copy():
    message = image_message(numbered_pixels(), "bgr8")
    pixels = bgr_pixels(message)
    assert np.array_equal(pixels, numbered_pixels())
    assert np.shares_memory(pixels, np.frombuffer(message.data, np.uint8))


def test_bgr_pixels_leaves_out_the_row_padding():
    pixels = bgr_pixels(image_message(numbered_pixels(), "bgr8", padding=5))
    assert np.array_equal(pixels, numbered_pixels())


@pytest.mark.parametrize("padding", [0, 5])
def test_bgr_pixels_swaps_the_channels_of_an_rgb_image(padding):
    pytest.importorskip("cv2")
    pixels = bgr_pixels(image_message(numbered_pixels(), "rgb8", padding))
    assert np.array_equal(pixels, numbered_pixels()[:, :, ::-1])


def test_bgr_pixels_names_an_encoding_it_does_not_read():
    with pytest.raises(ValueError, match="'mono8'"):
        bgr_pixels(image_message(numbered_pixels(), "mono8"))


def test_stamped_json_puts_the_header_before_the_messages_own_keys():
    body = {"type": "object-detection", "data": {"objects": []}}
    stamped = json.loads(stamped_json(HEADER, json.dumps(body, separators=(",", ":"))))
    assert list(stamped) == ["header", *body]
    assert stamped.pop("header") == {"stamp": {"sec": 12, "nanosec": 34}, "frame_id": 'cam "a"'}
    assert stamped == body
