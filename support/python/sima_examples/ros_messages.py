"""Fill and read the ROS 2 messages the examples exchange: images, and results as JSON text.

The functions use only the fields of the message they are given, so this module imports no ROS
package. Python only: no C++ example is a ROS 2 node.
"""

from __future__ import annotations

import array
import json

import numpy as np


def write_image(message, pixels: np.ndarray, encoding: str) -> None:
    """Fill a `sensor_msgs/Image` from an HxW or HxWxC array; the header stays the caller's."""
    pixels = np.ascontiguousarray(pixels)
    message.height, message.width = pixels.shape[:2]
    message.encoding = encoding
    message.is_bigendian = 0
    message.step = pixels.nbytes // message.height
    # Assigning filled data makes rclpy copy or check it, so the bytes go into the message's array.
    message.data = array.array("B")
    message.data.frombytes(memoryview(pixels).cast("B"))


def bgr_pixels(message) -> np.ndarray:
    """The pixels of a `sensor_msgs/Image` as HxWx3 BGR: a view for bgr8 without row padding,
    and a copy otherwise."""
    if message.encoding not in ("bgr8", "rgb8"):
        raise ValueError(f"unknown image encoding {message.encoding!r} (expected bgr8 or rgb8)")
    rows = np.frombuffer(message.data, dtype=np.uint8).reshape(message.height, message.step)
    pixels = np.ascontiguousarray(rows[:, : message.width * 3])
    pixels = pixels.reshape(message.height, message.width, 3)
    if message.encoding == "bgr8":
        return pixels
    import cv2  # Imported here so the other helpers need no OpenCV.

    return cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR)


def stamped_json(header, text: str) -> str:
    """The JSON object `text`, which has at least one key, with a `std_msgs/Header` as its first key, `header`.

    `text` is spliced in, not parsed, so a message serialized for Insight is serialized once."""
    stamp = {"sec": header.stamp.sec, "nanosec": header.stamp.nanosec}
    head = json.dumps(
        {"header": {"stamp": stamp, "frame_id": header.frame_id}}, separators=(",", ":")
    )
    return f"{head[:-1]},{text[1:]}"
