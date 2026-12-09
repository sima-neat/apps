"""Where Neat's centered letterbox places a frame in a model input, for the examples that map
boxes back to the frame or letterbox images on the host.

Mirrors support/cpp/sima_examples/letterbox.h.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Letterbox:
    """Where a frame lands in the model input: scaled to `width` x `height` pixels at
    `pad_left`, `pad_top`. Frame pixels times `scale_x` and `scale_y` are model-input pixels."""

    width: int
    height: int
    pad_left: int
    pad_top: int
    scale_x: float
    scale_y: float


def letterbox(frame_width: int, frame_height: int, input_width: int, input_height: int) -> Letterbox:
    """The centered letterbox of a `frame_width` x `frame_height` frame in an `input_width` x
    `input_height` model input, as Neat Core 0.6.2 places a centered letterbox: the axis with the
    smaller scale fills the input, and the other axis rounds up, computed in float32. The left or top padding is half the free space, rounded down, and the
    right or bottom padding takes the rest. A size of 0 or less raises."""
    if min(frame_width, frame_height, input_width, input_height) <= 0:
        raise ValueError(
            f"letterbox needs positive sizes, got a {frame_width}x{frame_height} frame "
            f"in a {input_width}x{input_height} input"
        )
    if frame_height * input_width < frame_width * input_height:
        width = input_width
        height = math.ceil(np.float32(frame_height * input_width) / np.float32(frame_width))
    else:
        width = math.ceil(np.float32(frame_width * input_height) / np.float32(frame_height))
        height = input_height
    return Letterbox(
        width,
        height,
        (input_width - width) // 2,
        (input_height - height) // 2,
        width / frame_width,
        height / frame_height,
    )
