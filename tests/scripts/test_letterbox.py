"""Contract tests for support/python/sima_examples/letterbox.py, where Neat's centered letterbox
places a frame in a model input.

The C++ letterbox.h is checked by the face recognizer's tests/cpp/test_unit.cpp, the first
converted example that uses it. The cases need numpy and skip where it is missing, as in the
contract job.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

pytest.importorskip("numpy")

APPS_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(APPS_ROOT / "support" / "python"))

from sima_examples.letterbox import letterbox  # noqa: E402


def placement(frame_width, frame_height, input_width=640, input_height=640):
    fit = letterbox(frame_width, frame_height, input_width, input_height)
    return fit.width, fit.height, fit.pad_left, fit.pad_top


@pytest.mark.parametrize(
    ("frame", "expected"),
    [
        ((1920, 1080), (640, 360, 0, 140)),
        ((1280, 720), (640, 360, 0, 140)),
        ((640, 640), (640, 640, 0, 0)),
    ],
)
def test_the_long_side_fills_a_square_input_and_the_bars_split_evenly(frame, expected):
    assert placement(*frame) == expected


def test_the_other_axis_rounds_up_and_the_top_or_left_bar_rounds_down():
    """563 * 640 / 1000 is 360.32, so the frame fills 361 rows, with 139 above and 140 below."""
    assert placement(1000, 563) == (640, 361, 0, 139)
    assert placement(563, 1000) == (361, 640, 139, 0)


def test_the_axis_with_the_smaller_scale_fills_a_non_square_input():
    """These follow the rule only: a non-square input has not been measured on a DevKit."""
    assert placement(1000, 1000, 800, 600) == (600, 600, 100, 0)
    assert placement(1920, 1080, 800, 600) == (800, 450, 0, 75)


def test_the_scales_map_frame_pixels_to_input_pixels():
    fit = letterbox(1920, 1080, 640, 640)
    assert fit.scale_x == pytest.approx(1 / 3)
    assert fit.scale_y == pytest.approx(1 / 3)
    fit = letterbox(1000, 563, 640, 640)
    assert fit.scale_x == pytest.approx(0.64)
    assert fit.scale_y == pytest.approx(361 / 563)


@pytest.mark.parametrize(
    "sizes", [(0, 1080, 640, 640), (1920, 0, 640, 640), (1920, 1080, 0, 640), (1920, 1080, 640, -1)]
)
def test_a_size_of_0_or_less_raises_with_the_sizes(sizes):
    with pytest.raises(ValueError, match="letterbox needs positive sizes"):
        letterbox(*sizes)
