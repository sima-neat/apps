"""Contract tests for support/python/sima_examples/crop.py, the crop of one detected object.

The cases need numpy and skip where it is missing, as in the contract job.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")

APPS_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(APPS_ROOT / "support" / "python"))

from sima_examples.crop import crop_box  # noqa: E402


def test_a_box_with_too_little_in_the_frame_is_not_cropped():
    """A crop of a few pixels tells the model nothing."""
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    assert crop_box(frame, SimpleNamespace(x1=0, y1=0, x2=2, y2=2)) is None


def test_a_crop_keeps_a_margin_around_the_box_and_stops_at_the_frame():
    """The margin shows the object's edges, and a box at the frame's edge loses only what
    lies outside the frame."""
    frame = np.arange(480 * 640 * 3, dtype=np.uint32).reshape(480, 640, 3).astype(np.uint8)
    inside = crop_box(frame, SimpleNamespace(x1=100, y1=100, x2=200, y2=300))
    # 8% of 100 wide and of 200 tall: 8 and 16 pixels on each side.
    assert np.array_equal(inside, frame[84:316, 92:208])
    at_the_edge = crop_box(frame, SimpleNamespace(x1=0, y1=400, x2=100, y2=480))
    assert np.array_equal(at_the_edge, frame[393:480, 0:108])
