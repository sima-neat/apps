"""Contract tests for support/python/sima_examples/nms.py, the greedy non-maximum suppression of
the examples that decode boxes on the host.

The C++ nms.h is checked by the first converted example that uses it. The cases need numpy and
skip where it is missing, as in the contract job.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

APPS_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(APPS_ROOT / "support" / "python"))

from sima_examples.nms import box_iou, keep_after_nms  # noqa: E402

# A 10x10 box and boxes that overlap it by 2/3, 1/3, and nothing of their union.
BOX = [0, 0, 10, 10]
TWO_THIRDS = [2, 0, 12, 10]
ONE_THIRD = [5, 0, 15, 10]
APART = [20, 20, 30, 30]


def kept(boxes, scores, nms_iou=0.4, max_detections=100) -> list[int]:
    return keep_after_nms(boxes, scores, nms_iou, max_detections).tolist()


def test_box_iou_is_the_overlap_over_the_union():
    np.testing.assert_allclose(
        box_iou(BOX, [TWO_THIRDS, ONE_THIRD, APART]), [2 / 3, 1 / 3, 0.0], rtol=1e-6
    )


def test_box_iou_of_boxes_without_area_is_0():
    assert box_iou([5, 5, 5, 5], [[5, 5, 5, 5]]).tolist() == [0.0]
    assert box_iou([10, 10, 0, 0], [BOX]).tolist() == [0.0]


def test_a_box_above_nms_iou_is_dropped():
    assert kept([BOX, TWO_THIRDS], [0.9, 0.8]) == [0]


def test_a_box_below_nms_iou_is_kept():
    assert kept([BOX, ONE_THIRD], [0.9, 0.8]) == [0, 1]
    assert kept([BOX, TWO_THIRDS], [0.9, 0.8], nms_iou=0.7) == [0, 1]


def test_a_box_at_exactly_nms_iou_is_kept():
    assert kept([BOX, [0, 0, 10, 5]], [0.9, 0.8], nms_iou=0.5) == [0, 1]


def test_touching_boxes_are_kept_even_at_nms_iou_0():
    assert kept([BOX, [10, 0, 20, 10]], [0.9, 0.8], nms_iou=0.0) == [0, 1]


def test_two_touching_faces_in_normalized_coordinates_are_kept():
    """Two 32-pixel faces side by side on a 640 input, as RetinaFace boxes are normalized."""
    assert kept([[0.30, 0.30, 0.35, 0.35], [0.35, 0.30, 0.40, 0.35]], [0.9, 0.8]) == [0, 1]


def test_normalized_boxes_keep_what_pixel_boxes_keep():
    pixels = np.array([BOX, TWO_THIRDS, ONE_THIRD, APART], dtype=np.float32) + 100
    scores = [0.9, 0.8, 0.7, 0.6]
    assert kept(pixels / 640, scores) == kept(pixels, scores) == [0, 2, 3]


def test_kept_boxes_come_highest_score_first():
    assert kept([BOX, APART, [40, 40, 50, 50]], [0.2, 0.9, 0.5]) == [1, 2, 0]


def test_equal_scores_keep_their_input_order():
    assert kept([BOX, APART, [40, 40, 50, 50]], [0.5, 0.5, 0.5]) == [0, 1, 2]
    assert kept([BOX, BOX], [0.5, 0.5]) == [0]


def test_a_dropped_box_drops_nothing():
    """ONE_THIRD overlaps the dropped TWO_THIRDS by 7/13 of their union, but BOX by only 1/3."""
    assert kept([BOX, TWO_THIRDS, ONE_THIRD], [0.9, 0.8, 0.7]) == [0, 2]


def test_the_search_stops_at_max_detections():
    assert kept([BOX, APART, [40, 40, 50, 50]], [0.2, 0.9, 0.5], max_detections=2) == [1, 2]


def test_no_boxes_keep_nothing():
    result = keep_after_nms(np.empty((0, 4), dtype=np.float32), [], 0.4, 10)
    assert result.tolist() == []
    assert result.dtype == np.intp


@pytest.mark.parametrize(
    ("boxes", "scores", "max_detections", "message"),
    [
        ([0, 0, 10, 10], [0.9], 10, "N x 4 boxes"),
        ([BOX, APART], [0.9], 10, "2 scores"),
        ([BOX], [0.9], 0, "max_detections of 1 or more"),
    ],
)
def test_wrong_input_raises_with_what_it_needs(boxes, scores, max_detections, message):
    with pytest.raises(ValueError, match=message):
        keep_after_nms(boxes, scores, 0.4, max_detections)
