"""The Python `poses` entries match the C++ ones in support/cpp/sima_examples/pose_egress.h.

The inputs and expected values are the ones the multi-stream multi-model example's C++ unit test
uses.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

APPS_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(APPS_ROOT / "support" / "python"))

from sima_examples import pose_egress


def pose_input(rows: int = 1) -> tuple[np.ndarray, np.ndarray]:
    boxes = np.array([[10.5, 20.4, 110.5, 220.6, 0.87654, 0.0]] * rows, dtype=np.float32)
    keypoints = np.array(
        [[[k * 10 + 0.5, k * 5 + 0.4, 0.5] for k in range(17)]] * rows, dtype=np.float32
    )
    return boxes, keypoints


def test_poses_round_to_whole_pixels_and_name_the_keypoints():
    [pose] = pose_egress.poses(*pose_input())
    assert pose["id"] == "pose_1"
    assert pose["label"] == "person"
    assert pose["confidence"] == 0.877
    assert pose["bbox"] == [11, 20, 100, 200]
    assert pose["keypoints"][0] == {"name": "nose", "x": 1, "y": 0, "confidence": 0.5}
    assert pose["keypoints"][16] == {"name": "right_ankle", "x": 161, "y": 80, "confidence": 0.5}
    assert [point["name"] for point in pose["keypoints"]] == list(pose_egress.COCO_KEYPOINT_NAMES)


def test_pixels_round_half_away_from_zero_as_cpp_lround():
    assert [pose_egress.round_pixel(v) for v in (2.5, -2.5, 2.4, -2.4)] == [3, -3, 2, -2]


def test_a_box_with_negative_size_has_zero_width_and_height():
    boxes, keypoints = pose_input()
    boxes[0, 2], boxes[0, 3] = 5.0, 10.0
    [pose] = pose_egress.poses(boxes, keypoints)
    assert pose["bbox"][2:] == [0, 0]


def test_a_decode_with_fewer_keypoint_sets_than_boxes_fails():
    boxes, keypoints = pose_input(rows=2)
    with pytest.raises(RuntimeError) as error:
        pose_egress.poses(boxes, keypoints[:1])
    assert str(error.value) == "pose decode returned 2 boxes but 1 keypoint sets"


class FakeTensor:
    def __init__(self, values: np.ndarray) -> None:
        self.values = values

    def to_numpy(self) -> np.ndarray:
        return self.values


def test_decoded_poses_read_flat_tensors_and_an_empty_frame():
    boxes, keypoints = pose_input(rows=2)
    decoded = SimpleNamespace(
        boxes=FakeTensor(boxes.reshape(-1)), keypoints=FakeTensor(keypoints.reshape(-1))
    )
    decoded_poses = pose_egress.decoded_poses(decoded)
    assert decoded_poses == pose_egress.poses(boxes, keypoints)
    assert [pose["id"] for pose in decoded_poses] == ["pose_1", "pose_2"]
    empty = SimpleNamespace(
        boxes=FakeTensor(np.zeros((0, 6), np.float32)),
        keypoints=FakeTensor(np.zeros((0, 17, 3), np.float32)),
    )
    assert pose_egress.decoded_poses(empty) == []
