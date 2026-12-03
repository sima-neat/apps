"""The Python poses match the C++ ones in support/cpp/sima_examples/pose_egress.h.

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


def test_poses_round_to_whole_pixels_and_name_the_keypoints():
    boxes = np.array([[10.5, 20.4, 110.5, 220.6, 0.87654, 0.0]], dtype=np.float32)
    keypoints = np.array(
        [[[k * 10 + 0.5, k * 5 + 0.4, 0.5] for k in range(17)]], dtype=np.float32
    )
    [pose] = pose_egress.poses(boxes, keypoints)
    assert pose["id"] == "pose_1"
    assert pose["label"] == "person"
    assert pose["confidence"] == 0.877
    assert pose["bbox"] == [11, 20, 100, 200]
    assert pose["keypoints"][0] == {"name": "nose", "x": 1, "y": 0, "confidence": 0.5}
    assert pose["keypoints"][16] == {"name": "right_ankle", "x": 161, "y": 80, "confidence": 0.5}
    assert [point["name"] for point in pose["keypoints"]] == list(pose_egress.COCO_KEYPOINT_NAMES)


def test_a_pose_decode_with_fewer_rows_than_boxes_fails():
    boxes = np.zeros((2, 6), dtype=np.float32)
    with pytest.raises(RuntimeError) as error:
        pose_egress.poses(boxes, np.zeros((1, 17, 3), np.float32))
    assert str(error.value) == "pose decode returned 2 boxes but 1 keypoint sets"


def test_decoded_poses_read_the_decode_result():
    keypoints = np.zeros((1, 17, 3), dtype=np.float32)
    keypoints[0, 0] = (200.0, 80.0, 0.75)
    boxes = np.array([[100.4, 50.6, 300.4, 450.6, 0.9, 0.0]], dtype=np.float32)

    def tensor(values):
        return SimpleNamespace(to_numpy=lambda: values)

    decoded = SimpleNamespace(boxes=tensor(boxes), keypoints=tensor(keypoints))
    [pose] = pose_egress.decoded_poses(decoded)
    assert pose["bbox"] == [100, 51, 200, 400]
    assert pose["keypoints"][0] == {"name": "nose", "x": 200, "y": 80, "confidence": 0.75}
