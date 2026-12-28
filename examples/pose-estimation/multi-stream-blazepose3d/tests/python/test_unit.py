"""Unit tests for the multi-stream BlazePose 3D example: the shipped config, and the host work
between the models in utils/pose.py. tests/cpp/test_unit.cpp runs the same checks in C++."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tests.utils.config_cases import load_example_main, shipped_config

EXAMPLE_DIR = Path(__file__).resolve().parents[2]
COMMON_DIR = EXAMPLE_DIR / "src" / "common"

main_module = load_example_main(EXAMPLE_DIR, "multi_stream_blazepose3d_main")
pose = main_module.pose

pytestmark = pytest.mark.unit


def person(x1, y1, x2, y2, score=0.9):
    return pose.Person(x1, y1, x2, y2, score)


def raw_outputs(points):
    """BlazePose landmarks, heatmaps, and world landmarks whose first landmarks sit at `points` in
    crop pixels, all visible. The heatmaps are too weak to move a landmark. Each last axis ends in
    the MLA's padding, here NaN."""
    landmarks = np.zeros((pose.RAW_LANDMARKS, 5), dtype=np.float32)
    landmarks[:, 3:] = 10.0  # Visibility and presence logits: confidence about 1.
    world = np.zeros((pose.RAW_LANDMARKS, 3), dtype=np.float32)
    for index, (x, y) in enumerate(points):
        landmarks[index, :2] = (x, y)
        world[index] = (x / 128, y / 128, 0.5)
    heatmap = np.full((pose.HEATMAP_SIZE, pose.HEATMAP_SIZE, 40), -10.0, np.float32)
    heatmap[:, :, 39] = math.nan
    return (
        np.pad(landmarks.reshape(-1), (0, 5), constant_values=math.nan),
        heatmap,
        np.pad(world.reshape(-1), (0, 3), constant_values=math.nan),
    )


def test_shipped_config_loads():
    """The checks the application leaves to its config: the values it reads are usable."""
    config = shipped_config(COMMON_DIR / "config.yaml")
    assert 1 <= len(config.string_list("input.source")) <= 4
    assert config.string("input.codec") in main_module.RTSP_CODECS
    assert config.string("input.codec") in main_module.DECODE_TYPES
    # The packaged paths reach prebuilt-apps/models/ from the config file.
    models = EXAMPLE_DIR.parents[2] / "models"
    paths = {
        entry.string("id"): (COMMON_DIR / entry.string("path")).resolve()
        for entry in config.mapping_list("model")
    }
    assert paths == {
        "detector": (models / "yolo26m" / "w8a8" / "yolo26m_w8a8_mpk.tar.gz").resolve(),
        "pose": (
            models / "blazepose_ghum_heavy" / "w16a16" / "blazepose_ghum_heavy_w16a16_mpk.tar.gz"
        ).resolve(),
    }
    assert 1 <= config.integer("inference.max_detections") <= 10
    assert config.number("app.roi_scale") >= 1
    for key in ("inference.min_score", "inference.nms_iou", "app.presence_threshold"):
        assert 0 <= config.number(key) <= 1, key
    assert config.integer("inference.frames") >= 0
    for key in ("output.insight.video_port_base", "output.insight.metadata_port_base"):
        assert 1 <= config.integer(key) <= 65535, key


def test_people_keeps_the_highest_scoring_persons():
    box = lambda score, class_id=0: SimpleNamespace(  # noqa: E731 - a detector Box stand-in
        x1=0.0, y1=0.0, x2=10.0, y2=10.0, score=score, class_id=class_id
    )
    boxes = [box(0.4), box(0.9, class_id=1), box(math.nan), box(0.8), box(0.6)]
    assert [found.score for found in pose.people(boxes, 2)] == [0.8, 0.6]


def test_square_roi_is_the_scaled_longer_side_around_the_center():
    assert pose.square_roi(person(100, 50, 140, 150), 1.5) == (45, 25, 150)


def test_crop_rgb_resizes_the_roi_and_repeats_the_frame_edge_outside():
    # A 128x128 frame: white where x < 64, black elsewhere, with neutral chroma.
    y = np.full((128, 128), 16, dtype=np.uint8)
    y[:, :64] = 235
    uv = np.full((64, 64, 2), 128, dtype=np.uint8)
    inside = pose.crop_rgb(y, uv, (16, 16, 32))
    assert inside.shape == (pose.INPUT_SIZE, pose.INPUT_SIZE, 3)
    assert inside.min() >= 250
    # The ROI ends 32 pixels right of the frame, whose right edge is black, and starts 32 pixels
    # left of it in the second crop, whose left edge is white.
    assert pose.crop_rgb(y, uv, (96, 16, 64)).max() <= 5
    assert pose.crop_rgb(y, uv, (-32, 16, 64)).min() >= 250
    # At scale 1 the crop is the frame's pixels: a line at frame column 200 is crop column 100.
    line = np.full((256, 512), 16, dtype=np.uint8)
    line[:, 200] = 235
    one_to_one = pose.crop_rgb(line, np.full((128, 256, 2), 128, dtype=np.uint8), (100, 0, 256))
    assert one_to_one[:, 100].min() >= 250
    assert one_to_one[:, 99].max() <= 5 and one_to_one[:, 101].max() <= 5


def test_decode_pose_maps_crop_landmarks_to_the_frame():
    landmarks, heatmap, world = raw_outputs([(0.0, 0.0), (128.0, 64.0), (256.0, 256.0)])
    found = pose.decode_pose(landmarks, heatmap, world, 0.95, (100, 20, 512), person(0, 0, 1, 1), 2)
    assert found.index == 2 and found.presence == 0.95
    assert found.image.shape == (33, 3) and found.world.shape == (33, 4)
    # The 256-pixel crop covers a 512-pixel ROI at (100, 20): crop pixels double.
    assert found.image[:3, :2].tolist() == [[100.0, 20.0], [356.0, 148.0], [612.0, 532.0]]
    assert found.image[0, 2] == pytest.approx(1.0, abs=1e-4)
    assert found.world[1].tolist() == [1.0, 0.5, 0.5, found.image[1, 2]]
    landmarks[7] = math.nan
    assert pose.decode_pose(landmarks, heatmap, world, 0.95, (0, 0, 256), person(0, 0, 1, 1), 0) is None


@pytest.mark.parametrize(("output", "size"), [(0, 39 * 5), (1, 64 * 64 * 39), (2, 39 * 3)])
def test_decode_pose_rejects_an_output_without_the_padding(output, size):
    outputs = [values.reshape(-1) for values in raw_outputs([])]
    outputs[output] = outputs[output][:size]
    with pytest.raises(RuntimeError, match="unexpected size"):
        pose.decode_pose(*outputs, 0.95, (0, 0, 256), person(0, 0, 1, 1), 0)


def test_decode_pose_moves_a_landmark_to_the_center_of_its_heatmap():
    # 131 / 4 and 91 / 4 put a landmark in heatmap column 32, row 22, and the window reaches 3
    # cells. Landmarks 2 and 6 are off the heatmap, and 3 and 5 in its first and last cell.
    landmarks, heatmap, world = raw_outputs(
        [(131, 91), (131, 91), (-4, 91), (0, 0), (131, 91), (255, 255), (256, 91)]
    )
    # Probabilities `likely` and 1 - `likely` at columns 33 and 35; the cell past the window is
    # ignored.
    likely = 0.7310585786300049  # The sigmoid of 1.
    heatmap[:, :, 0] = -80
    heatmap[22, 33, 0], heatmap[22, 35, 0], heatmap[22, 36, 0] = 1, -1, 80
    heatmap[20, 30, 1] = -0.1  # Its best probability is below 0.5.
    heatmap[:, :, 2:7] = 80
    heatmap[20, 30, 4] = math.nan  # One NaN keeps the landmark.
    # At this ROI, frame pixels are crop pixels.
    found = pose.decode_pose(
        landmarks, heatmap.reshape(-1), world, 0.9, (0, 0, 256), person(0, 0, 1, 1), 0
    )
    assert found.image[:7, :2].ravel().tolist() == pytest.approx(
        [(35 - 2 * likely) * 4, 22 * 4, 131, 91, -4, 91, 1.5 * 4, 1.5 * 4, 131, 91]
        + [61.5 * 4, 61.5 * 4, 256, 91]
    )
    assert found.world[0, :3].tolist() == [131 / 128, 91 / 128, 0.5], "the heatmap is 2D only"


def test_smoother_moves_a_continued_pose_halfway_and_keeps_a_new_one():
    def pose_at(x, box):
        image = np.zeros((33, 3))
        image[:, 0] = x
        world = np.zeros((33, 4))
        world[:, 0] = x
        return pose.Pose(0, box, 0.9, image, world)

    smoother = pose.PoseSmoother()
    smoother.smooth([pose_at(10.0, person(0, 0, 100, 100))])
    continued, new = smoother.smooth(
        [pose_at(20.0, person(5, 0, 105, 100)), pose_at(40.0, person(500, 0, 600, 100))]
    )
    assert continued.image[0, 0] == 15.0 and continued.world[0, 0] == 15.0
    assert new.image[0, 0] == 40.0


def test_tracker_detects_when_nobody_is_tracked_and_every_period():
    tracker = pose.RoiTracker()
    assert tracker.needs_detection(0.0)
    tracker.detected([], 0.0)
    assert tracker.needs_detection(0.01), "nobody tracked: detect every frame"
    tracker.detected([person(0, 0, 10, 10)], 10.0)
    assert not tracker.needs_detection(10.0 + pose.REDETECT_PERIOD_S * 0.9)
    assert tracker.needs_detection(10.0 + pose.REDETECT_PERIOD_S * 1.1)
    tracker.detected([], 11.0)
    assert tracker.people == [person(0, 0, 10, 10)], "a refresh that finds nobody keeps tracking"


def test_tracker_follows_the_landmarks_and_stops_without_a_pose():
    tracker = pose.RoiTracker()
    landmarks, heatmap, world = raw_outputs([(10.0, 20.0), (50.0, 90.0)] * 16 + [(30.0, 40.0)])
    low = pose.decode_pose(landmarks, heatmap, world, 0.6, (0, 0, 256), person(0, 0, 1, 1), 0)
    high = pose.decode_pose(
        landmarks + 1, heatmap, world, 0.9, (0, 0, 256), person(0, 0, 1, 1), 1
    )
    tracker.observe([low, high], 1)
    assert tracker.people == [pose.Person(11.0, 21.0, 51.0, 91.0, 0.9)]
    tracker.observe([], 1)
    assert tracker.people == [] and tracker.needs_detection(0.0)


def test_pose_message_rounds_and_the_world_view_repeats_the_world_landmarks():
    landmarks, heatmap, world = raw_outputs([(10.25, 20.5), (-0.5, 1.375)])
    found = pose.decode_pose(
        landmarks, heatmap, world, 0.98765, (0, 0, 256), person(1.5, 2.4, 12.2, 22.6, 0.91234), 0
    )
    data = pose.pose_message([found], "stream1")
    assert data["stream_id"] == "stream1"
    (published,) = data["poses"]
    assert published["id"] == "pose_1" and published["label"] == "person"
    assert published["presence"] == 0.988 and published["confidence"] == 0.912
    assert published["bbox"] == [2, 2, 11, 20]
    assert published["keypoints"][0] == {"name": "nose", "x": 10, "y": 21, "confidence": 1.0}
    assert published["keypoints"][1]["x"] == -1 and published["keypoints"][1]["y"] == 1
    assert published["world_keypoints"][0]["x"] == 0.080078
    view = pose.world_view_message(data)
    assert view["renderer"] == "blazepose-3d" and view["stream_id"] == "stream1"
    assert view["payload"]["poses"] == [
        {"id": "pose_1", "presence": 0.988, "keypoints": published["world_keypoints"]}
    ]


class FakeFramesRun:
    """A run whose frames output gives no sample, with the given state."""

    def __init__(self, running=True, can_pull=True, error=""):
        self._running, self._can_pull, self._error = running, can_pull, error

    def pull(self, name, timeout_ms):
        """No sample: a timeout or a closed output."""
        assert name == "frames"

    def running(self):
        return self._running

    def can_pull(self):
        return self._can_pull

    def last_error(self):
        return self._error


def test_pull_frame_waits_on_a_timeout_and_raises_when_the_output_closed():
    """Python only: C++ tells a timeout from a closed output by its PullStatus."""
    assert main_module.pull_frame(FakeFramesRun(), 0) is None
    for closed in (
        FakeFramesRun(can_pull=False),
        FakeFramesRun(running=False),
        FakeFramesRun(error="decoder failed"),
    ):
        with pytest.raises(RuntimeError, match="frames output closed"):
            main_module.pull_frame(closed, 0)
