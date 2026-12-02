"""Unit tests for the multi-stream pose estimator: the checks the application leaves to its
config. tests/cpp/test_unit.cpp runs the same tests in C++."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tests.utils.config_cases import load_example_main

EXAMPLE_DIR = Path(__file__).resolve().parents[2]
APPS_ROOT = EXAMPLE_DIR.parents[2]
COMMON_DIR = EXAMPLE_DIR / "src" / "common"

main_module = load_example_main(EXAMPLE_DIR, "multi_stream_pose_estimator_main")
pose_egress = main_module.pose_egress

pytestmark = pytest.mark.unit

# MetadataSender rejects a message above 65507 bytes, and Core's envelope around `data` takes
# the rest.
DATA_BYTE_LIMIT = 65507 - 1024


def test_shipped_config_is_usable():
    """The checks the application leaves to its config: the values it reads are usable."""
    config = main_module.Config.load(COMMON_DIR / "config.yaml")
    # One to four streams, each on its own Insight channel.
    assert 1 <= len(config.string_list("input.source")) <= 4
    assert config.string("input.codec") in main_module.RTSP_CODECS
    assert config.string("input.codec") in main_module.DECODE_TYPES
    model_path = COMMON_DIR / config.string("model.path")
    assert model_path.name == "yolo26m_pose_w8a8_mpk.tar.gz"
    # The packaged path reaches prebuilt-apps/models from the config file.
    assert model_path.resolve().is_relative_to(APPS_ROOT / "models")
    for key in ("input.width", "input.height", "input.fps", "input.rtsp.latency_ms",
                "inference.frames"):
        assert config.integer(key) >= 0, key
    assert 0 < config.integer("inference.max_detections") <= 50
    for key in ("inference.min_score", "inference.nms_iou"):
        assert 0 <= config.number(key) <= 1, key
    for key in ("inference.max_inflight_per_stream", "inference.max_inflight_total"):
        assert config.integer(key) > 0, key
    for key in ("output.insight.video_port_base", "output.insight.metadata_port_base"):
        assert 1 <= config.integer(key) <= 65535, key
    # Core sends to 127.0.0.1 when the host is empty.
    assert config.string("output.insight.host")
    # Read for their type only: true and false are both valid.
    config.boolean("input.rtsp.tcp")
    config.boolean("output.video_enabled")


def test_the_most_poses_a_frame_keeps_fit_one_metadata_message():
    """inference.max_detections poses with four-digit coordinates fit one message."""
    config = main_module.Config.load(COMMON_DIR / "config.yaml")
    rows = config.integer("inference.max_detections")
    boxes = np.tile(np.array([-1000.5, -1000.5, 3839.5, 2159.5, 0.123, 0.0], np.float32), (rows, 1))
    keypoints = np.full((rows, 17, 3), -1000.5, np.float32)
    keypoints[:, :, 2] = 0.123
    data = json.dumps({"poses": pose_egress.poses(boxes, keypoints)}, separators=(",", ":"))
    assert len(data) <= DATA_BYTE_LIMIT, len(data)
