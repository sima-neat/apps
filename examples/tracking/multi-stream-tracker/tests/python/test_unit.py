"""Unit tests for the multi-stream tracker configuration."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.utils.config_cases import load_example_main, shipped_config

EXAMPLE_DIR = Path(__file__).resolve().parents[2]
APPS_ROOT = EXAMPLE_DIR.parents[2]
COMMON_DIR = EXAMPLE_DIR / "src" / "common"

main_module = load_example_main(EXAMPLE_DIR, "multi_stream_tracker_main")

pytestmark = pytest.mark.unit


def test_tracker_uses_realtime_queue_depth():
    options = main_module.run_options()
    assert options.preset == main_module.pyneat.RunPreset.Realtime
    assert options.queue_depth == main_module.pyneat.RunOptions().queue_depth


def test_shipped_config_is_usable():
    """The checks the application leaves to its config: the values it reads are usable."""
    config = shipped_config(COMMON_DIR / "config.yaml")
    # One to four streams, each on its own Insight channel.
    assert 1 <= len(config.string_list("input.source")) <= 4
    assert config.string("input.codec") in main_module.RTSP_CODECS
    assert config.string("input.codec") in main_module.DECODE_TYPES
    model_path = COMMON_DIR / config.string("model.path")
    assert model_path.name == "yolo26m_w8a8_mpk.tar.gz"
    # The packaged path reaches prebuilt-apps/models from the config file.
    assert model_path.resolve().is_relative_to(APPS_ROOT / "models")
    for key in ("input.width", "input.height", "input.fps", "input.rtsp.latency_ms",
                "inference.frames"):
        assert config.integer(key) >= 0, key
    assert config.integer("inference.max_detections") > 0
    assert 0 <= config.number("inference.nms_iou") <= 1
    for key in ("inference.max_inflight_per_stream", "inference.max_inflight_total"):
        assert config.integer(key) > 0, key
    for key in ("output.insight.video_port_base", "output.insight.metadata_port_base"):
        assert 1 <= config.integer(key) <= 65535, key
    # Core sends to 127.0.0.1 when the host is empty.
    assert config.string("output.insight.host")
    # Read for their type only: true and false are both valid.
    config.boolean("input.rtsp.tcp")
    config.boolean("output.video_enabled")

    labels = main_module.load_labels(APPS_ROOT / config.string("model.labels"))
    assert len(labels) == 80
    classes = main_module.class_settings(config, labels)
    # One to five classes, each tracked once.
    assert 1 <= len(classes) <= 5
    assert len({entry.class_id for entry in classes}) == len(classes)
    for entry in classes:
        # Detections below inference.min_score never reach the tracker, so a class's
        # low-score stage needs the detector to keep them.
        assert (
            0
            <= config.number("inference.min_score")
            <= entry.low_score_threshold
            <= entry.high_score_threshold
            <= entry.new_track_threshold
            <= 1
        ), labels[entry.class_id]
        assert 0 < entry.match_iou_threshold <= 1
        assert 0 < entry.low_match_iou_threshold <= 1
        assert entry.max_missing_frames >= 0
        assert entry.min_confirmed_hits >= 1
        assert entry.position_noise > 0 and entry.velocity_noise > 0
