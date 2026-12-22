"""Unit tests for the ROS 2 high-density detector: the checks the application leaves to its config.

They read only the shipped configs, because main.py needs ROS 2, which the CI DevKits lack.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.utils.config_cases import shipped_config

EXAMPLE_DIR = Path(__file__).resolve().parents[2]
COMMON_DIR = EXAMPLE_DIR / "src" / "common"

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("filename", "streams", "fps", "queue_depth"),
    [
        ("config.yaml", 20, 0, 16),
        ("config-30x720p20fps.yaml", 30, 20, -1),
        ("config-60x720p10fps.yaml", 60, 10, 1),
    ],
)
def test_shipped_profiles_load(filename, streams, fps, queue_depth):
    config = shipped_config(COMMON_DIR / filename)
    assert len(config.string_list("input.source")) == streams
    assert config.integer("input.fps") == fps
    assert config.integer("inference.queue_depth") == queue_depth
    assert (config.integer("input.width"), config.integer("input.height")) == (0, 0), (
        "RTSP streams report their own frame size"
    )
    assert config.string("input.codec") in ("h264", "h265")
    config.boolean("input.rtsp.tcp")
    config.boolean("output.video_enabled")
    labels = (EXAMPLE_DIR.parents[2] / config.string("model.labels")).read_text().splitlines()
    assert len(labels) == 80
    for key in ("input.rtsp.latency_ms", "inference.max_detections",
                "inference.max_inflight_per_stream", "inference.max_inflight_total",
                "input.decoder_buffers", "inference.internal_queue_depth"):
        assert config.integer(key) > 0, key
    assert 0 <= config.number("inference.min_score") <= 1
    assert 0 <= config.number("inference.nms_iou") <= 1
    assert config.string("output.insight.host")
    for key in ("output.insight.video_port_base", "output.insight.metadata_port_base"):
        assert 1 <= config.integer(key) <= 65535 - streams, key
