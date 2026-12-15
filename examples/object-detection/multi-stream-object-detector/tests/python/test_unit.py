"""Unit tests for the multi-stream object detector. tests/cpp/test_unit.cpp runs the same checks
in C++.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.utils.config_cases import load_example_main, shipped_config

EXAMPLE_DIR = Path(__file__).resolve().parents[2]
COMMON_DIR = EXAMPLE_DIR / "src" / "common"
APPS_ROOT = EXAMPLE_DIR.parents[2]

main_module = load_example_main(EXAMPLE_DIR, "multi_stream_object_detector_main")

pytestmark = pytest.mark.unit


def test_shipped_config_names_a_supported_model_input_and_labels():
    """The checks the application leaves to its config: the values it reads are usable."""
    config = shipped_config(COMMON_DIR / "config.yaml")
    # The README's download command unpacks the package here, under prebuilt-apps/models.
    model_path = (COMMON_DIR / config.string("model.path")).resolve()
    assert model_path == APPS_ROOT / "models" / "yolo26m" / "w8a8" / "yolo26m_w8a8_mpk.tar.gz"
    # YOLO26 scores the 80 COCO classes.
    labels = main_module.load_labels(APPS_ROOT / config.string("model.labels"))
    assert len(labels) == 80
    assert config.string_list("input.source")
    assert config.string("input.codec") in main_module.RTSP_CODECS
    assert config.string("input.codec") in main_module.DECODE_TYPES
    # agents/coding-style.md: an RTSP config leaves the frame size to the probe.
    assert (config.integer("input.width"), config.integer("input.height")) == (0, 0)
    for key in ("input.fps", "input.rtsp.latency_ms", "inference.frames"):
        assert config.integer(key) >= 0, key
    assert config.integer("inference.max_detections") > 0
    # Scores are at most 1, so a threshold of 1 or more keeps no box.
    assert 0 <= config.number("inference.min_score") < 1
    assert 0 <= config.number("inference.nms_iou") <= 1
    for key in ("output.insight.video_port_base", "output.insight.metadata_port_base"):
        assert 1 <= config.integer(key) <= 65535, key
    # Core sends to 127.0.0.1 when the host is empty.
    assert config.string("output.insight.host")
