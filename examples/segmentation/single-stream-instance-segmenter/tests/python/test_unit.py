"""Unit test: the checks the application leaves to its config. The segments it sends are
tested once, with the shared library, in tests/scripts/test_segmentation_egress.py.
tests/cpp/test_unit.cpp runs the same test in C++."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.utils.config_cases import load_example_main, shipped_config

EXAMPLE_DIR = Path(__file__).resolve().parents[2]
APPS_ROOT = EXAMPLE_DIR.parents[2]
COMMON_DIR = EXAMPLE_DIR / "src" / "common"

main_module = load_example_main(EXAMPLE_DIR, "single_stream_instance_segmenter_main")

pytestmark = pytest.mark.unit


def test_shipped_config_is_usable():
    """The values the application reads from the shipped config are usable."""
    config = shipped_config(COMMON_DIR / "config.yaml")
    model_path = COMMON_DIR / config.string("model.path")
    assert model_path.name == "yolo26m_seg_w16a16_mpk.tar.gz"
    # The packaged path reaches prebuilt-apps/models from the config file.
    assert model_path.resolve().is_relative_to(APPS_ROOT / "models")
    # The model's 80 class IDs index the labels directly.
    assert len(main_module.load_labels(APPS_ROOT / config.string("model.labels"))) == 80
    assert config.string("input.source").startswith("rtsp://")
    assert config.string("input.codec") in main_module.RTSP_CODECS
    assert config.string("input.codec") in main_module.DECODE_TYPES
    for key in ("input.width", "input.height", "input.fps", "input.rtsp.latency_ms",
                "inference.frames"):
        assert config.integer(key) >= 0, key
    assert config.integer("inference.max_detections") > 0
    for key in ("inference.min_score", "inference.nms_iou"):
        assert 0 <= config.number(key) <= 1, key
    for key in ("output.insight.video_port_base", "output.insight.metadata_port_base"):
        assert 1 <= config.integer(key) <= 65535, key
    assert config.string("output.insight.host")
    # Read for its type only: true and false are both valid.
    config.boolean("input.rtsp.tcp")
