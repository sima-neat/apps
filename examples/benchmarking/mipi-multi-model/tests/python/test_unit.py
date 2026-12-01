"""Unit tests for the MIPI multi-model example. The metadata it sends is tested once, with the
shared library, under tests/scripts/. tests/cpp/test_unit.cpp runs the same tests in C++."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tests.utils.config_cases import load_example_main

EXAMPLE_DIR = Path(__file__).resolve().parents[2]
APPS_ROOT = EXAMPLE_DIR.parents[2]
COMMON_DIR = EXAMPLE_DIR / "src" / "common"

main_module = load_example_main(EXAMPLE_DIR, "mipi_multi_model_main")
results = main_module.results

pytestmark = pytest.mark.unit


def test_shipped_config_names_a_supported_model_camera_mode_and_labels():
    """The checks the application leaves to its config: the values it reads are usable."""
    config = main_module.Config.load(COMMON_DIR / "config.yaml")
    assert config.string("model.id") in main_module.MODEL_IDS
    assert config.string("model.id") == "yolo26"
    model_path = COMMON_DIR / config.string("model.path")
    assert model_path.name == "yolo26n_w8a8_mpk.tar.gz"
    # The packaged path reaches prebuilt-apps/models from the config file.
    assert model_path.resolve().is_relative_to(APPS_ROOT / "models")
    # The model's 80 class IDs index the labels directly.
    assert len(main_module.load_labels(APPS_ROOT / config.string("model.labels"))) == 80
    for key in ("input.width", "input.height", "input.fps", "inference.max_detections"):
        assert config.integer(key) > 0, key
    assert config.integer("inference.frames") >= 0
    # Core's box decode rejects a score threshold of 1 when it builds the model.
    assert 0 <= config.number("inference.min_score") < 1
    assert 0 <= config.number("inference.nms_iou") <= 1
    for key in ("output.insight.video_port_base", "output.insight.metadata_port_base"):
        assert 1 <= config.integer(key) <= 65535, key
    assert config.string("output.insight.host")


def test_classification_line_names_the_best_class_and_its_score():
    scores = np.array([[0.1, 0.7, 0.2]], dtype=np.float32)
    assert results.classification_line(scores) == "class_id=1 score=0.700"


def test_depth_line_gives_the_smallest_and_largest_value():
    depth = np.array([[[2.0, 0.5], [3.125, 1.0]]], dtype=np.float32)
    assert results.depth_line(depth) == "depth min=0.500 max=3.125"
