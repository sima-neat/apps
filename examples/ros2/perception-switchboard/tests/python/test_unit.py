"""Unit tests: the shipped config, and the views Insight shows. They import no node file, because
the CI DevKits have no ROS 2."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from tests.utils.config_cases import shipped_config

EXAMPLE_DIR = Path(__file__).resolve().parents[2]
APPS_ROOT = EXAMPLE_DIR.parents[2]
COMMON_DIR = EXAMPLE_DIR / "src" / "common"
VIEWS_PY = EXAMPLE_DIR / "src" / "python" / "utils" / "views.py"

# Loaded under its own name, because every example has a package called utils.
SPEC = importlib.util.spec_from_file_location("perception_switchboard_views", VIEWS_PY)
views = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(views)

pytestmark = pytest.mark.unit


def test_shipped_config_is_usable():
    """The values the nodes read from the shipped config are usable."""
    config = shipped_config(COMMON_DIR / "config.yaml")
    models = {entry.string("id"): entry for entry in config.mapping_list("model")}
    assert {name: Path(entry.string("path")).name for name, entry in models.items()} == {
        "segmenter": "yolo26m_seg_w16a16_mpk.tar.gz",
        "depth": "depth_anything_3_small_1view_280x504_w8a16_mpk.tar.gz",
    }
    for entry in models.values():
        # The packaged path reaches prebuilt-apps/models from the config file.
        assert (COMMON_DIR / entry.string("path")).resolve().is_relative_to(APPS_ROOT / "models")
    labels = (APPS_ROOT / models["segmenter"].string("labels")).read_text(encoding="utf-8")
    assert len(labels.splitlines()) == 80

    assert config.string("input.source").startswith("rtsp://")
    assert config.string("input.codec") in ("h264", "h265")
    for key in ("input.width", "input.height", "input.fps", "input.rtsp.latency_ms"):
        assert config.integer(key) >= 0, key
    config.boolean("input.rtsp.tcp")
    for key in ("inference.min_score", "inference.nms_iou"):
        assert 0 <= config.number(key) <= 1, key
    assert config.integer("inference.max_detections") > 0
    assert config.string("output.insight.host")
    # The depth view uses the port after the segments view.
    assert 1 <= config.integer("output.insight.video_port_base") <= 65534
    # The working directory is the bundle's root.
    assert config.string("genai.model_dir") == "models/Qwen3-VL-2B-Instruct-GPTQ-a16w4"
    # Launch kills a node 40 s after a stop, and an answer in progress must end before that.
    assert 0 < config.integer("genai.max_tokens") <= 256
    assert config.string("genai.system_prompt")


def test_draw_segments_outlines_each_segment_on_the_image_itself():
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    segment = {
        "label": "person",
        "confidence": 0.9,
        "bbox": [50, 40, 60, 50],
        "mask": [[50, 40], [109, 40], [109, 89], [50, 89]],
    }
    views.draw_segments(image, [segment])
    for x, y in ((80, 40), (109, 60), (80, 89), (50, 60)):
        assert image[y, x].tolist() == list(views.OUTLINE_BGR), (x, y)
    # An outline, not a filled shape, and nothing away from the segment and its label.
    assert not image[60, 80].any()
    assert not image[45:, 115:].any()
    # The label stands above the box.
    assert image[20:36, 50:109].any()


def test_draw_segments_keeps_the_label_of_a_segment_at_the_top_edge_visible():
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    segment = {
        "label": "car",
        "confidence": 0.5,
        "bbox": [20, 0, 100, 90],
        "mask": [[20, 0], [119, 0], [119, 89], [20, 89]],
    }
    views.draw_segments(image, [segment])
    assert image[5:17, 24:60].any()


def test_color_depth_shows_nearer_brighter_across_the_images_own_range():
    view = views.color_depth(np.array([[1.0, 5.5, 10.0]], dtype=np.float32))
    assert view.shape == (1, 3, 3) and view.dtype == np.uint8
    brightness = view[0].astype(int).sum(axis=1).tolist()
    assert brightness[0] > brightness[1] > brightness[2]
    farther = views.color_depth(np.array([[2.0, 11.0, 20.0]], dtype=np.float32))
    assert np.array_equal(view, farther)


def test_color_depth_takes_a_flat_map():
    view = views.color_depth(np.full((2, 2), 3.0, dtype=np.float32))
    assert (view == view[0, 0]).all()
