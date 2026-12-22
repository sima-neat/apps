"""Unit tests for the detection-to-vlm example: which box is cropped and when, and the checks the
nodes leave to their config. They import no node file, because CI DevKits have no ROS 2."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.utils.config_cases import shipped_config

EXAMPLE_DIR = Path(__file__).resolve().parents[2]
APPS_ROOT = EXAMPLE_DIR.parents[2]
COMMON_DIR = EXAMPLE_DIR / "src" / "common"
PERSON, CAR = 0, 2

pytestmark = pytest.mark.unit


def _crop_picker(interval_seconds: float):
    """A person picker. The module loads by path, because every example has a `utils` package."""
    support = str(APPS_ROOT / "support" / "python")
    if support not in sys.path:
        sys.path.insert(0, support)
    path = EXAMPLE_DIR / "src" / "python" / "utils" / "crop_picker.py"
    spec = importlib.util.spec_from_file_location("detection_to_vlm_crop_picker", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.CropPicker(PERSON, interval_seconds)


def _box(class_id: int, score: float):
    return SimpleNamespace(x1=0.0, y1=0.0, x2=50.0, y2=100.0, score=score, class_id=class_id)


def test_the_highest_score_box_of_the_class_is_picked():
    best = _box(PERSON, 0.8)
    boxes = [_box(PERSON, 0.5), _box(CAR, 0.9), best, _box(PERSON, 0.6)]
    assert _crop_picker(3.0).pick(boxes, now=0.0) is best


def test_a_box_is_picked_at_most_once_per_interval():
    picker = _crop_picker(3.0)
    boxes = [_box(PERSON, 0.8)]
    picked = [now for now in (10.0, 11.0, 12.9, 13.0, 15.9, 16.0) if picker.pick(boxes, now)]
    assert picked == [10.0, 13.0, 16.0]


def test_a_frame_without_the_class_does_not_start_an_interval():
    """The first person after an empty scene is described at once, not an interval later."""
    picker = _crop_picker(3.0)
    assert picker.pick([], now=10.0) is None
    assert picker.pick([_box(CAR, 0.9)], now=10.1) is None
    assert picker.pick([_box(PERSON, 0.4)], now=10.2) is not None


def test_shipped_config_is_usable():
    """The checks the nodes leave to their config."""
    config = shipped_config(COMMON_DIR / "config.yaml")

    model_path = COMMON_DIR / config.string("model.path")
    assert model_path.name == "yolo26m_w16a16_mpk.tar.gz"
    # The packaged path reaches prebuilt-apps/models from the config file.
    assert model_path.resolve().is_relative_to(APPS_ROOT / "models")
    labels = (APPS_ROOT / config.string("model.labels")).read_text().splitlines()
    # YOLO26's class IDs index the 80 COCO labels.
    assert len(labels) == 80
    assert config.string("app.crop_label") in labels
    assert config.number("app.crop_interval_seconds") > 0

    assert config.string("input.source").startswith("rtsp://")
    assert config.string("input.codec") in ("h264", "h265")
    assert isinstance(config.boolean("input.rtsp.tcp"), bool)
    for key in ("input.width", "input.height", "input.fps", "input.rtsp.latency_ms"):
        assert config.integer(key) >= 0, key
    assert 0 <= config.number("inference.min_score") <= 1
    assert 0 <= config.number("inference.nms_iou") <= 1
    assert config.integer("inference.max_detections") > 0

    assert config.string("output.insight.host")
    for key in ("output.insight.video_port_base", "output.insight.metadata_port_base"):
        assert 1 <= config.integer(key) <= 65535, key

    assert config.string("genai.model_dir")
    # 0 sets no limit, and a stop signal would then wait for an answer of any length.
    assert config.integer("genai.max_tokens") > 0
    assert config.string("genai.system_prompt").strip()
    assert config.string("genai.user_prompt").strip()
