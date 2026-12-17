"""Regression tests for repository-owned Apps asset paths."""

from __future__ import annotations

import re
from pathlib import Path

from tests.utils import pytest_fixtures


APPS_ROOT = Path(__file__).resolve().parents[2]
DATASETS = APPS_ROOT / "assets/datasets"
SCENE_IMAGES = {
    "000000064084.jpg",
    "000000065350.jpg",
    "000000132796.jpg",
    "000000210273.jpg",
    "000000218424.jpg",
    "000000249129.jpg",
    "000000331075.jpg",
    "000000343218.jpg",
    "000000401862.jpg",
    "000000402992.jpg",
    "000000524108.jpg",
    "000000538364.jpg",
    "000000541055.jpg",
    "000000564133.jpg",
    "000000566758.jpg",
    "000000570756.jpg",
}
FACE_IMAGES = {
    "000000172877.jpg",
    "000000199771.jpg",
    "000000203389.jpg",
    "000000240250.jpg",
    "000000242946.jpg",
    "000000281759.jpg",
    "000000363666.jpg",
    "000000389812.jpg",
}
PCB_IMAGES = {
    "pcb_01_missing_hole.jpg",
    "pcb_02_open_circuit.jpg",
    "pcb_03_spur.jpg",
    "pcb_04_spurious_copper.jpg",
    "pcb_05_spurious_copper_rotated.jpg",
}


def _image_names(relative_dir: str) -> set[str]:
    return {path.name for path in (DATASETS / relative_dir).glob("*.jpg")}


def test_image_sets_have_expected_images():
    assert _image_names("scenes") == SCENE_IMAGES
    assert _image_names("faces") == FACE_IMAGES
    assert _image_names("pcb") == PCB_IMAGES


def test_datasets_hold_only_named_sets():
    assert sorted(path.name for path in DATASETS.iterdir()) == [
        "SOURCES.md",
        "faces",
        "goldfish",
        "patchcore",
        "pcb",
        "scenes",
        "speech",
    ]


def test_sources_name_every_shipped_file():
    sources = (DATASETS / "SOURCES.md").read_text(encoding="utf-8")
    named = set(re.findall(r"^\| `([^`]+)` \|", sources, re.MULTILINE))

    assert SCENE_IMAGES | FACE_IMAGES | {"goldfish.jpg", "sample.wav"} <= named
    for image_set in ("pcb", "patchcore"):
        assert f"## `{image_set}/`" in sources


def test_direct_pytest_defaults_to_shipped_scenes(monkeypatch):
    monkeypatch.delenv("SIMANEAT_APPS_TEST_MODELS_DIR", raising=False)
    monkeypatch.delenv("SIMANEAT_APPS_TEST_INPUT_DIR", raising=False)

    assert pytest_fixtures.models_dir.__wrapped__() == APPS_ROOT / "models"
    assert pytest_fixtures.test_images_dir.__wrapped__() == DATASETS / "scenes"


def test_obsolete_asset_directories_are_absent():
    for relative_dir in (
        Path("assets", "coco-images"),
        Path("assets", "datasets", "coco"),
        Path("assets", "datasets-test"),
        Path("assets", "images"),
        Path("assets", "portal"),
        Path("assets", "test_images"),
        Path("assets", "test_images_classification"),
    ):
        assert not (APPS_ROOT / relative_dir).exists()
