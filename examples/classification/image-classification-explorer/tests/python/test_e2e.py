"""E2E tests for image-classification-explorer (Python). tests/cpp/test_e2e.cpp runs the same
cases with the C++ binary."""

from __future__ import annotations

import csv
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from tests.utils.output_assertions import supported_image_files

EXAMPLE_DIR = Path(__file__).resolve().parents[2]
APPS_ROOT = EXAMPLE_DIR.parents[2]
MAIN_PY = EXAMPLE_DIR / "src" / "python" / "main.py"
GOLDFISH = Path(
    os.environ.get("SIMANEAT_APPS_TEST_CLASSIFICATION_IMAGE", "").strip()
    or APPS_ROOT / "assets" / "datasets-test" / "imagenet" / "goldfish.jpeg"
)
GOLDFISH_CLASS_ID = 1
# Every shipped model gives the goldfish at least this probability.
MIN_GOLDFISH_PROBABILITY = 0.2
SUMMARY_LINE = re.compile(r"^\[\d+/\d+\] (\S+): .* -> (agree|disagree)$", re.MULTILINE)


def _models(models_dir: Path) -> list[dict]:
    """The shipped model entries, each with its package under the test's models folder."""
    shipped = yaml.safe_load((EXAMPLE_DIR / "src" / "common" / "config.yaml").read_text())["model"]
    return [dict(entry, path=str(models_dir / Path(entry["path"]).name)) for entry in shipped]


def _classify(models, input_dir, output_dir, config_writer, timeout_ms) -> list[dict]:
    """Run the example from the Apps root, where the shipped labels paths start, and return the
    CSV rows after checking its stdout lists every image once."""
    config_path = config_writer(
        {"model": models, "input": {"source": str(input_dir)}, "output": {"dir": str(output_dir)}}
    )
    result = subprocess.run(
        [sys.executable, str(MAIN_PY), "--config", str(config_path)],
        capture_output=True,
        text=True,
        timeout=timeout_ms / 1000,
        cwd=str(APPS_ROOT),
    )
    assert result.returncode == 0, (
        f"main.py exited with code {result.returncode}\n"
        f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )
    images = [path.name for path in supported_image_files(input_dir)]
    assert [name for name, _ in SUMMARY_LINE.findall(result.stdout)] == images, result.stdout
    with (output_dir / "classifications.csv").open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _skip_unless_models_exist(models, skip_unless_e2e_ready) -> None:
    missing = [entry["path"] for entry in models if not Path(entry["path"]).is_file()]
    skip_unless_e2e_ready(not missing, f"models not found: {', '.join(missing)}")


@pytest.mark.e2e
class TestE2E:
    def test_full_pipeline(
        self,
        models_dir,
        test_images_dir,
        tmp_output_dir,
        test_timeout_ms,
        skip_unless_e2e_ready,
        e2e_config_writer,
    ):
        skip_unless_e2e_ready(
            test_images_dir.is_dir() and bool(supported_image_files(test_images_dir)),
            f"test_images_dir has no images to process: {test_images_dir}",
        )
        models = _models(models_dir)
        _skip_unless_models_exist(models, skip_unless_e2e_ready)

        rows = _classify(models, test_images_dir, tmp_output_dir, e2e_config_writer, test_timeout_ms)

        # One row per image and model, models in config order, each label the label file's line
        # for its class ID.
        images = supported_image_files(test_images_dir)
        assert [(row["image"], row["model"]) for row in rows] == [
            (str(image), entry["id"]) for image in images for entry in models
        ]
        for row, entry in zip(rows, models * len(images)):
            labels = (APPS_ROOT / entry["labels"]).read_text(encoding="utf-8").splitlines()
            assert row["label"] == labels[int(row["class_id"])], row
            assert 0 < float(row["probability"]) <= 1, row

    def test_goldfish_is_class_1_for_every_model(
        self,
        models_dir,
        tmp_output_dir,
        test_timeout_ms,
        skip_unless_e2e_ready,
        e2e_config_writer,
    ):
        skip_unless_e2e_ready(GOLDFISH.is_file(), f"goldfish test image not found: {GOLDFISH}")
        models = _models(models_dir)
        _skip_unless_models_exist(models, skip_unless_e2e_ready)
        input_dir = tmp_output_dir.parent / "goldfish"
        input_dir.mkdir()
        shutil.copy(GOLDFISH, input_dir)

        rows = _classify(models, input_dir, tmp_output_dir, e2e_config_writer, test_timeout_ms)

        # A regression in the crop, the normalization, or the label lookup changes the answer.
        assert [row["model"] for row in rows] == [entry["id"] for entry in models]
        for row in rows:
            assert int(row["class_id"]) == GOLDFISH_CLASS_ID, row
            assert row["label"] == "goldfish", row
            assert float(row["probability"]) >= MIN_GOLDFISH_PROBABILITY, row
