"""Unit tests for the image classification explorer: the checks the application leaves to its config,
and its own crop, top-1 class, and report. tests/cpp/test_unit.cpp runs the same checks in C++.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tests.utils.config_cases import load_example_main

EXAMPLE_DIR = Path(__file__).resolve().parents[2]
COMMON_DIR = EXAMPLE_DIR / "src" / "common"
APPS_ROOT = EXAMPLE_DIR.parents[2]

main_module = load_example_main(EXAMPLE_DIR, "image_classification_explorer_main")
preprocess = main_module.preprocess
classify = main_module.classify
report = main_module.report
Prediction = classify.Prediction

pytestmark = pytest.mark.unit


def test_shipped_config_names_supported_models_labels_and_folders():
    """The checks the application leaves to its config: the values it reads are usable."""
    config = main_module.Config.load(COMMON_DIR / "config.yaml")
    entries = config.mapping_list("model")
    model_ids = [entry.string("id") for entry in entries]
    assert model_ids == ["resnet_50", "resnet_18", "densenet_121", "resnext_101_64x4d"]
    for entry, model_id in zip(entries, model_ids):
        # Each ID picks the resize filter its model was evaluated with.
        assert model_id in preprocess.RESIZE_FILTERS
        model_path = COMMON_DIR / entry.string("path")
        assert model_path.name == f"{model_id}_w16a16_mpk.tar.gz"
        # The packaged path reaches prebuilt-apps/models from the config file.
        assert model_path.resolve().is_relative_to(APPS_ROOT / "models")
        # The models score the 1000 ImageNet classes, IDs 0 to 999.
        labels = main_module.load_labels(APPS_ROOT / entry.string("labels"))
        assert len(labels) == 1000
        assert labels[0] == "tench" and labels[1] == "goldfish"
    # The CSV goes to its own folder under sandbox/, never into the input folder.
    input_dir = (APPS_ROOT / config.string("input.source")).resolve()
    output_dir = (APPS_ROOT / config.string("output.dir")).resolve()
    assert main_module.image_paths(input_dir)
    assert input_dir != output_dir
    assert output_dir.is_relative_to(APPS_ROOT / "sandbox")


def test_resized_size_scales_the_shorter_side_to_256():
    # 256 * 500 / 300 is 426.67, truncated to 426.
    assert preprocess.resized_size(500, 300) == (426, 256)
    assert preprocess.resized_size(300, 500) == (256, 426)
    assert preprocess.resized_size(256, 256) == (256, 256)


def test_crop_offset_centers_the_window_and_rounds_a_half_pixel_to_even():
    assert preprocess.crop_offset(0) == 0
    assert preprocess.crop_offset(32) == 16
    assert preprocess.crop_offset(1) == 0  # 0.5 rounds to 0
    assert preprocess.crop_offset(33) == 16  # 16.5 rounds to 16
    assert preprocess.crop_offset(35) == 18  # 17.5 rounds to 18


def test_center_crop_cuts_the_center_and_returns_rgb():
    # Shorter side already 256, so no resize: blue is x / 2, red is y, green 0.
    height, width = 256, 512
    bgr = np.zeros((height, width, 3), dtype=np.uint8)
    bgr[:, :, 0] = (np.arange(width) // 2).astype(np.uint8)[np.newaxis, :]
    bgr[:, :, 2] = np.arange(height).astype(np.uint8)[:, np.newaxis]

    rgb = preprocess.center_crop(bgr, preprocess.RESIZE_FILTERS["resnet_50"])

    assert rgb.shape == (224, 224, 3)
    # The window starts at y 16 and x 144; RGB puts red first.
    assert tuple(rgb[0, 0]) == (16, 0, 72)
    assert tuple(rgb[223, 223]) == (239, 0, 183)


def test_center_crop_resizes_any_image_to_224():
    for height, width in ((480, 640), (100, 50)):
        image = np.full((height, width, 3), 90, dtype=np.uint8)
        rgb = preprocess.center_crop(image, preprocess.RESIZE_FILTERS["resnet_18"])
        assert rgb.shape == (224, 224, 3)
        assert np.all(rgb == 90)


def test_center_crop_uses_the_model_filter_only_to_enlarge():
    noise = np.random.default_rng(7).integers(0, 256, size=(600, 800, 3), dtype=np.uint8)
    small = noise[:100, :150]
    bicubic, bilinear = preprocess.RESIZE_FILTERS["resnet_50"], preprocess.RESIZE_FILTERS["resnet_18"]
    # Shrinking averages areas whatever the model's filter.
    assert np.array_equal(
        preprocess.center_crop(noise, bicubic), preprocess.center_crop(noise, bilinear)
    )
    assert not np.array_equal(
        preprocess.center_crop(small, bicubic), preprocess.center_crop(small, bilinear)
    )


def test_top_prediction_is_the_highest_score_with_its_softmax_probability():
    scores = np.array([0.0, np.log(3.0), 0.0], dtype=np.float32)
    prediction = classify.top_prediction(scores, ["a", "b", "c"])
    assert prediction.class_id == 1
    assert prediction.label == "b"
    # exp scores 1, 3, 1: softmax 3 / 5.
    assert prediction.probability == pytest.approx(0.6, abs=1e-6)


def test_top_prediction_rejects_scores_the_labels_do_not_match():
    with pytest.raises(ValueError, match="scores 3 classes, but its labels file has 2"):
        classify.top_prediction(np.zeros(3, dtype=np.float32), ["a", "b"])


def test_agreement_compares_class_ids_not_labels():
    crane_bird, crane_machine = Prediction(134, "crane", 0.9), Prediction(517, "crane", 0.8)
    assert classify.agreement([crane_bird, Prediction(134, "crane", 0.5)])
    assert not classify.agreement([crane_bird, crane_machine])


RESULTS = [
    ("resnet_50", [Prediction(1, "goldfish", 0.9952), Prediction(281, "tabby", 0.4)]),
    ("resnet_18", [Prediction(1, "goldfish", 0.871), Prediction(285, "Egyptian cat", 0.35)]),
]
PATHS = [Path("in/fish.jpg"), Path("in/cat.jpg")]


def test_summary_line_names_each_models_class_and_whether_they_agree():
    assert report.summary_line(0, PATHS, RESULTS) == (
        "[1/2] fish.jpg: resnet_50 goldfish (1.00), resnet_18 goldfish (0.87) -> agree"
    )
    assert report.summary_line(1, PATHS, RESULTS) == (
        "[2/2] cat.jpg: resnet_50 tabby (0.40), resnet_18 Egyptian cat (0.35) -> disagree"
    )


def test_write_csv_writes_one_row_per_image_and_model(tmp_path):
    csv_path = tmp_path / "classifications.csv"
    report.write_csv(csv_path, PATHS, RESULTS)
    assert csv_path.read_bytes().decode() == (
        "image,model,class_id,label,probability\n"
        f"{PATHS[0]},resnet_50,1,goldfish,0.9952\n"
        f"{PATHS[0]},resnet_18,1,goldfish,0.8710\n"
        f"{PATHS[1]},resnet_50,281,tabby,0.4000\n"
        f"{PATHS[1]},resnet_18,285,Egyptian cat,0.3500\n"
    )
