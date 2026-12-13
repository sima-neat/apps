"""Unit tests for the image classification explorer: its shipped config loads, and its own top-1
class and report. tests/cpp/test_unit.cpp runs the same checks in C++.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tests.utils.config_cases import load_example_main, shipped_config

EXAMPLE_DIR = Path(__file__).resolve().parents[2]
COMMON_DIR = EXAMPLE_DIR / "src" / "common"
APPS_ROOT = EXAMPLE_DIR.parents[2]

main_module = load_example_main(EXAMPLE_DIR, "image_classification_explorer_main")
classify = main_module.classify
report = main_module.report
Prediction = classify.Prediction

pytestmark = pytest.mark.unit


def test_shipped_config_loads_and_its_paths_resolve():
    """The shipped config loads, and every path it names resolves from where main reads it."""
    config = shipped_config(COMMON_DIR / "config.yaml")
    entries = config.mapping_list("model")
    assert entries
    for entry in entries:
        assert entry.string("id")
        # The packaged path reaches prebuilt-apps/models from the config file.
        assert (COMMON_DIR / entry.string("path")).resolve().is_relative_to(APPS_ROOT / "models")
        assert (APPS_ROOT / entry.string("labels")).is_file()
    assert (APPS_ROOT / config.string("input.source")).is_dir()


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
