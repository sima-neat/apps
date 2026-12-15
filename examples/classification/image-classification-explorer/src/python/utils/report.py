"""Print each image's classes and write them all to a CSV file. Mirrors utils/report.h in the C++
implementation.
"""

from __future__ import annotations

import csv
from pathlib import Path

from utils.classify import Prediction, agreement

# Each model's ID and its prediction for every image, in image order.
ModelResults = list[tuple[str, list[Prediction]]]

CSV_HEADER = ["image", "model", "class_id", "label", "probability"]


def summary_line(index: int, paths: list[Path], results: ModelResults) -> str:
    """The top-1 class of each model for image `index`, and whether the models agree."""
    predictions = [model_predictions[index] for _, model_predictions in results]
    classes = ", ".join(
        f"{model_id} {prediction.label} ({prediction.probability:.2f})"
        for (model_id, _), prediction in zip(results, predictions)
    )
    verdict = "agree" if agreement(predictions) else "disagree"
    return f"[{index + 1}/{len(paths)}] {paths[index].name}: {classes} -> {verdict}"


def write_csv(path: Path, paths: list[Path], results: ModelResults) -> None:
    """One row per image and model, images in order and models in config order."""
    with path.open("w", newline="", encoding="utf-8") as handle:
        # LF line ends, as the C++ implementation writes.
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(CSV_HEADER)
        for index, image_path in enumerate(paths):
            for model_id, predictions in results:
                prediction = predictions[index]
                writer.writerow(
                    [
                        str(image_path),
                        model_id,
                        prediction.class_id,
                        prediction.label,
                        f"{prediction.probability:.4f}",
                    ]
                )
