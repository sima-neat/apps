"""Classify a folder of images with several ImageNet models and compare their top-1 classes.

Each model classifies every image in turn. The CPU resizes and crops each image as the model was
evaluated, and Neat normalizes it and runs the model.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pyneat

# The helpers the examples share live in <apps root>/support/python.
for apps_root in Path(__file__).resolve().parents:
    if (apps_root / "support" / "python" / "sima_examples").is_dir():
        sys.path.insert(0, str(apps_root / "support" / "python"))
        break
else:
    raise SystemExit("support/python not found above this example; reinstall the Apps package")

from sima_examples.config import Config
from sima_examples.image_folder import image_paths, read_image
from sima_examples.labels import load_labels
from utils import classify, preprocess, report

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "common" / "config.yaml"


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser.parse_args(argv)


def model_options() -> pyneat.ModelOptions:
    """RGB images already cropped to the model's input size, normalized as for ImageNet."""
    options = pyneat.ModelOptions()
    options.preprocess.kind = pyneat.InputKind.Image
    options.preprocess.color_convert.input_format = pyneat.PreprocessColorFormat.RGB
    options.preprocess.preset = pyneat.NormalizePreset.ImageNet
    return options


def image_tensor(rgb: np.ndarray) -> pyneat.Tensor:
    return pyneat.Tensor.from_numpy(rgb, copy=True, image_format=pyneat.PixelFormat.RGB)


def classify_images(
    model: pyneat.Model, paths: list[Path], resize_filter: int, labels: list[str]
) -> list[classify.Prediction]:
    """The model's top-1 class for each image, in image order."""
    predictions = []
    for path in paths:
        # Cropped on the CPU: Neat's center crop has no bicubic filter (sima-neat/core#1342).
        rgb = preprocess.center_crop(read_image(path), resize_filter)
        scores = model.run([image_tensor(rgb)])[0].to_numpy(copy=True)
        predictions.append(classify.top_prediction(np.ravel(scores), labels))
    return predictions


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = Config.load(args.config)
    paths = image_paths(Path(config.string("input.source")))
    results: report.ModelResults = []
    for entry in config.mapping_list("model"):
        model_id = entry.string("id")
        resize_filter = entry.choice("id", preprocess.RESIZE_FILTERS)
        labels = load_labels(Path(entry.string("labels")))
        model_path = args.config.absolute().parent / entry.string("path")
        print(f"Classifying {len(paths)} images with {model_id}")
        model = pyneat.Model(str(model_path), model_options())
        results.append((model_id, classify_images(model, paths, resize_filter, labels)))
        # Released before the next model loads, so the models take the MLA one at a time.
        del model

    for index in range(len(paths)):
        print(report.summary_line(index, paths, results))
    output_dir = Path(config.string("output.dir"))
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "classifications.csv"
    report.write_csv(csv_path, paths, results)
    print(f"Done: {len(paths)} images, {len(results)} models -> {csv_path}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:  # noqa: BLE001 - report the cause in one line, not a traceback
        print(f"[ERR] {error}", file=sys.stderr)
        sys.exit(1)
