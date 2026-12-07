"""Classify a folder of images with several ImageNet models and compare their top-1 classes.

Each model classifies every image in turn. Neat resizes, crops, and normalizes each image as the
model was evaluated, and runs the model.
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
from utils import classify, report

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "common" / "config.yaml"
# The ImageNet classifiers this example was checked with. Another model needs an entry here.
MODEL_IDS = {name: name for name in ("resnet_50", "resnet_18", "densenet_121", "resnext_101_64x4d")}


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser.parse_args(argv)


def model_options() -> pyneat.ModelOptions:
    """BGR images of any size: shorter side to 256, center 224 x 224, normalized as for ImageNet."""
    options = pyneat.ModelOptions()
    options.preprocess.kind = pyneat.InputKind.Image
    options.preprocess.color_convert.input_format = pyneat.PreprocessColorFormat.BGR
    options.preprocess.resize.mode = pyneat.ResizeMode.Crop
    options.preprocess.resize.shorter_side = 256
    # Antialiased, like the Pillow resize these models were evaluated with.
    options.preprocess.resize.interpolation = pyneat.ResizeInterpolation.BilinearAntialiased
    options.preprocess.preset = pyneat.NormalizePreset.ImageNet
    return options


def image_tensor(bgr: np.ndarray) -> pyneat.Tensor:
    return pyneat.Tensor.from_numpy(bgr, copy=True, image_format=pyneat.PixelFormat.BGR)


def classify_images(
    model: pyneat.Model, paths: list[Path], labels: list[str]
) -> list[classify.Prediction]:
    """The model's top-1 class for each image, in image order."""
    predictions = []
    for path in paths:
        scores = model.run([image_tensor(read_image(path))])[0].to_numpy(copy=True)
        predictions.append(classify.top_prediction(np.ravel(scores), labels))
    return predictions


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = Config.load(args.config)
    config.require_set()
    paths = image_paths(Path(config.string("input.source")))
    entries = config.mapping_list("model")
    if len(entries) < 2:
        raise ValueError("model: needs at least two entries to compare")
    results: report.ModelResults = []
    for entry in entries:
        model_id = entry.choice("id", MODEL_IDS)
        labels = load_labels(Path(entry.string("labels")))
        model_path = args.config.absolute().parent / entry.string("path")
        print(f"Classifying {len(paths)} images with {model_id}")
        model = pyneat.Model(str(model_path), model_options())
        results.append((model_id, classify_images(model, paths, labels)))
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
