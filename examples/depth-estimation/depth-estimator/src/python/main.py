"""Estimate the depth of every image in a folder with Depth Anything 3 Small.

Neat resizes, crops, and normalizes each image as the model expects, and runs the model. The
application saves the image, its depth, and the model's confidence side by side.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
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
from utils import visualize

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "common" / "config.yaml"


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser.parse_args(argv)


def model_options() -> pyneat.ModelOptions:
    """BGR images of any size: scaled to cover the model input, its center cut out, and
    normalized as for ImageNet."""
    options = pyneat.ModelOptions()
    options.preprocess.kind = pyneat.InputKind.Image
    options.preprocess.color_convert.input_format = pyneat.PreprocessColorFormat.BGR
    options.preprocess.resize.mode = pyneat.ResizeMode.Crop
    # Antialiased, so an image much larger than the model input does not alias when shrunk.
    options.preprocess.resize.interpolation = pyneat.ResizeInterpolation.BilinearAntialiased
    options.preprocess.preset = pyneat.NormalizePreset.ImageNet
    return options


def image_tensor(bgr: np.ndarray) -> pyneat.Tensor:
    return pyneat.Tensor.from_numpy(bgr, copy=True, image_format=pyneat.PixelFormat.BGR)


def output_map(tensor: pyneat.Tensor) -> np.ndarray:
    return visualize.plane(tensor.to_numpy(copy=False))


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = Config.load(args.config)
    paths = image_paths(Path(config.string("input.source")))
    output_dir = Path(config.string("output.dir"))
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.config.absolute().parent / config.string("model.path")
    model = pyneat.Model(str(model_path), model_options())

    for index, path in enumerate(paths, start=1):
        bgr = read_image(path)
        outputs = model.run([image_tensor(bgr)])
        if len(outputs) != 2:
            raise ValueError(f"expected depth and depth_conf outputs, got {len(outputs)} tensors")
        view = visualize.depth_view(bgr, output_map(outputs[0]), output_map(outputs[1]))
        out_path = output_dir / f"{path.stem}.png"
        if not cv2.imwrite(str(out_path), view):
            raise OSError(f"cannot write {out_path}")
        print(f"[{index}/{len(paths)}] {path.name} -> {out_path.name}")

    print(f"Done: {len(paths)} images -> {output_dir}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:  # noqa: BLE001 - report the cause in one line, not a traceback
        print(f"[ERR] {error}", file=sys.stderr)
        sys.exit(1)
