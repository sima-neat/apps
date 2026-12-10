"""Find the faces in every image in a folder with RetinaFace, and save annotated copies.

Neat letterboxes each image to the model input, subtracts RetinaFace's BGR mean, and runs the
model. The application decodes the faces and their five landmarks on the host.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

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
from sima_examples.image_folder import image_paths
from sima_examples.letterbox import letterbox
from utils import retinaface

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "common" / "config.yaml"
# RetinaFace's per-channel BGR mean, in pixel values.
BGR_MEAN = (104.0, 117.0, 123.0)
# The gray of the letterbox bars, in pixel values. RetinaFace was given 0 after the mean was
# subtracted, which is about this gray before it.
PAD_VALUE = 114


def quantization_step(model_path: Path) -> float:
    """The INT8 step of the model's input, 1 / the scale the package quantizes it with."""
    scale = pyneat.Model(str(model_path)).resolved_preprocess_plan().effective.quantize.scale
    if not scale > 0:
        raise RuntimeError(f"{model_path}: the package gives no input quantization scale")
    return 1.0 / scale


def model_options(step: float, max_size: tuple[int, int]) -> pyneat.ModelOptions:
    """BGR images of any size up to max_size: letterboxed to the model input with gray bars,
    minus RetinaFace's BGR mean, in pixel values. `step` is quantization_step()."""
    options = pyneat.ModelOptions()
    options.preprocess.kind = pyneat.InputKind.Image
    options.preprocess.color_convert.input_format = pyneat.PreprocessColorFormat.BGR
    options.preprocess.input_max_width = max_size[0]
    options.preprocess.input_max_height = max_size[1]
    # RetinaFace was trained on BGR, so the channels stay in that order. Auto gives RGB for this
    # package.
    options.preprocess.color_convert.output_format = pyneat.PreprocessColorFormat.BGR
    options.preprocess.resize.mode = pyneat.ResizeMode.Letterbox
    options.preprocess.resize.placement = pyneat.LetterboxPlacement.Center
    options.preprocess.resize.pad_value = PAD_VALUE
    # The mode and the pad do not turn the resize on by themselves.
    options.preprocess.resize.enable = pyneat.AutoFlag.On
    # Fixed source arithmetic subtracts the mean from the pixel values themselves, with no
    # / 255, so the model gets pixel - mean, as RetinaFace was trained. It needs the source
    # multiplier, the package's INT8 step, and an FP32 sampler: BilinearAntialiased.
    options.preprocess.resize.interpolation = pyneat.ResizeInterpolation.BilinearAntialiased
    options.preprocess.rescale_factor = 1.0
    options.preprocess.quantization_step = step
    options.preprocess.floating_conversion = pyneat.PreprocFloatingConversion.Legacy
    # Neat's normalize mean is always in RGB order (Core documents normalization coefficients
    # in semantic RGB order, even for BGR output), so a BGR model's mean is passed reversed:
    # (123, 117, 104). See
    # https://github.com/sima-neat/core/blob/main/docs/develop-apps/advanced-concepts/data-model-contracts/image-transforms.md
    # The fixed arithmetic above is needed as well. On a DevKit the outputs differed from
    # those for pixel - (104, 117, 123) computed on the host by 0.50 on average with the mean
    # in BGR order, 0.25 reversed, 0.019 reversed with the fixed arithmetic, and 0.0 for the
    # host tensor itself.
    options.preprocess.normalize.mean = list(reversed(BGR_MEAN))
    options.preprocess.normalize.stddev = [1.0, 1.0, 1.0]
    options.preprocess.normalize.has_explicit_stats = True
    return options


def size_problem(width: int, height: int, max_size: tuple[int, int]) -> str:
    """Why the model cannot take an image of this size, or "" when it can."""
    if width > max_size[0] or height > max_size[1]:
        return (
            f"{width}x{height} is larger than inference.input_max_width x "
            f"inference.input_max_height ({max_size[0]}x{max_size[1]})"
        )
    return ""


def image_tensor(bgr: np.ndarray) -> pyneat.Tensor:
    return pyneat.Tensor.from_numpy(bgr, copy=True, image_format=pyneat.PixelFormat.BGR)


def detect_faces(
    model: pyneat.Model,
    bgr: np.ndarray,
    *,
    min_score: float,
    nms_iou: float,
    max_detections: int,
) -> list[dict[str, Any]]:
    """The faces in `bgr`, best first, with boxes and landmarks in image pixels."""
    outputs = []
    for tensor in model.run([image_tensor(bgr)]):
        if tensor.dtype != pyneat.TensorDType.Float32:
            raise RuntimeError("Expected Float32 tensor output")
        outputs.append(np.asarray(tensor.to_numpy(copy=True)))
    bboxes, scores, landmarks = retinaface.parse_retinaface_outputs(outputs)
    fit = letterbox(bgr.shape[1], bgr.shape[0], retinaface.INFER_WIDTH, retinaface.INFER_HEIGHT)
    return retinaface.postprocess_retinaface(
        bboxes,
        scores,
        landmarks,
        fit,
        min_score=min_score,
        nms_iou=nms_iou,
        max_detections=max_detections,
    )


def draw_detections(image_bgr: np.ndarray, detections: list[dict[str, Any]]) -> np.ndarray:
    out = image_bgr.copy()
    for det in detections:
        box = det["box"]
        score = det["score"]
        x1, y1, x2, y2 = [int(round(v)) for v in box.tolist()]
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            out,
            f"{score:.3f}",
            (x1, max(0, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )
        landm = det.get("landmarks")
        if landm is not None:
            pts = landm.reshape(5, 2)
            for (x, y) in pts:
                cv2.circle(out, (int(round(x)), int(round(y))), 2, (0, 0, 255), -1)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="RetinaFace face detection folder example")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Path to YAML configuration")
    args = parser.parse_args()

    try:
        config = Config.load(args.config)
        # A relative model.path starts at the config file.
        model_path = args.config.absolute().parent / config.string("model.path")
        output_dir = Path(config.string("output.dir"))
        min_score = config.number("inference.min_score")
        nms_iou = config.number("inference.nms_iou")
        max_detections = config.integer("inference.max_detections")
        max_size = (
            config.integer("inference.input_max_width"),
            config.integer("inference.input_max_height"),
        )
        paths = image_paths(Path(config.string("input.source")))
    except (OSError, TypeError, ValueError) as e:
        print(e, file=sys.stderr)
        return 2
    if not model_path.is_file():
        print(f"Model file does not exist: {model_path}", file=sys.stderr)
        return 2

    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        options = model_options(quantization_step(model_path), max_size)
        model = pyneat.Model(str(model_path), options)
    except Exception as e:
        print(f"Error loading the model: {e}", file=sys.stderr)
        return 3

    processed = 0
    failed = 0
    for index, image_path in enumerate(paths, 1):
        bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if bgr is None:
            print(f"Failed to read image: {image_path}", file=sys.stderr)
            return 3
        problem = size_problem(bgr.shape[1], bgr.shape[0], max_size)
        if problem:
            print(f"[ERR] {image_path.name}: {problem}", file=sys.stderr)
            failed += 1
            continue
        try:
            detections = detect_faces(
                model,
                bgr,
                min_score=min_score,
                nms_iou=nms_iou,
                max_detections=max_detections,
            )
        except Exception as e:
            print(f"Error during inference for {image_path}: {e}", file=sys.stderr)
            return 3

        out_img = draw_detections(bgr, detections)
        output_path = output_dir / f"{image_path.stem}_retinaface.png"
        cv2.imwrite(str(output_path), out_img)
        processed += 1
        print(
            f"[{index}/{len(paths)}] {image_path.name}: {len(detections)} detections -> "
            f"{output_path.name}"
        )

    print(f"Done: {processed} images processed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
