"""Crop an image the way the ImageNet models were evaluated: shorter side to 256, then the center
224 x 224. Mirrors utils/preprocess.h in the C++ implementation.
"""

from __future__ import annotations

import cv2
import numpy as np

RESIZE_SHORTER = 256
CROP_SIZE = 224

# The filter each model's evaluation resized with, by model ID.
RESIZE_FILTERS = {
    "resnet_50": cv2.INTER_CUBIC,
    "resnet_18": cv2.INTER_LINEAR,
    "densenet_121": cv2.INTER_CUBIC,
    "resnext_101_64x4d": cv2.INTER_LINEAR,
}


def resized_size(width: int, height: int) -> tuple[int, int]:
    """(width, height) with the shorter side at RESIZE_SHORTER. The longer side is truncated, as
    torchvision's Resize does."""
    if width <= height:
        return RESIZE_SHORTER, RESIZE_SHORTER * height // width
    return RESIZE_SHORTER * width // height, RESIZE_SHORTER


def crop_offset(extra: int) -> int:
    """Where a window `extra` pixels smaller than the image starts, so that it is centered. A half
    pixel rounds to even, as torchvision's CenterCrop does."""
    half = extra // 2
    if extra % 2 and half % 2:
        half += 1
    return half


def center_crop(bgr: np.ndarray, resize_filter: int) -> np.ndarray:
    """The image resized and cropped to CROP_SIZE x CROP_SIZE, as RGB."""
    height, width = bgr.shape[:2]
    resized_width, resized_height = resized_size(width, height)
    # Shrinking averages areas, closer than OpenCV's bilinear or bicubic to the Pillow filters
    # the models were evaluated with. The model's own filter enlarges.
    shrinks = resized_width < width and resized_height < height
    resized = cv2.resize(
        bgr,
        (resized_width, resized_height),
        interpolation=cv2.INTER_AREA if shrinks else resize_filter,
    )
    top = crop_offset(resized_height - CROP_SIZE)
    left = crop_offset(resized_width - CROP_SIZE)
    window = resized[top : top + CROP_SIZE, left : left + CROP_SIZE]
    return cv2.cvtColor(window, cv2.COLOR_BGR2RGB)
