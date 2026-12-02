"""SCRFD face detection on the host: the letterbox of a photo and the decode of the model's outputs.

Mirrors utils/scrfd.h in the C++ implementation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

# Core gap: Neat Core 0.6.2 has no BoxDecodeType for SCRFD, so the host decodes its raw outputs.
# scrfd_2.5g_bnkps: a 640x640 input, three strides, and two anchors per cell.
INPUT_SIZE = 640
STRIDES = (8, 16, 32)
ANCHORS_PER_CELL = 2
# Overlap at which non-maximum suppression drops the weaker face, as InsightFace's SCRFD uses.
NMS_IOU = 0.4


@dataclass
class Face:
    """A face in frame pixels with five landmarks (eyes, nose tip, mouth corners) and the gallery
    index of the person it matches, or -1."""

    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    landmarks: np.ndarray
    class_id: int = -1


@dataclass(frozen=True)
class Letterbox:
    """Where a frame lands in the model input: scaled to `width` x `height` pixels at
    `pad_left`, `pad_top`. Frame pixels times `scale_x` and `scale_y` are model-input pixels."""

    width: int
    height: int
    pad_left: int
    pad_top: int
    scale_x: float
    scale_y: float


def letterbox(width: int, height: int) -> Letterbox:
    """The letterbox of a `width` x `height` frame, centered as Neat Core 0.6.2 places it: the
    long side fills the input, and the short side rounds up in float32."""
    if height < width:
        fit = (INPUT_SIZE, math.ceil(np.float32(height * INPUT_SIZE) / np.float32(width)))
    else:
        fit = (math.ceil(np.float32(width * INPUT_SIZE) / np.float32(height)), INPUT_SIZE)
    pads = ((INPUT_SIZE - fit[0]) // 2, (INPUT_SIZE - fit[1]) // 2)
    return Letterbox(*fit, *pads, fit[0] / width, fit[1] / height)


def photo_input(bgr: np.ndarray) -> tuple[np.ndarray, Letterbox]:
    """A BGR photo as the model input, preprocessed as the graph's frames are: letterboxed with
    black bars, RGB, float32 in [0, 1]."""
    fit = letterbox(bgr.shape[1], bgr.shape[0])
    canvas = np.zeros((INPUT_SIZE, INPUT_SIZE, 3), dtype=np.float32)
    scaled = cv2.resize(bgr, (fit.width, fit.height), interpolation=cv2.INTER_LINEAR)
    canvas[fit.pad_top : fit.pad_top + fit.height, fit.pad_left : fit.pad_left + fit.width] = (
        cv2.cvtColor(scaled, cv2.COLOR_BGR2RGB) / np.float32(255.0)
    )
    return canvas, fit


def overlap(a: Face, b: Face) -> float:
    """Intersection over union of two faces' boxes."""
    width = max(0.0, min(a.x2, b.x2) - max(a.x1, b.x1))
    height = max(0.0, min(a.y2, b.y2) - max(a.y1, b.y1))
    intersection = width * height
    union = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - intersection
    return intersection / union if union > 0.0 else 0.0


def decode(
    outputs: list[np.ndarray], fit: Letterbox, min_score: float, max_faces: int
) -> list[Face]:
    """The faces in SCRFD's nine outputs, best first: the score logits, the boxes, and the
    landmarks at strides 8, 16, and 32. Boxes and landmarks come back in frame pixels."""
    if len(outputs) != 9:
        raise RuntimeError(f"expected 9 SCRFD outputs, got {len(outputs)}")
    # sigmoid(logit) >= t is logit >= log(t / (1 - t)), so most anchors skip the exponential.
    min_logit = np.log(np.float32(min_score) / np.float32(1.0 - min_score))
    padding = np.array([fit.pad_left, fit.pad_top], dtype=np.float32)
    scale = np.array([fit.scale_x, fit.scale_y], dtype=np.float32)
    candidates = []
    for index, stride in enumerate(STRIDES):
        logits = np.asarray(outputs[index], dtype=np.float32).reshape(-1)
        anchors = (INPUT_SIZE // stride) ** 2 * ANCHORS_PER_CELL
        sizes = (logits.size, outputs[3 + index].size, outputs[6 + index].size)
        if sizes != (anchors, anchors * 4, anchors * 10):
            raise RuntimeError(f"unexpected SCRFD output sizes at stride {stride}")
        keep = np.flatnonzero(logits >= min_logit)
        # Both anchors of a cell take its top-left corner as their center.
        rows, columns = np.divmod(keep // ANCHORS_PER_CELL, INPUT_SIZE // stride)
        centers = np.stack([columns, rows], axis=1).astype(np.float32) * stride
        # Boxes and landmarks are distances from the anchor center, in strides.
        sides = np.asarray(outputs[3 + index], dtype=np.float32).reshape(-1, 4)[keep] * stride
        points = np.asarray(outputs[6 + index], dtype=np.float32).reshape(-1, 5, 2)[keep] * stride
        corners = np.hstack([centers - sides[:, :2], centers + sides[:, 2:]])
        boxes = (corners - np.tile(padding, 2)) / np.tile(scale, 2)
        landmarks = (centers[:, None, :] + points - padding) / scale
        scores = 1.0 / (1.0 + np.exp(-logits[keep]))
        candidates += [
            Face(*map(float, box), float(score), points_xy)
            for box, score, points_xy in zip(boxes, scores, landmarks)
        ]

    faces: list[Face] = []
    for candidate in sorted(candidates, key=lambda face: face.score, reverse=True):
        if len(faces) == max_faces:
            break
        if all(overlap(candidate, face) <= NMS_IOU for face in faces):
            faces.append(candidate)
    return faces
