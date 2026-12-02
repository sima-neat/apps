"""Face recognition on the host: the ArcFace alignment, the gallery of known people, and matching.

Mirrors utils/recognition.h in the C++ implementation.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from sima_examples.image_folder import image_paths, read_image

ARCFACE_SIZE = 112
# Where ArcFace expects the five landmarks in its 112x112 input, from InsightFace: left eye,
# right eye, nose tip, left mouth corner, right mouth corner.
ARCFACE_TEMPLATE = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ]
)


@dataclass(frozen=True)
class Gallery:
    """The known people: row i of `embeddings` is the unit-length mean embedding of `names[i]`."""

    names: list[str]
    embeddings: np.ndarray


def unit(vector: np.ndarray) -> np.ndarray:
    return vector / max(float(np.linalg.norm(vector)), 1e-12)


def similarity_transform(landmarks: np.ndarray) -> np.ndarray:
    """The least-squares rotation, uniform scale, and shift that moves `landmarks` onto
    ARCFACE_TEMPLATE, as a 2x3 matrix: x' = a*x - b*y + c and y' = b*x + a*y + d."""
    source = np.asarray(landmarks, dtype=np.float64)
    source_mean, target_mean = source.mean(axis=0), ARCFACE_TEMPLATE.mean(axis=0)
    x, y = (source - source_mean).T
    u, v = (ARCFACE_TEMPLATE - target_mean).T
    spread = float(np.sum(x * x + y * y))
    if spread <= 0.0:
        raise RuntimeError("face landmarks are all at one point")
    a = float(np.sum(x * u + y * v)) / spread
    b = float(np.sum(x * v - y * u)) / spread
    c = target_mean[0] - a * source_mean[0] + b * source_mean[1]
    d = target_mean[1] - b * source_mean[0] - a * source_mean[1]
    return np.array([[a, -b, c], [b, a, d]])


def aligned_face(bgr: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
    """ArcFace's input for one face: the 112x112 crop that puts its landmarks where ArcFace
    expects them, RGB, float32 in [-1, 1]."""
    crop = cv2.warpAffine(
        bgr,
        similarity_transform(landmarks),
        (ARCFACE_SIZE, ARCFACE_SIZE),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT,
    )
    return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 127.5 - 1.0


def load_gallery(folder: Path, embed_photo: Callable[[np.ndarray], np.ndarray | None]) -> Gallery:
    """One person per subfolder of `folder`, named after it: the mean embedding of their photos.

    `embed_photo` returns the embedding of a photo's best face, or None when it finds no face. A
    photo without a face is skipped with a warning, and a person without one is left out.
    """
    if not folder.is_dir():
        raise RuntimeError(f"app.gallery_dir is not a folder: {folder}")
    names, embeddings = [], []
    for person in sorted(path for path in folder.iterdir() if path.is_dir()):
        found = []
        for photo in image_paths(person):
            embedding = embed_photo(read_image(photo))
            if embedding is None:
                print(f"[warn] no face in {photo}; skipped", file=sys.stderr)
            else:
                found.append(embedding)
        if found:
            names.append(person.name)
            embeddings.append(unit(np.mean(found, axis=0)))
    if not names:
        raise RuntimeError(f"app.gallery_dir: no face found in a person folder of {folder}")
    return Gallery(names, np.stack(embeddings))


def match(embedding: np.ndarray, gallery: Gallery, threshold: float, margin: float) -> int:
    """The gallery index of the person `embedding` shows, or -1. The best cosine similarity must
    reach `threshold` and lead the second best by `margin`, so a near tie names nobody."""
    similarities = gallery.embeddings @ unit(embedding)
    ranked = np.sort(similarities)[::-1]
    runner_up = ranked[1] if len(ranked) > 1 else -1.0
    if ranked[0] < threshold or ranked[0] - runner_up < margin:
        return -1
    return int(np.argmax(similarities))
