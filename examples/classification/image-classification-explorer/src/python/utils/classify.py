"""Turn a model's class scores into its top-1 class, and compare the models' classes. Mirrors
utils/classify.h in the C++ implementation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Prediction:
    class_id: int
    label: str
    probability: float


def top_prediction(scores: np.ndarray, labels: list[str]) -> Prediction:
    """The highest-scoring class, with its softmax probability over every class."""
    if scores.size != len(labels):
        raise ValueError(
            f"the model scores {scores.size} classes, but its labels file has {len(labels)}"
        )
    class_id = int(np.argmax(scores))
    # Softmax at the top class: exp(0) over the sum of exp(score - top score).
    probability = 1.0 / float(np.sum(np.exp(scores.astype(np.float64) - scores[class_id])))
    return Prediction(class_id, labels[class_id], probability)


def agreement(predictions: list[Prediction]) -> bool:
    """Whether every model chose the same class. Class IDs, not labels, because two ImageNet
    classes are both called "crane"."""
    return len({prediction.class_id for prediction in predictions}) == 1
