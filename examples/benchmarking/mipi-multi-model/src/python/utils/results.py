"""The printed result lines of the models whose results do not go to Insight.

Mirrors src/cpp/utils/results.h, so both implementations print the same lines.
"""

from __future__ import annotations

import numpy as np


def classification_line(values: np.ndarray) -> str:
    """The highest-scoring class of a classification output, and its score."""
    scores = np.asarray(values).reshape(-1)
    class_id = int(np.argmax(scores))
    return f"class_id={class_id} score={scores[class_id]:.3f}"


def depth_line(values: np.ndarray) -> str:
    """The smallest and largest values of a depth map."""
    return f"depth min={np.min(values):.3f} max={np.max(values):.3f}"
