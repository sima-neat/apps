"""The line sizes of the annotated image, so that boxes and landmarks stay visible from a
640x640 image to a 1920x1080 one.

Mirrors utils/overlay.h in the C++ implementation.
"""

from __future__ import annotations

MIN_THICKNESS = 3
MIN_RADIUS = 4


def line_sizes(width: int, height: int) -> tuple[int, int]:
    """The box thickness and the landmark radius, in pixels: the longer side / 320 and / 240,
    rounded to the nearest integer, and at least 3 and 4. Integer arithmetic, so C++ gets the
    same values: 640x640 gives (3, 4) and 1920x1080 gives (6, 8)."""
    longer = max(width, height)
    return max(MIN_THICKNESS, (longer + 160) // 320), max(MIN_RADIUS, (longer + 120) // 240)
