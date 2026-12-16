"""Check that the model can take an image of a given size. Mirrors utils/images.h in C++."""

from __future__ import annotations


def size_problem(width: int, height: int, max_size: tuple[int, int]) -> str:
    """Why the model cannot take an image of this size, or "" when it can."""
    if width > max_size[0] or height > max_size[1]:
        return (
            f"{width}x{height} is larger than inference.input_max_width x "
            f"inference.input_max_height ({max_size[0]}x{max_size[1]})"
        )
    return ""
