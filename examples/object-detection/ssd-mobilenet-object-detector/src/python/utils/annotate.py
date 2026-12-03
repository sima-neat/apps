"""The annotated images' file names. Mirrors src/cpp/utils/annotate.h."""

from __future__ import annotations

from pathlib import Path

from sima_examples import image_folder


def output_name(image_path: Path) -> str:
    """The annotated PNG's file name. It keeps the source extension, so frame.jpg and frame.png
    do not write the same file."""
    return image_folder.output_name(image_path, f"_{image_path.suffix[1:]}")
