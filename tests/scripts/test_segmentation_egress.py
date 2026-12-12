"""The Python segments and message budget match the C++ ones in
support/cpp/sima_examples/segmentation_egress.h.

The inputs and expected values are the ones the multi-stream multi-model example's C++ unit test
uses.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

APPS_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(APPS_ROOT / "support" / "python"))

from sima_examples import segmentation_egress

LABELS = ["person", "bicycle", "car"]


def test_mask_rect_maps_the_frame_through_the_letterbox():
    # A 1920x1080 frame fills the 640x640 input at 1/3 scale, with 140 rows of padding above.
    assert segmentation_egress.mask_rect((0, 0, 1920, 1080), 1920, 1080, 160, 160) == (0, 35, 160, 125)
    assert segmentation_egress.mask_rect((960, 540, 1920, 1080), 1920, 1080, 160, 160) == (
        80, 80, 160, 125
    )



def test_segment_outline_follows_the_mask():
    # In a 640x640 frame one mask cell is 4x4 pixels. The object covers cells 20-59 by 40-79,
    # pixels 80-239 by 160-319.
    masks = np.zeros((2, 160, 160), dtype=np.uint8)
    masks[0, 40:80, 20:60] = 255
    boxes = np.array(
        [[64.0, 144.0, 256.0, 336.0, 0.80004, 1.0], [0.0, 0.0, 100.0, 100.0, 0.9, 0.0]],
        dtype=np.float32,
    )
    # The second detection's mask is empty, so it has no outline and is left out.
    [segment] = segmentation_egress.segments(boxes, masks, LABELS, 640, 640)
    outline = segment.pop("mask")
    assert segment == {
        "id": "seg_1",
        "label": "bicycle",
        "confidence": 0.8,
        "bbox": [64, 144, 192, 192],
        "mask_format": "polygon",
    }
    # The resize rounds the square's corners, so the outline has four corners, each within a
    # pixel of the square's, and spans the square exactly.
    assert len(outline) == 4
    xs = [x for x, _ in outline]
    ys = [y for _, y in outline]
    assert (min(xs), max(xs), min(ys), max(ys)) == (80, 239, 160, 319)



def test_data_json_leaves_out_the_lowest_confidence_entries():
    # Two entries fit the 32768-byte budget, three do not.
    entries = [
        {"id": "a", "confidence": 0.5, "pad": "x" * 15000},
        {"id": "b", "confidence": 0.9, "pad": "x" * 15000},
        {"id": "c", "confidence": 0.7, "pad": "x" * 15000},
    ]
    data, left_out = segmentation_egress.data_json("objects", entries)
    assert left_out == 1
    assert [entry["id"] for entry in json.loads(data)["objects"]] == ["b", "c"]
    assert segmentation_egress.data_json("poses", []) == ('{"poses":[]}', 0)


def test_a_decode_with_fewer_masks_than_boxes_fails():
    boxes = np.zeros((2, 6), dtype=np.float32)
    with pytest.raises(RuntimeError) as error:
        segmentation_egress.segments(boxes, np.zeros((1, 160, 160), np.uint8), LABELS, 640, 640)
    assert str(error.value) == "segmentation decode returned 2 boxes but 1 masks"


def test_decoded_segments_read_the_decode_result():
    # A 1280x720 frame fills the 160x160 grid at 1/8 scale, with 35 rows of padding above. The
    # object covers cells 40-79 by 60-99, pixels 320-639 by 200-519.
    masks = np.zeros((1, 160, 160), dtype=np.uint8)
    masks[0, 60:100, 40:80] = 255
    boxes = np.array([[300.0, 180.0, 660.0, 540.0, 0.8, 2.0]], dtype=np.float32)

    def tensor(values):
        return SimpleNamespace(to_numpy=lambda: values)

    decoded = SimpleNamespace(boxes=tensor(boxes), masks=tensor(masks))
    [segment] = segmentation_egress.decoded_segments(decoded, LABELS, 1280, 720)
    assert segment["label"] == "car"
    assert segment["bbox"] == [300, 180, 360, 360]
    xs = [x for x, _ in segment["mask"]]
    ys = [y for _, y in segment["mask"]]
    # Upscaled 8 times, the mask crosses half scale 3 pixels inside the object's cells.
    assert (min(xs), max(xs), min(ys), max(ys)) == (323, 636, 203, 516)
