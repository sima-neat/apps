"""Unit tests for face-detector (Python). tests/cpp/test_unit.cpp runs the same RetinaFace
decode checks in C++."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tests.utils.config_cases import load_example_main

EXAMPLE_DIR = Path(__file__).resolve().parent.parent.parent
MAIN_PY = EXAMPLE_DIR / "src" / "python" / "main.py"

main_module = load_example_main(EXAMPLE_DIR, "face_detector_main")
retinaface = main_module.retinaface


@pytest.mark.unit
class TestArgParsing:
    """Validate CLI argument parsing for the RetinaFace example."""

    def test_help(self):
        """--help should describe the config-driven CLI."""
        r = subprocess.run(
            [sys.executable, str(MAIN_PY), "--help"],
            capture_output=True,
            text=True,
            timeout=20,
        )
        assert r.returncode == 0
        assert "--config" in r.stdout

    def test_bad_config_path(self):
        """Missing config path should fail."""
        r = subprocess.run(
            [sys.executable, str(MAIN_PY), "--config", "/nonexistent/retinaface-config.yaml"],
            capture_output=True,
            text=True,
            timeout=20,
        )
        assert r.returncode != 0

    def test_unknown_flag(self):
        """An unrecognized flag should cause argparse to exit with code 2."""
        r = subprocess.run(
            [sys.executable, str(MAIN_PY), "--bogus"],
            capture_output=True,
            text=True,
            timeout=20,
        )
        assert r.returncode == 2
        assert "unrecognized" in r.stderr.lower() or "error" in r.stderr.lower()


@pytest.mark.unit
class TestRetinaFaceDecode:
    """The priors, the box and landmark decode, and NMS of a 640x640 RetinaFace input."""

    priors = retinaface.prior_boxes(640, 640)

    def test_priors_cover_three_levels_of_two_anchors(self):
        # (80 * 80 + 40 * 40 + 20 * 20) cells, two anchors each.
        assert self.priors.shape == (16800, 4)

    def test_first_priors_are_the_two_anchors_of_the_first_cell(self):
        np.testing.assert_allclose(self.priors[0], [0.00625, 0.00625, 0.025, 0.025], rtol=1e-6)
        np.testing.assert_allclose(self.priors[1], [0.00625, 0.00625, 0.05, 0.05], rtol=1e-6)

    @pytest.mark.parametrize(
        ("index", "expected"),
        [
            (12799, [0.99375, 0.99375, 0.05, 0.05]),  # Last anchor of the 80x80 level.
            (12800, [0.0125, 0.0125, 0.1, 0.1]),  # First anchor of the 40x40 level.
            (15999, [0.9875, 0.9875, 0.2, 0.2]),  # Last anchor of the 40x40 level.
            (16000, [0.025, 0.025, 0.4, 0.4]),  # First anchor of the 20x20 level.
        ],
    )
    def test_levels_start_at_12800_and_16000(self, index, expected):
        np.testing.assert_allclose(self.priors[index], expected, rtol=1e-6)

    def test_zero_offsets_decode_to_the_prior_itself(self):
        boxes = retinaface.decode(
            np.zeros((16800, 4), dtype=np.float32), self.priors, retinaface.CFG_MNET["variance"]
        )
        centers, sizes = self.priors[:, :2], self.priors[:, 2:]
        np.testing.assert_allclose(
            boxes, np.hstack([centers - sizes / 2, centers + sizes / 2]), atol=1e-6
        )
        np.testing.assert_allclose(boxes[0], [-0.00625, -0.00625, 0.01875, 0.01875], atol=1e-6)

    def test_zero_landmark_offsets_decode_to_the_prior_center(self):
        landmarks = retinaface.decode_landm(
            np.zeros((16800, 10), dtype=np.float32), self.priors, retinaface.CFG_MNET["variance"]
        )
        np.testing.assert_array_equal(landmarks, np.tile(self.priors[:, :2], 5))

    @staticmethod
    def kept(boxes, scores, top_k=5000, keep_top_k=750) -> list[int]:
        return retinaface.kept_faces(
            np.array(boxes, dtype=np.float32),
            np.array(scores, dtype=np.float32),
            nms_iou=0.4,
            top_k=top_k,
            keep_top_k=keep_top_k,
        ).tolist()

    def test_nms_keeps_two_touching_faces(self):
        """Two 32-pixel faces side by side on the 640 input touch but do not overlap."""
        boxes = [[0.30, 0.30, 0.35, 0.35], [0.35, 0.30, 0.40, 0.35]]
        assert self.kept(boxes, [0.9, 0.8]) == [0, 1]

    def test_nms_drops_the_weaker_of_two_overlapping_faces(self):
        """0.01 (6.4 pixels of 640) apart, the faces overlap by 0.002 / 0.003 = 2/3 of their
        union, above the 0.4 the config ships."""
        boxes = [[0.30, 0.30, 0.35, 0.35], [0.31, 0.30, 0.36, 0.35]]
        assert self.kept(boxes, [0.9, 0.8]) == [0]

    def test_kept_faces_come_best_first_within_top_k_and_keep_top_k(self):
        boxes = [[0.1, 0.1, 0.2, 0.2], [0.3, 0.3, 0.4, 0.4], [0.5, 0.5, 0.6, 0.6]]
        scores = [0.5, 0.9, 0.7]
        assert self.kept(boxes, scores) == [1, 2, 0]
        assert self.kept(boxes, scores, top_k=2) == [1, 2]
        assert self.kept(boxes, scores, keep_top_k=1) == [1]
