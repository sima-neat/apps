"""Unit tests for face-detector (Python). tests/cpp/test_unit.cpp runs the same RetinaFace
decode and to_frame checks in C++.

The shipped config test reads the config with the shared Config, and the decode tests load
utils/retinaface.py alone, so they need PyYAML and numpy but no pyneat. The CLI and
model_options tests run main.py, which needs pyneat and OpenCV.
"""
import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tests.utils.config_cases import load_example_main

EXAMPLE_DIR = Path(__file__).resolve().parent.parent.parent
MAIN_PY = EXAMPLE_DIR / "src" / "python" / "main.py"
COMMON_DIR = EXAMPLE_DIR / "src" / "common"
APPS_ROOT = EXAMPLE_DIR.parents[2]

sys.path.insert(0, str(APPS_ROOT / "support" / "python"))
from sima_examples.config import Config  # noqa: E402
from sima_examples.letterbox import letterbox  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "face_detector_retinaface", EXAMPLE_DIR / "src" / "python" / "utils" / "retinaface.py"
)
retinaface = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(retinaface)


@pytest.mark.unit
def test_shipped_config_loads_and_its_values_are_usable():
    """The checks the application leaves to its config: every path it names resolves from where
    main reads it, and the decode settings are in range."""
    config = Config.load(COMMON_DIR / "config.yaml")
    # The packaged path reaches prebuilt-apps/models from the config file.
    model_path = (COMMON_DIR / config.string("model.path")).resolve()
    assert model_path.is_relative_to(APPS_ROOT / "models")
    assert (APPS_ROOT / config.string("input.source")).is_dir()
    assert config.string("output.dir")
    assert 0.0 <= config.number("inference.min_score") <= 1.0
    assert 0.0 <= config.number("inference.nms_iou") <= 1.0
    assert config.integer("inference.max_detections") >= 1
    assert config.integer("inference.input_max_width") > 0
    assert config.integer("inference.input_max_height") > 0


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
    def kept(boxes, scores, top_k=5000, max_detections=750) -> list[int]:
        return retinaface.kept_faces(
            np.array(boxes, dtype=np.float32),
            np.array(scores, dtype=np.float32),
            nms_iou=0.4,
            top_k=top_k,
            max_detections=max_detections,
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

    def test_kept_faces_come_best_first_within_top_k_and_max_detections(self):
        boxes = [[0.1, 0.1, 0.2, 0.2], [0.3, 0.3, 0.4, 0.4], [0.5, 0.5, 0.6, 0.6]]
        scores = [0.5, 0.9, 0.7]
        assert self.kept(boxes, scores) == [1, 2, 0]
        assert self.kept(boxes, scores, top_k=2) == [1, 2]
        assert self.kept(boxes, scores, max_detections=1) == [1]


@pytest.mark.unit
class TestToFrame:
    """A face normalized to the 640x640 input comes back in image pixels through Neat's
    letterbox."""

    @staticmethod
    def frame(box, landmarks, width, height):
        return retinaface.to_frame(
            np.array([box], dtype=np.float32),
            np.array([landmarks], dtype=np.float32),
            letterbox(width, height, 640, 640),
        )

    def test_the_letterboxed_image_spans_a_wide_frame(self):
        """A 1920x1080 frame fills 640x360 of the input, 140 rows below the top."""
        boxes, _ = self.frame([0, 140 / 640, 1, 500 / 640], [0.5] * 10, 1920, 1080)
        np.testing.assert_allclose(boxes, [[0, 0, 1920, 1080]], atol=1e-3)

    def test_the_letterboxed_image_spans_a_tall_frame(self):
        """A 563x1000 frame fills 361x640 of the input, 139 columns from the left."""
        boxes, _ = self.frame([139 / 640, 0, 500 / 640, 1], [0.5] * 10, 563, 1000)
        np.testing.assert_allclose(boxes, [[0, 0, 563, 1000]], atol=1e-3)

    def test_landmarks_move_as_the_box_corners_do(self):
        box = [0.25, 0.3, 0.5, 0.6]
        boxes, landmarks = self.frame(box, box * 2 + box[:2], 1000, 563)
        np.testing.assert_allclose(landmarks[0, :4], boxes[0], rtol=1e-6)
        np.testing.assert_allclose(landmarks[0, 4:8], boxes[0], rtol=1e-6)
        np.testing.assert_allclose(landmarks[0, 8:], boxes[0, :2], rtol=1e-6)


@pytest.mark.unit
def test_model_options_letterbox_and_subtract_the_bgr_mean():
    """Neat preprocesses the image as RetinaFace was trained: BGR, a centered letterbox with gray
    bars, and pixel - (104, 117, 123) in fixed source arithmetic, with the mean reversed because
    Neat's normalize mean is always in RGB order. Loads main.py, so it needs pyneat."""
    main_module = load_example_main(EXAMPLE_DIR, "face_detector_main")
    pyneat = main_module.pyneat
    # The step of the shipped RetinaFace package, whose input scale is 255 / 274.
    step = 274 / 255
    preprocess = main_module.model_options(step, (3840, 2160)).preprocess
    assert preprocess.kind == pyneat.InputKind.Image
    assert (preprocess.input_max_width, preprocess.input_max_height) == (3840, 2160)
    assert preprocess.color_convert.input_format == pyneat.PreprocessColorFormat.BGR
    assert preprocess.color_convert.output_format == pyneat.PreprocessColorFormat.BGR
    assert preprocess.resize.mode == pyneat.ResizeMode.Letterbox
    assert preprocess.resize.placement == pyneat.LetterboxPlacement.Center
    assert preprocess.resize.pad_value == 114
    assert preprocess.resize.enable == pyneat.AutoFlag.On
    assert preprocess.resize.interpolation == pyneat.ResizeInterpolation.BilinearAntialiased
    assert preprocess.rescale_factor == 1.0
    assert preprocess.quantization_step == pytest.approx(step)
    assert preprocess.floating_conversion == pyneat.PreprocFloatingConversion.Legacy
    assert list(preprocess.normalize.mean) == pytest.approx([123, 117, 104])
    assert list(preprocess.normalize.stddev) == pytest.approx([1, 1, 1])
    assert preprocess.normalize.has_explicit_stats


@pytest.mark.unit
def test_size_problem_names_an_image_larger_than_the_limit_on_either_axis():
    """An image wider or taller than inference.input_max_width x inference.input_max_height is
    reported, and one within it is not. Loads main.py, so it needs pyneat."""
    main_module = load_example_main(EXAMPLE_DIR, "face_detector_main")
    assert main_module.size_problem(3840, 2160, (3840, 2160)) == ""
    assert main_module.size_problem(1080, 1920, (3840, 2160)) == ""
    assert main_module.size_problem(4032, 3024, (3840, 2160)) == (
        "4032x3024 is larger than inference.input_max_width x inference.input_max_height "
        "(3840x2160)"
    )
    assert main_module.size_problem(640, 481, (640, 480))
