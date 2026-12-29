"""E2E tests for face-detector (Python)."""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from tests.utils.config_cases import load_example_main
from tests.utils.output_assertions import (
    assert_saved_frames_are_usable,
    supported_image_files,
)

EXAMPLE_DIR = Path(__file__).resolve().parent.parent.parent
MAIN_PY = EXAMPLE_DIR / "src" / "python" / "main.py"
PACKAGED_FACES = EXAMPLE_DIR.parents[2] / "assets" / "datasets" / "faces"


@pytest.fixture
def test_images_dir() -> Path:
    """The packaged faces, unless SIMANEAT_APPS_TEST_INPUT_DIR names another folder."""
    raw = os.environ.get("SIMANEAT_APPS_TEST_INPUT_DIR", "").strip()
    return Path(raw) if raw else PACKAGED_FACES


def images_without_faces(stdout: str, images: list[Path]) -> list[str]:
    """The images the run reported no face in, or did not report at all."""
    counts = dict(re.findall(r"^\[\d+/\d+\] (.+): (\d+) detections -> ", stdout, re.MULTILINE))
    return [image.name for image in images if int(counts.get(image.name, 0)) == 0]


@pytest.mark.e2e
class TestE2E:
    def test_full_pipeline(
        self,
        e2e_model_path,
        test_images_dir,
        tmp_output_dir,
        test_timeout_ms,
        skip_unless_e2e_ready,
        e2e_config_writer,
    ):
        skip_unless_e2e_ready(
            test_images_dir.exists() and bool(supported_image_files(test_images_dir)),
            f"test_images_dir has no images to process: {test_images_dir}",
        )

        config_path = e2e_config_writer(
            {
                "input": {"source": str(test_images_dir)},
                "output": {"dir": str(tmp_output_dir)},
            }
        )

        result = subprocess.run(
            [
                sys.executable,
                str(MAIN_PY),
                "--config",
                str(config_path),
            ],
            capture_output=True,
            text=True,
            timeout=test_timeout_ms / 1000,
            cwd=str(EXAMPLE_DIR),
        )

        assert result.returncode == 0, (
            f"main.py exited with code {result.returncode}\n"
            f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )

        images = supported_image_files(test_images_dir)
        assert_saved_frames_are_usable(tmp_output_dir, len(images))
        # Every packaged image shows a face. A folder of the user's own may not.
        if test_images_dir.resolve() == PACKAGED_FACES.resolve():
            assert images_without_faces(result.stdout, images) == [], result.stdout


@pytest.mark.e2e
def test_the_model_preprocesses_images_as_retinaface_expects(e2e_model_path):
    """Each image gets gray bars on the centered letterbox retinaface.to_frame reverses, stays
    BGR, and loses RetinaFace's BGR mean in pixel values."""
    import pyneat

    main = load_example_main(EXAMPLE_DIR, "face_detector_main")
    step = main.quantization_step(e2e_model_path)
    # The shipped RetinaFace package quantizes its input with the scale 255 / 274.
    assert step == pytest.approx(274 / 255)
    resolved = pyneat.Model(
        str(e2e_model_path), main.model_options(step, (3840, 2160))
    ).resolved_preprocess_plan()
    plan = resolved.effective
    # The resize runs, at the model's input size.
    assert plan.resize.enable == pyneat.AutoFlag.On
    assert (plan.resize.width, plan.resize.height) == (
        resolved.mla_contract.width,
        resolved.mla_contract.height,
    )
    # retinaface.to_frame reverses this letterbox with the shared sima_examples letterbox.
    assert plan.resize.mode == pyneat.ResizeMode.Letterbox
    assert plan.resize.placement == pyneat.LetterboxPlacement.Center
    assert plan.resize.pad_value == main.PAD_VALUE
    # RetinaFace takes BGR, as the host fed it before Neat preprocessed the image.
    assert plan.color_convert.output_format == pyneat.PreprocessColorFormat.BGR
    # Fixed source arithmetic needs an FP32 sampler.
    assert plan.resize.interpolation == pyneat.ResizeInterpolation.BilinearAntialiased
    assert plan.normalize.enable == pyneat.AutoFlag.On
    # Neat's normalize mean is always in RGB order, even for BGR output (see model_options),
    # so the mean is RetinaFace's (104, 117, 123) reversed.
    assert list(plan.normalize.mean) == pytest.approx([123, 117, 104])
    assert list(plan.normalize.stddev) == pytest.approx([1, 1, 1])
