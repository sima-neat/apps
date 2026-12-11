"""E2E tests for detr-object-detector (Python)."""

import re
import subprocess
import sys
from pathlib import Path

import pytest

from tests.utils.config_cases import load_example_main, shipped_config
from tests.utils.output_assertions import (
    assert_saved_frames_are_usable,
    supported_image_files,
)

EXAMPLE_DIR = Path(__file__).resolve().parent.parent.parent
MAIN_PY = EXAMPLE_DIR / "src" / "python" / "main.py"
DETECTION_LINE = re.compile(r"^\[\d+/\d+\] (\S+): (\d+) detections -> ", re.MULTILINE)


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
            {"input": {"source": str(test_images_dir)}, "output": {"dir": str(tmp_output_dir)}}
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

        # Every packaged COCO test image shows at least one object above the threshold.
        counts = {name: int(count) for name, count in DETECTION_LINE.findall(result.stdout)}
        assert sorted(counts) == sorted(path.name for path in images), result.stdout
        empty = [name for name, count in counts.items() if count == 0]
        assert not empty, f"no detections for {empty}\nstdout:\n{result.stdout}"

    def test_photo_larger_than_1080p(
        self,
        e2e_model_path,
        test_images_dir,
        tmp_path,
        tmp_output_dir,
        test_timeout_ms,
        skip_unless_e2e_ready,
        e2e_config_writer,
    ):
        """Neat's default input limit is 1920x1080, so a 12-megapixel photo checks the raised one."""
        import cv2

        images = supported_image_files(test_images_dir)
        skip_unless_e2e_ready(bool(images), f"test_images_dir has no images: {test_images_dir}")
        input_dir = tmp_path / "large"
        input_dir.mkdir()
        photo = cv2.resize(cv2.imread(str(images[0])), (4032, 3024))
        assert cv2.imwrite(str(input_dir / "photo_4032x3024.jpg"), photo)

        config_path = e2e_config_writer(
            {"input": {"source": str(input_dir)}, "output": {"dir": str(tmp_output_dir)}}
        )
        result = subprocess.run(
            [sys.executable, str(MAIN_PY), "--config", str(config_path)],
            capture_output=True,
            text=True,
            timeout=test_timeout_ms / 1000,
            cwd=str(EXAMPLE_DIR),
        )

        assert result.returncode == 0, (
            f"main.py exited with code {result.returncode}\n"
            f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )
        assert_saved_frames_are_usable(tmp_output_dir, 1)
        counts = [int(count) for _, count in DETECTION_LINE.findall(result.stdout)]
        assert len(counts) == 1 and counts[0] > 0, result.stdout


@pytest.mark.e2e
def test_the_model_preprocesses_images_as_detr_was_calibrated(e2e_model_path):
    """Each image is stretched with antialiased bilinear sampling and normalized as ImageNet
    (#893)."""
    import pyneat

    main = load_example_main(EXAMPLE_DIR, "detr_object_detector_main")
    config = shipped_config(EXAMPLE_DIR / "src" / "common" / "config.yaml")
    options = main.model_options(config, 1920, 1080, config.integer("inference.max_detections"))
    resolved = pyneat.Model(str(e2e_model_path), options).resolved_preprocess_plan()
    plan = resolved.effective
    # The resize runs, at the model's input size.
    assert plan.resize.enable == pyneat.AutoFlag.On
    assert (plan.resize.width, plan.resize.height) == (
        resolved.mla_contract.width,
        resolved.mla_contract.height,
    )
    assert plan.resize.mode == pyneat.ResizeMode.Stretch
    assert plan.resize.scaling_type == "BILINEAR_ANTIALIASED"
    assert plan.normalize.enable == pyneat.AutoFlag.On
    assert list(plan.normalize.mean) == pytest.approx([0.485, 0.456, 0.406])
    assert list(plan.normalize.stddev) == pytest.approx([0.229, 0.224, 0.225])
