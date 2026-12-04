"""E2E tests for ssd-mobilenet-object-detector (Python)."""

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
DETECTION_LINE = re.compile(r"^\[\d+/\d+\] (.+?) -> .+? \((\d+) detections\)$", re.MULTILINE)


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
            [sys.executable, str(MAIN_PY), "--config", str(config_path)],
            capture_output=True,
            text=True,
            timeout=test_timeout_ms / 1000,
            cwd=str(EXAMPLE_DIR),
            check=False,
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


@pytest.mark.e2e
def test_the_model_preprocesses_images_as_ssd_was_trained(e2e_model_path):
    """Each image is stretched with the bilinear sampler to RGB in [-1, 1] (#893)."""
    import pyneat

    main = load_example_main(EXAMPLE_DIR, "ssd_mobilenet_object_detector_main")
    config = main.Config.load(EXAMPLE_DIR / "src" / "common" / "config.yaml")
    labels = main.load_labels(EXAMPLE_DIR.parents[2] / config.string("model.labels"))
    options = main.model_options(config, len(labels), config.integer("inference.max_detections"))
    resolved = pyneat.Model(str(e2e_model_path), options).resolved_preprocess_plan()
    plan = resolved.effective
    # The resize runs, at the model's input size.
    assert plan.resize.enable == pyneat.AutoFlag.On
    assert (plan.resize.width, plan.resize.height) == (
        resolved.mla_contract.width,
        resolved.mla_contract.height,
    )
    assert plan.resize.mode == pyneat.ResizeMode.Stretch
    assert plan.resize.interpolation == pyneat.ResizeInterpolation.Bilinear
    assert plan.color_convert.output_format == pyneat.PreprocessColorFormat.RGB
    assert plan.normalize.enable == pyneat.AutoFlag.On
    assert list(plan.normalize.mean) == pytest.approx([0.5, 0.5, 0.5])
    assert list(plan.normalize.stddev) == pytest.approx([0.5, 0.5, 0.5])
