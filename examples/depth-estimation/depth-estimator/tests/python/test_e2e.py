"""E2E tests for depth-estimator (Python). tests/cpp/test_e2e.cpp runs the same cases with the
C++ binary. Each case runs once per model its scope selects: the 280 x 504 package, and the
378 x 504 package too when SIMANEAT_APPS_TEST_MODEL_VARIANTS=1."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import cv2
import pytest

from tests.utils.config_cases import load_example_main
from tests.utils.output_assertions import assert_saved_frames_are_usable, supported_image_files

EXAMPLE_DIR = Path(__file__).resolve().parents[2]
APPS_ROOT = EXAMPLE_DIR.parents[2]
MAIN_PY = EXAMPLE_DIR / "src" / "python" / "main.py"
# Each supported package and its depth map's height and width.
DEPTH_MAP_SIZES = {
    "depth_anything_3_small_1view_280x504_w8a16_mpk.tar.gz": (280, 504),
    "depth_anything_3_small_1view_378x504_w8a16_mpk.tar.gz": (378, 504),
}
SUMMARY_LINE = re.compile(r"^\[\d+/\d+\] (\S+) -> \S+\.png$", re.MULTILINE)


@pytest.mark.e2e
def test_full_pipeline(
    e2e_model_path,
    test_images_dir,
    tmp_output_dir,
    test_timeout_ms,
    skip_unless_e2e_ready,
    e2e_config_writer,
):
    images = supported_image_files(test_images_dir) if test_images_dir.is_dir() else []
    skip_unless_e2e_ready(bool(images), f"test_images_dir has no images to process: {test_images_dir}")
    assert e2e_model_path.name in DEPTH_MAP_SIZES, f"no depth map size for {e2e_model_path.name}"

    config_path = e2e_config_writer(
        {
            "model": {"path": str(e2e_model_path)},
            "input": {"source": str(test_images_dir)},
            "output": {"dir": str(tmp_output_dir)},
        }
    )
    result = subprocess.run(
        [sys.executable, str(MAIN_PY), "--config", str(config_path)],
        capture_output=True,
        text=True,
        timeout=test_timeout_ms / 1000,
        cwd=str(APPS_ROOT),
    )
    assert result.returncode == 0, (
        f"main.py exited with code {result.returncode}\n"
        f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )
    assert SUMMARY_LINE.findall(result.stdout) == [image.name for image in images], result.stdout

    assert_saved_frames_are_usable(tmp_output_dir, len(images))
    # Image, depth, and confidence, each the size of the model's depth map.
    height, width = DEPTH_MAP_SIZES[e2e_model_path.name]
    for image in images:
        view = cv2.imread(str(tmp_output_dir / f"{image.stem}.png"))
        assert view is not None and view.shape == (height, 3 * width, 3), image.name


@pytest.mark.e2e
def test_the_model_preprocesses_images_as_depth_anything_expects(e2e_model_path):
    """Each image is scaled with antialiased bilinear sampling to cover the model input, its
    center cut out, and normalized as ImageNet."""
    import pyneat

    main = load_example_main(EXAMPLE_DIR, "depth_estimator_main")
    resolved = pyneat.Model(str(e2e_model_path), main.model_options()).resolved_preprocess_plan()
    plan = resolved.effective
    # The model's input is the size its package name states, height x width.
    assert (resolved.mla_contract.height, resolved.mla_contract.width) == DEPTH_MAP_SIZES[
        e2e_model_path.name
    ]
    # The resize runs, at the model's input size.
    assert plan.resize.enable == pyneat.AutoFlag.On
    assert (plan.resize.width, plan.resize.height) == (
        resolved.mla_contract.width,
        resolved.mla_contract.height,
    )
    assert plan.resize.mode == pyneat.ResizeMode.Crop
    assert plan.resize.scaling_type == "BILINEAR_ANTIALIASED"
    assert plan.normalize.enable == pyneat.AutoFlag.On
    assert list(plan.normalize.mean) == pytest.approx([0.485, 0.456, 0.406])
    assert list(plan.normalize.stddev) == pytest.approx([0.229, 0.224, 0.225])
