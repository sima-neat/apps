"""Unit tests for the depth estimator: its shipped config loads, and its own depth view.
tests/cpp/test_unit.cpp runs the same checks in C++.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tests.utils.config_cases import load_example_main, shipped_config

EXAMPLE_DIR = Path(__file__).resolve().parents[2]
COMMON_DIR = EXAMPLE_DIR / "src" / "common"
APPS_ROOT = EXAMPLE_DIR.parents[2]

main_module = load_example_main(EXAMPLE_DIR, "depth_estimator_main")
visualize = main_module.visualize

pytestmark = pytest.mark.unit


def test_shipped_config_loads_and_its_paths_resolve():
    """The shipped config loads, and every path it names resolves from where main reads it."""
    config = shipped_config(COMMON_DIR / "config.yaml")
    # The packaged path reaches prebuilt-apps/models from the config file.
    model_path = (COMMON_DIR / config.string("model.path")).resolve()
    assert model_path.is_relative_to(APPS_ROOT / "models")
    assert (APPS_ROOT / config.string("input.source")).is_dir()
    assert config.string("output.dir")


def test_plane_drops_the_size_1_axes():
    assert visualize.plane(np.zeros((1, 2, 3, 1), dtype=np.float32)).shape == (2, 3)


def test_plane_rejects_a_map_that_is_not_2d():
    with pytest.raises(ValueError, match=r"expected a 2-D map, got shape \[1, 2, 3, 4\]"):
        visualize.plane(np.zeros((1, 2, 3, 4), dtype=np.float32))


def test_scaled_to_8bit_spans_the_maps_own_range():
    scaled = visualize.scaled_to_8bit(np.array([[2.0, 3.0, 4.0]], dtype=np.float32))
    assert scaled.tolist() == [[0, 128, 255]]
    flat = visualize.scaled_to_8bit(np.full((2, 2), 5.0, dtype=np.float32))
    assert not flat.any()


def test_depth_panel_shows_nearer_brighter():
    panel = visualize.depth_panel(np.array([[1.0, 10.0]], dtype=np.float32))
    near, far = panel[0, 0].astype(int).sum(), panel[0, 1].astype(int).sum()
    assert near > far


def test_confidence_panel_is_gray_with_higher_brighter():
    panel = visualize.confidence_panel(np.array([[0.5, 2.0]], dtype=np.float32))
    assert panel.tolist() == [[[0, 0, 0], [255, 255, 255]]]


def test_input_panel_cuts_out_the_center():
    columns = np.array([10, 20, 30, 40, 50, 60], dtype=np.uint8)
    bgr = np.repeat(np.tile(columns, (2, 1))[:, :, None], 3, axis=2)
    panel = visualize.input_panel(bgr, 2, 2)
    assert panel[:, :, 0].tolist() == [[30, 40], [30, 40]]


def test_depth_view_puts_three_panels_the_size_of_the_depth_map_side_by_side():
    bgr = np.zeros((90, 160, 3), dtype=np.uint8)
    depth = np.random.default_rng(0).random((4, 6), dtype=np.float32)
    assert visualize.depth_view(bgr, depth, depth).shape == (4, 18, 3)


def test_depth_view_rejects_a_confidence_map_of_another_size():
    with pytest.raises(ValueError, match="depth is 6 x 4, but confidence is 5 x 4"):
        visualize.depth_view(
            np.zeros((8, 8, 3), dtype=np.uint8),
            np.zeros((4, 6), dtype=np.float32),
            np.zeros((4, 5), dtype=np.float32),
        )
