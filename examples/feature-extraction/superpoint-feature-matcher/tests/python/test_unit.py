"""Unit tests: the shipped config, LightGlue's encoding and matches, and the composed frame. They
import only utils/, so they need no pyneat."""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from tests.utils.config_cases import shipped_config

EXAMPLE_DIR = Path(__file__).resolve().parents[2]
COMMON_DIR = EXAMPLE_DIR / "src" / "common"

sys.path.insert(0, str(EXAMPLE_DIR / "src" / "python"))
from utils import lightglue, nv12_compose

pytestmark = pytest.mark.unit

# positional_encoder.projector.weight in the lightglue_sima recipe of sima-neat/models,
# models/lightglue_sima/scripts/calibration.py. Copied, because neither bundle ships that file.
RECIPE_PROJECTION = [
    (0.08318950235843658, 0.6774044632911682),
    (0.2920153737068176, -1.3349378108978271),
    (-0.17980918288230896, 0.3783778250217438),
    (-1.7823086977005005, 0.07210353016853333),
    (4.744513988494873, 0.04180072993040085),
    (-0.6157473921775818, -0.5543196201324463),
    (0.5716578364372253, -0.7401420474052429),
    (0.9733695387840271, 0.8295098543167114),
    (-0.2004658728837967, 0.27083060145378113),
    (1.287962794303894, -1.4621189832687378),
    (-0.19961653649806976, 2.511103630065918),
    (-1.2951748371124268, -1.531430959701538),
    (-0.019307244569063187, -0.262973815202713),
    (-0.5902109146118164, -3.9794089794158936),
    (0.4916444718837738, -0.07793774455785751),
    (-2.10978627204895, -1.044113278388977),
    (-0.7042346000671387, 1.3306858539581299),
    (0.2637191712856293, -0.06063549965620041),
    (0.08325491845607758, -0.4559934139251709),
    (-1.1780943870544434, -1.8275517225265503),
    (-0.24958890676498413, -0.008069454692304134),
    (-2.4558589458465576, 3.657297372817993),
    (-1.3794723749160767, 0.7489506602287292),
    (0.3159292936325073, -1.082567572593689),
    (-1.5829063653945923, -0.0016104200622066855),
    (0.510277271270752, 2.450988292694092),
    (-1.1056272983551025, 0.18773646652698517),
    (0.26688459515571594, -0.5642189383506775),
    (-0.6180219054222107, 0.06329232454299927),
    (-0.3679959177970886, 1.752336859703064),
    (0.5551366806030273, 1.0927859544754028),
    (0.462662011384964, 0.6437541842460632),
]
# The projection's 32 rows in the C++ header, each `{x, y}` with an optional float suffix.
CPP_NUMBER = r"(-?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?)[fF]?"
CPP_ROW = re.compile(rf"\{{\s*{CPP_NUMBER}\s*,\s*{CPP_NUMBER}\s*\}}")


def test_shipped_config_names_the_models_and_usable_values():
    """The checks the application leaves to its config: the values it reads are usable."""
    config = shipped_config(COMMON_DIR / "config.yaml")
    models = config.mapping_list("model")
    assert [model.string("id") for model in models] == ["superpoint_open", "lightglue_sima"]
    # The packaged paths reach prebuilt-apps/models/ from the config file.
    models_dir = EXAMPLE_DIR.parents[2] / "models"
    for model in models:
        name = model.string("id")
        assert Path(os.path.normpath(COMMON_DIR / model.string("path"))) == (
            models_dir / name / "w8a8" / f"{name}_w8a8_mpk.tar.gz"
        )
    assert config.string("input.type") == "rtsp"
    assert config.string("input.codec") == "h264"
    assert config.string("input.source").startswith("rtsp://")
    assert config.boolean("input.rtsp.tcp")
    for key in (
        "input.width",
        "input.height",
        "input.fps",
        "input.rtsp.latency_ms",
        "inference.frames",
        "output.save_every",
    ):
        assert config.integer(key) >= 0, key
    assert config.string("output.dir") == ""
    # Core sends to 127.0.0.1 when the host is empty.
    assert config.string("output.insight.host")
    assert 1 <= config.integer("output.insight.video_port_base") <= 65535
    assert config.integer("output.insight.bitrate_kbps") > 0
    assert 0 <= config.number("app.match_threshold") < 1


def test_projection_is_the_lightglue_sima_recipes_in_both_languages():
    recipe = np.array(RECIPE_PROJECTION, np.float32)
    assert recipe.shape == (32, 2)
    header = (EXAMPLE_DIR / "src" / "cpp" / "utils" / "lightglue.h").read_text(encoding="utf-8")
    table = re.search(r"\bkLightGlueProjection\b[^={;]*=?\s*(\{.*?\})\s*;", header, re.DOTALL)
    assert table, "utils/lightglue.h defines no kLightGlueProjection"
    cpp = np.array(CPP_ROW.findall(table.group(1)), np.float32)

    # Compared as bits, so no rounding hides a changed digit.
    assert np.array(lightglue.LIGHTGLUE_PROJECTION, np.float32).tobytes() == recipe.tobytes()
    assert cpp.shape == recipe.shape and cpp.tobytes() == recipe.tobytes()


def test_lightglue_encoding_repeats_each_phases_cosine_then_sine():
    keypoints = np.array([[320.0, 240.0], [640.0, 240.0], [320.0, 80.0]], np.float32)

    encoding = lightglue.lightglue_encoding(keypoints)

    assert encoding.shape == (3, 128) and encoding.dtype == np.float32
    # The image center has phase 0.
    np.testing.assert_array_equal(encoding[0], [1.0] * 64 + [0.0] * 64)
    # (640, 240) normalizes to (1, 0), and (320, 80) to (0, -0.5).
    recipe = np.array(RECIPE_PROJECTION)
    for row, phases in ((1, recipe[:, 0]), (2, -0.5 * recipe[:, 1])):
        expected = np.concatenate([np.repeat(np.cos(phases), 2), np.repeat(np.sin(phases), 2)])
        np.testing.assert_allclose(encoding[row], expected, atol=1e-6)


def test_mutual_matches_keep_mutual_best_pairs_above_the_threshold():
    scores = np.array(
        [
            [0.05, 0.9, 0.0],  # Mutual with live 1.
            [0.3, 0.6, 0.0],  # Its best, live 1, prefers reference 0.
            [0.0, 0.0, 0.08],  # Mutual, but below the threshold.
        ],
        np.float32,
    )

    matches = lightglue.mutual_matches(scores, scores.T, 0.1)

    assert (matches.reference.tolist(), matches.live.tolist()) == ([0], [1])
    np.testing.assert_allclose(matches.scores, [0.9])


def test_mutual_matches_drop_a_score_equal_to_the_threshold():
    scores = np.array([[0.5]], np.float32)

    assert len(lightglue.mutual_matches(scores, scores.T, 0.5).scores) == 0


def test_lightglue_matches_read_rows_as_the_reference_and_columns_as_the_live_frame():
    assignment = np.zeros((1, 1, lightglue.KEYPOINTS, lightglue.KEYPOINTS), np.float32)
    assignment[0, 0, 3, 500] = 0.75
    assignment[0, 0, 511, 7] = 0.25

    matches = lightglue.lightglue_matches(assignment, 0.1)

    assert matches.reference.tolist() == [3, 511]
    assert matches.live.tolist() == [500, 7]
    assert matches.scores.tolist() == [0.75, 0.25]


def test_lightglue_matches_reject_an_output_of_another_size():
    with pytest.raises(RuntimeError, match="returned 263169 scores, expected 262144"):
        lightglue.lightglue_matches(np.zeros((1, 1, 513, 513), np.float32), 0.1)


def test_match_lines_scale_model_pixels_and_draw_the_weakest_first():
    reference = lightglue.Features(np.array([[10, 20], [100, 200]], np.float32), None)
    live = lightglue.Features(np.array([[30, 40], [300, 400]], np.float32), None)
    matches = lightglue.Matches(np.array([0, 1]), np.array([1, 0]), np.array([0.9, 0.3]))

    lines, scores = lightglue.match_lines(matches, reference, live, np.array([2.0, 1.5]), 1280)

    assert lines.tolist() == [[200, 300, 1280 + 60, 60], [20, 30, 1280 + 600, 600]]
    assert scores.tolist() == [0.3, 0.9]


def test_inlier_ratio_counts_the_matches_that_follow_one_camera_motion():
    rng = np.random.default_rng(0)
    # 80 scene points seen by two cameras half a unit apart, and 20 matches to random points.
    points = np.column_stack([rng.uniform(-2, 2, (100, 2)), rng.uniform(4, 8, 100)])
    left = 600 * points[:, :2] / points[:, 2:] + (640, 360)
    right = 600 * (points[:, :2] - (0.5, 0)) / points[:, 2:] + (640, 360)
    right[80:] = rng.uniform((0, 0), (1280, 720), (20, 2))
    lines = np.rint(np.hstack([left, right])).astype(int)

    # A random point can lie on its epipolar line by chance.
    assert 0.75 <= lightglue.inlier_ratio(lines) <= 0.9
    # A fundamental matrix needs eight matches.
    assert lightglue.inlier_ratio(lines[:7]) == 0.0


@pytest.mark.parametrize(
    ("width", "height", "fps", "bitrate_kbps", "level"),
    [
        (2560, 720, 30, 8000, "4.0"),
        (2560, 720, 30, 30000, "4.1"),
        (2560, 720, 60, 8000, "4.2"),
        (3840, 1080, 30, 8000, "5.0"),
        (3840, 1080, 60, 8000, "5.1"),
        (3840, 1080, 120, 8000, "5.2"),
    ],
)
def test_encoder_level_fits_frame_size_rate_and_bitrate(width, height, fps, bitrate_kbps, level):
    assert lightglue.encoder_level(width, height, fps, bitrate_kbps) == level


def test_encoder_level_rejects_output_beyond_level_5_2():
    with pytest.raises(ValueError, match="3840x2160 at 120 fps and 8000 kbit/s exceeds H.264"):
        lightglue.encoder_level(3840, 2160, 120, 8000)


def padded_plane(rows: np.ndarray, stride: int, storage_rows: int) -> bytes:
    """The rows in a plane of `storage_rows` rows of `stride` bytes; 255 marks the padding."""
    plane = np.full((storage_rows, stride), 255, np.uint8)
    plane[: rows.shape[0], : rows.shape[1]] = rows
    return plane.tobytes()


def test_nv12_from_planes_skips_the_decoders_padding():
    luma = np.arange(32, dtype=np.uint8).reshape(4, 8)
    chroma = np.arange(100, 116, dtype=np.uint8).reshape(2, 8)
    # 16 header bytes, rows padded to 12 bytes (chroma: 10), and the luma plane to 6 rows.
    payload = bytes(16) + padded_plane(luma, 12, 6) + padded_plane(chroma, 10, 3)

    nv12 = nv12_compose.nv12_from_planes(payload, 8, 4, 16, 12, 16 + 72, 10, False)

    np.testing.assert_array_equal(nv12, np.vstack([luma, chroma]))
    assert nv12_compose.nv12_height(nv12) == 4
    np.testing.assert_array_equal(nv12_compose.luma_plane(nv12), luma[:, :, None])


def test_nv12_from_planes_keeps_every_other_nv16_chroma_row():
    luma = np.arange(32, dtype=np.uint8).reshape(4, 8)
    chroma = np.arange(100, 132, dtype=np.uint8).reshape(4, 8)
    payload = padded_plane(luma, 12, 6) + padded_plane(chroma, 10, 4)

    nv12 = nv12_compose.nv12_from_planes(payload, 8, 4, 0, 12, 72, 10, True)

    np.testing.assert_array_equal(nv12, np.vstack([luma, chroma[::2]]))


def test_pad_nv12_for_encoder_pads_to_a_64_byte_pitch_and_8_row_planes():
    # A 100x54 frame without a zero pixel, so the padding shows.
    nv12 = (np.arange(81 * 100) % 255 + 1).astype(np.uint8).reshape(81, 100)

    aligned, pitch, rows = nv12_compose.pad_nv12_for_encoder(nv12)

    assert (pitch, rows) == (128, 56) and aligned.shape == (84, 128)
    expected = np.zeros((84, 128), np.uint8)
    expected[:54, :100] = nv12[:54]
    expected[56:83, :100] = nv12[54:]
    np.testing.assert_array_equal(aligned, expected)
    # 160x60 is 32-byte and 4-row aligned, so it catches half the required alignment.
    aligned_half, pitch_half, rows_half = nv12_compose.pad_nv12_for_encoder(
        np.ones((90, 160), np.uint8)
    )
    assert (pitch_half, rows_half) == (192, 64) and aligned_half.shape == (96, 192)


def test_pad_nv12_for_encoder_keeps_an_aligned_frame():
    nv12 = np.full((1080, 2560), 7, np.uint8)

    aligned, pitch, rows = nv12_compose.pad_nv12_for_encoder(nv12)

    assert aligned is nv12 and (pitch, rows) == (2560, 720)


def test_color_steps_run_from_red_at_the_threshold_to_green():
    steps = nv12_compose.color_steps(np.array([0.1, 1.0, 0.0, 0.55]), 0.1)

    assert steps.tolist() == [0, 15, 0, 8]
    # BGR.
    assert nv12_compose.step_color(0) == (0, 0, 255)
    assert nv12_compose.step_color(5) == (0, 85, 170)
    assert nv12_compose.step_color(15) == (0, 255, 0)


def gray_nv12(value: int) -> np.ndarray:
    """A 160x120 frame of one gray level."""
    return np.vstack([np.full((120, 160), value, np.uint8), np.full((60, 160), 128, np.uint8)])


def bgr(canvas: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(canvas, cv2.COLOR_YUV2BGR_NV12).astype(int)


NO_LINES, NO_STEPS = np.empty((0, 4), int), np.empty(0, int)


def test_compose_frame_puts_the_reference_left_and_the_live_frame_right():
    canvas = nv12_compose.compose_frame(gray_nv12(50), gray_nv12(200), NO_LINES, NO_STEPS, "")

    assert canvas.shape == (180, 320)
    # Rows 40 to 90 hold no label.
    assert (canvas[40:90, :160] == 50).all() and (canvas[40:90, 160:] == 200).all()


def test_compose_frame_draws_each_line_in_its_step_color():
    lines = np.array([[10, 50, 170, 50], [10, 80, 170, 80]])

    canvas = nv12_compose.compose_frame(
        gray_nv12(128), gray_nv12(128), lines, np.array([0, 15]), ""
    )

    view = bgr(canvas)
    for row in (50, 51):
        assert np.abs(view[row, 100] - (0, 0, 255)).max() <= 6
    for row in (80, 81):
        assert np.abs(view[row, 100] - (0, 255, 0)).max() <= 6
    red_y, _ = nv12_compose.nv12_color((0, 0, 255))
    assert canvas[49, 100] == red_y


def test_compose_frame_marks_both_ends_of_each_line_with_a_dot():
    lines = np.array([[40, 60, 200, 60]])

    canvas = nv12_compose.compose_frame(gray_nv12(16), gray_nv12(16), lines, np.array([15]), "")

    green, _ = nv12_compose.nv12_color((0, 255, 0))
    # Two pixels above the line, only the dots have its color.
    assert np.flatnonzero(canvas[58] == green).tolist() == [
        37,
        38,
        39,
        40,
        41,
        42,
        43,
        197,
        198,
        199,
        200,
        201,
        202,
        203,
    ]


def test_compose_frame_labels_the_live_frame_with_the_status():
    frames = gray_nv12(200), gray_nv12(200), NO_LINES, NO_STEPS

    without = nv12_compose.compose_frame(*frames, "")
    labeled = nv12_compose.compose_frame(*frames, "LightGlue: 200 matches")

    changed = np.argwhere(without[:120] != labeled[:120])
    assert len(changed) and (changed[:, 1] >= 160 - 4).all()


def test_match_stats_summarize_matched_and_skipped_frames(monkeypatch):
    clock = iter([10.0, 10.5, 11.0])
    monkeypatch.setattr(nv12_compose.time, "perf_counter", lambda: next(clock))
    stats = nv12_compose.MatchStats()

    stats.record(nv12_compose.Rendered(None, 100, 0.8))
    stats.record(nv12_compose.Rendered(None, None, None))
    stats.record(nv12_compose.Rendered(None, 50, 0.6))

    assert stats.summary() == (
        "frames=3 matched=2 skipped=1 average_matches=75.0 inlier_ratio=0.70 output_fps=2.0"
    )
    assert stats.recent_fps() == pytest.approx(2.0)


def test_match_stats_of_a_run_without_frames_are_zero():
    assert nv12_compose.MatchStats().summary() == (
        "frames=0 matched=0 skipped=0 average_matches=0.0 inlier_ratio=0.00 output_fps=0.0"
    )
