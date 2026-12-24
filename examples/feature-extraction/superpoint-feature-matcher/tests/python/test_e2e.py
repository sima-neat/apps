"""End-to-end tests: each input type reaches Insight as the reference and live frames side by side,
with their matches counted and frames saved."""

from __future__ import annotations

import os
import re
import socket
import subprocess
import sys
import threading
from pathlib import Path

import cv2
import pytest

from tests.utils.config_cases import load_example_main
from tests.utils.output_assertions import (
    assert_saved_frames_are_usable,
    assert_streamed_frames_are_usable,
)
from tests.utils.pytest_fixtures import usb_camera_cases

EXAMPLE_DIR = Path(__file__).resolve().parents[2]
MAIN_PY = EXAMPLE_DIR / "src" / "python" / "main.py"
FRAMES = 30
SAVE_EVERY = 10
MODEL_FILES = {
    "superpoint_open": "superpoint_open_w8a8_mpk.tar.gz",
    "lightglue_sima": "lightglue_sima_w8a8_mpk.tar.gz",
}
# The mode each camera case asks for: a common webcam MJPEG mode, and a common sensor mode.
USB_MODE = {"width": 1280, "height": 720, "fps": 30}
MIPI_MODE = {"width": 1920, "height": 1080, "fps": 30}
# Each case's input keys, and the fixture that names its stream or camera.
SOURCES = [
    pytest.param(({"type": "rtsp", "codec": "h264"}, "rtsp_h264_url"), id="rtsp-h264"),
    pytest.param(({"type": "rtsp", "codec": "h265"}, "rtsp_h265_url"), id="rtsp-h265"),
    pytest.param(
        ({"type": "rtsp", "codec": "mjpeg", "fps": 30}, "rtsp_mjpeg_url"), id="rtsp-mjpeg"
    ),
    pytest.param(({"type": "http", "fps": 30}, "http_mjpeg_url"), id="http-mjpeg"),
    *usb_camera_cases(({"type": "usb", **USB_MODE}, "usb_camera_id")),
]
# CI runners have no MIPI camera, and strict e2e fails on any skip, so the case is collected only
# on a DevKit that has one.
if os.environ.get("SIMA_NEAT_TEST_MIPI_CAMERA") == "1":
    SOURCES.append(
        pytest.param(({"type": "mipi", **MIPI_MODE}, "mipi_camera_name"), id="mipi-camera")
    )


@pytest.fixture
def mipi_camera_name() -> str:
    """The libcamera name of the MIPI camera; empty opens the default camera."""
    return os.environ.get("SIMA_NEAT_MIPI_CAMERA_NAME", "")


@pytest.fixture
def model_files(models_dir, skip_unless_e2e_ready) -> dict[str, Path]:
    paths = {model_id: models_dir / file for model_id, file in MODEL_FILES.items()}
    for path in paths.values():
        skip_unless_e2e_ready(path.is_file(), f"model not found: {path}")
    return paths


def _drain_video(sock: socket.socket, stop: threading.Event, headers: list[bytes]) -> None:
    """Keep each video packet's RTP header until `stop` is set and the socket is empty."""
    sock.settimeout(0.2)
    while True:
        try:
            headers.append(sock.recv(65536)[:12])
        except TimeoutError:
            if stop.is_set():
                return


@pytest.mark.e2e
@pytest.mark.parametrize("source", SOURCES)
def test_matches_every_input_type_and_publishes_the_joined_video(
    request, source, apps_root, model_files, e2e_config_writer, tmp_output_dir, test_timeout_ms
):
    input_keys, source_fixture = source
    video_port = int(os.environ.get("SIMANEAT_APPS_TEST_INSIGHT_VIDEO_PORT", "9000"))
    config = e2e_config_writer(
        {
            "model": [{"id": name, "path": str(path)} for name, path in model_files.items()],
            "input": {**input_keys, "source": request.getfixturevalue(source_fixture)},
            "inference": {"frames": FRAMES},
            # This test is the Insight receiver, so the example publishes to loopback.
            "output": {
                "dir": str(tmp_output_dir),
                "save_every": SAVE_EVERY,
                "insight": {"host": "127.0.0.1", "video_port_base": video_port},
            },
            # Read only for http, whose test server may use a self-signed certificate.
            "app": {"ssl_strict": False},
        }
    )

    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as video:
        video.bind(("127.0.0.1", video_port))
        headers: list[bytes] = []
        stop = threading.Event()
        drain = threading.Thread(target=_drain_video, args=(video, stop, headers))
        drain.start()
        try:
            result = subprocess.run(
                [sys.executable, str(MAIN_PY), "--config", str(config)],
                capture_output=True,
                text=True,
                timeout=test_timeout_ms / 1000,
                cwd=apps_root,
                check=False,
            )
        finally:
            stop.set()
            drain.join()
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"

    stream = re.search(
        rf"^source={input_keys['type']} stream=(\d+)x(\d+)@(\d+) matcher=LightGlue "
        rf"insight=127\.0\.0\.1:{video_port}$",
        result.stdout,
        re.MULTILINE,
    )
    assert stream, result.stdout
    width, height, fps = map(int, stream.groups())
    assert fps > 0
    summary = re.search(
        rf"^frames={FRAMES} matched=(\d+) skipped=(\d+) average_matches=([0-9.]+) "
        rf"inlier_ratio=([0-9.]+) output_fps=([0-9.]+) video_sender=127\.0\.0\.1:{video_port}$",
        result.stdout,
        re.MULTILINE,
    )
    assert summary, result.stdout
    matched, skipped = int(summary.group(1)), int(summary.group(2))
    assert matched > 0 and matched + skipped == FRAMES
    assert 0 < float(summary.group(3)) <= 512
    assert 0 <= float(summary.group(4)) <= 1
    assert float(summary.group(5)) > 0
    # The composed frames go to Insight as H.264 (RTP version 2, payload type 96).
    assert headers and len(headers[0]) == 12 and headers[0][0] >> 6 == 2
    assert headers[0][1] & 0x7F == 96

    # A camera may face a still scene; the test streams move.
    assert_usable = (
        assert_saved_frames_are_usable
        if input_keys["type"] in ("usb", "mipi")
        else assert_streamed_frames_are_usable
    )
    saved = assert_usable(tmp_output_dir, FRAMES // SAVE_EVERY)
    assert [path.name for path in saved] == [
        f"frame_{frame:06d}.jpg" for frame in range(SAVE_EVERY, FRAMES + 1, SAVE_EVERY)
    ]
    for path in saved:
        assert cv2.imread(str(path)).shape == (height, 2 * width, 3)


@pytest.mark.e2e
def test_superpoint_preprocesses_and_decodes_as_lightglue_was_tuned_for(model_files):
    """The luma is stretched to 640x480 and scaled to [0, 1], and the decode uses the profile whose
    descriptors LightGlue (SiMa) was tuned on."""
    import pyneat

    main = load_example_main(EXAMPLE_DIR, "superpoint_feature_matcher_main")
    options = main.superpoint_options(1280, 720)
    assert options.decode_type == pyneat.BoxDecodeType.SuperPoint
    assert options.superpoint.profile == pyneat.SuperPointProfile.MagicLeapDemoV1
    assert options.top_k == 512
    assert options.score_threshold == pytest.approx(0.0005)

    model = pyneat.Model(str(model_files["superpoint_open"]), options)
    resolved = model.resolved_preprocess_plan()
    assert (resolved.mla_contract.width, resolved.mla_contract.height) == (640, 480)
    plan = resolved.effective
    assert plan.resize.enable == pyneat.AutoFlag.On
    assert plan.resize.mode == pyneat.ResizeMode.Stretch
    assert (plan.resize.width, plan.resize.height) == (640, 480)
    assert plan.color_convert.input_format == pyneat.PreprocessColorFormat.GRAY8
    assert plan.normalize.enable == pyneat.AutoFlag.On
    assert list(plan.normalize.mean) == pytest.approx([0, 0, 0])
    assert list(plan.normalize.stddev) == pytest.approx([1, 1, 1])
