"""End-to-end test: one RTSP stream reaches Insight as video and segmentation outlines.
tests/cpp/test_e2e.cpp runs the same test in C++."""

from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from tests.utils.metadata_json_listener import MetadataJsonListener

EXAMPLE_DIR = Path(__file__).resolve().parents[2]
APPS_ROOT = EXAMPLE_DIR.parents[2]
MAIN_PY = EXAMPLE_DIR / "src" / "python" / "main.py"
LABELS = set((APPS_ROOT / "support" / "labels" / "coco80.txt").read_text().splitlines())
FRAMES = 40
# Low enough that the smaller packages find objects in the test streams.
MIN_SCORE = 0.25
# VideoSender forwards the stream as received: RTP H.264 (96), H.265 (98), or JPEG (26).
PAYLOAD_TYPES = {"h264": 96, "h265": 98, "mjpeg": 26}


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name, "").strip()
    return int(value) if value else default


def _run_example(config: Path, video_port: int, metadata_port: int, timeout_s: float):
    """Run the example as Insight would receive it: the exit, its output, the metadata
    messages, and the first video packet."""
    messages = []
    errors = []
    with (
        MetadataJsonListener(
            "127.0.0.1",
            metadata_port,
            num_ports=1,
            metadata_type="segmentation",
            data_array_key="segments",
        ) as listener,
        socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as video,
    ):
        video.bind(("127.0.0.1", video_port))
        video.setblocking(False)
        process = subprocess.Popen(
            [sys.executable, str(MAIN_PY), "--config", str(config)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=str(APPS_ROOT),
        )
        timer = threading.Timer(timeout_s, process.kill)
        timer.start()
        try:
            # Read while the example runs, so the socket buffer never drops a message.
            while process.poll() is None:
                received = listener.wait_for_messages(0.2)
                messages += received.messages
                if received.error and not received.timed_out:
                    errors.append(received.error)
            stdout, stderr = process.communicate()
        finally:
            timer.cancel()
        rest = listener.drain_pending()
        messages += rest.messages
        if rest.error:
            errors.append(rest.error)
        try:
            packet = video.recv(65536)
        except BlockingIOError:
            packet = b""
    assert not errors, f"invalid metadata: {errors}\nstderr:\n{stderr}"
    return process.returncode, stdout, stderr, messages, packet


@pytest.mark.e2e
@pytest.mark.parametrize("codec", ["h264", "h265", "mjpeg"])
def test_sends_video_and_segments(
    codec, request, e2e_model_path, e2e_config_writer, test_timeout_ms
):
    url = request.getfixturevalue(f"rtsp_{codec}_url")
    video_port = _env_int("SIMANEAT_APPS_TEST_INSIGHT_VIDEO_PORT", 9000)
    metadata_port = _env_int("SIMANEAT_APPS_TEST_INSIGHT_METADATA_PORT", 9100)
    config = e2e_config_writer(
        {
            "model": {"path": str(e2e_model_path)},
            "input": {"source": url, "codec": codec},
            "inference": {"frames": FRAMES, "min_score": MIN_SCORE},
            # This test is the Insight receiver, so the example publishes to loopback.
            "output": {
                "insight": {
                    "host": "127.0.0.1",
                    "video_port_base": video_port,
                    "metadata_port_base": metadata_port,
                }
            },
        }
    )
    returncode, stdout, stderr, messages, packet = _run_example(
        config, video_port, metadata_port, test_timeout_ms / 1000
    )

    assert returncode == 0, f"stdout:\n{stdout}\nstderr:\n{stderr}"
    assert f"sent {FRAMES} results to Insight" in stdout, stdout
    assert len(packet) > 12 and packet[0] >> 6 == 2, "no RTP video reached Insight"
    assert packet[1] & 0x7F == PAYLOAD_TYPES[codec], "the video is not the stream as received"
    # Every result sends one message, even without segments.
    assert len(messages) == FRAMES, len(messages)
    frame_ids = [int(message.frame_id) for message in messages]
    assert frame_ids == sorted(set(frame_ids)), "each message names a newer frame"
    segments = [s for message in messages for s in json.loads(message.payload)["data"]["segments"]]
    for segment in segments:
        assert segment["label"] in LABELS, segment["label"]
        assert MIN_SCORE <= segment["confidence"] <= 1, segment["confidence"]
        assert segment["mask_format"] == "polygon" and len(segment["mask"]) >= 3, segment
        # The outline lies inside its box, in frame pixels.
        x, y, width, height = segment["bbox"]
        assert width > 0 and height > 0, segment
        for px, py in segment["mask"]:
            assert x <= px < x + width and y <= py < y + height, segment
    # The test streams show people, so the example segments some.
    assert segments, "no frame carried a segment"
    # The test streams show cars across the frame, so boxes reach past 60% of its width.
    width = int(re.search(r"\((\d+)x\d+@", stdout).group(1))
    assert max(s["bbox"][0] + s["bbox"][2] for s in segments) > width * 0.6, "boxes stop short"
