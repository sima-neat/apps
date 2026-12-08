"""End-to-end tests: each camera mode reaches Insight as video and as tracking metadata, and a
tracked object reaches it carrying the VLM's description.

One test per README camera mode, plus the description test. None can run in CI, which has no
camera, so each skips unless what it needs is present. Run them by hand on a DevKit. The
description test also needs `genai_server.py` already serving the model, and skips without it.

The camera must see one of the tracked classes for the whole run, `person` or `car` as the
shipped config sets them, and in focus: the tracker publishes nothing for an object it does
not track, so a desk of objects gives an empty track list and the test fails. An object the
detector finds only now and then loses its track before the description arrives, and the
description tests fail.
"""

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
import yaml

from tests.utils.metadata_json_listener import MetadataJsonListener

EXAMPLE_DIR = Path(__file__).resolve().parents[2]
APPS_ROOT = EXAMPLE_DIR.parents[2]
MAIN_PY = EXAMPLE_DIR / "src" / "python" / "main.py"
LABELS = APPS_ROOT / "support" / "labels" / "coco80.txt"
FRAMES = 30
# A description takes over a second, and a short-lived track can take the first request, so
# the described runs watch for ten seconds.
DESCRIBED_FRAMES = 300
# A camera at the shipped 30 fps delivers FRAMES in a second; allow for model load and startup.
TIMEOUT_S = 180.0
# VideoSender sends the USB camera's JPEG as RTP/JPEG, payload type 26, and a MIPI camera's
# encoded frames as H.264, payload type 96.
PAYLOAD_TYPES = {"usb": 26, "mipi": 96}

pytestmark = pytest.mark.e2e


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name, "").strip()
    return int(value) if value else default


def _ports() -> tuple[int, int]:
    return (
        _env_int("SIMANEAT_APPS_TEST_INSIGHT_VIDEO_PORT", 9000),
        _env_int("SIMANEAT_APPS_TEST_INSIGHT_METADATA_PORT", 9100),
    )


def _usb_camera_id() -> str | None:
    import pyneat

    ids = list(pyneat.usb_camera_ids())
    return ids[0] if ids else None


def _mipi_camera_present() -> bool:
    try:
        listed = subprocess.run(["cam", "-l"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return False
    tail = listed.stdout.split("Available cameras:", 1)
    return len(tail) == 2 and bool(tail[1].strip())


def _run_example(config: Path) -> tuple[list[dict], list[bytes], str]:
    """Run the example as Insight would receive it: the metadata messages, whether a video
    packet of the mode's payload type arrived, and the example's output."""
    video_port, metadata_port = _ports()
    messages: list[dict] = []
    with (
        MetadataJsonListener(
            "127.0.0.1",
            metadata_port,
            num_ports=1,
            metadata_type="tracking",
            data_array_key="tracks",
        ) as listener,
        socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as video,
    ):
        video.bind(("127.0.0.1", video_port))
        video.settimeout(0.2)
        packets: list[bytes] = []
        process = subprocess.Popen(
            [sys.executable, str(MAIN_PY), "--config", str(config)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            cwd=str(APPS_ROOT),
        )
        timer = threading.Timer(TIMEOUT_S, process.kill)
        timer.start()
        try:
            while process.poll() is None:
                messages.extend(listener.wait_for_messages(0.2).messages)
                try:
                    packets.append(video.recv(2048))
                except socket.timeout:
                    pass
            messages.extend(listener.wait_for_messages(1.0).messages)
        finally:
            timer.cancel()
        output = process.stdout.read() if process.stdout else ""
    return messages, packets, output


@pytest.mark.parametrize("input_type", ["usb", "mipi"])
def test_the_camera_reaches_insight_as_video_and_boxes(
    input_type, e2e_config_writer, skip_unless_e2e_ready
):
    """What the README promises: Insight receives the camera's video, and a box per tracked
    object with its track ID, a label from the label file, and a score at or above
    inference.min_score."""
    source = _usb_camera_id() if input_type == "usb" else ""
    if input_type == "usb":
        skip_unless_e2e_ready(source is not None, "no USB camera attached")
    else:
        skip_unless_e2e_ready(_mipi_camera_present(), "no MIPI camera module fitted")

    video_port, metadata_port = _ports()
    config = e2e_config_writer(
        {
            "input": {"type": input_type, "source": source or ""},
            "inference": {"frames": FRAMES},
            # This test is the Insight receiver, so the example publishes to loopback.
            "output": {
                "insight": {
                    "host": "127.0.0.1",
                    "video_port_base": video_port,
                    "metadata_port_base": metadata_port,
                }
            },
            # Video and tracking do not need the VLM, so this test needs no GenAI server.
            "app": {"describe": False},
        }
    )
    messages, packets, output = _run_example(config)

    assert f"type={input_type}" in output, output
    assert f"frames={FRAMES}" in output, output
    assert "genai=off" in output and "described=" not in output, output
    assert messages, f"no metadata reached Insight: {output}"
    assert packets, f"no video reached Insight: {output}"
    # RTP's payload type is the low 7 bits of the second byte.
    assert any(packet[1] & 0x7F == PAYLOAD_TYPES[input_type] for packet in packets)

    # The floor the shipped config sets, so the assertion follows the config rather than a
    # number repeated here.
    min_score = yaml.safe_load(config.read_text(encoding="utf-8"))["inference"]["min_score"]
    # splitlines(), not split(): COCO has labels of two words, such as "cell phone".
    labels = set(LABELS.read_text(encoding="utf-8").splitlines())
    payloads = [json.loads(message.payload) for message in messages]
    described = [obj for payload in payloads for obj in payload["data"]["tracks"]]
    assert described, f"every frame published an empty track list: {output}"
    for obj in described:
        assert int(obj["id"]) > 0, obj
        # A description joins the label once the VLM runs, so the label is what precedes it.
        assert obj["label"].split(": ", 1)[0] in labels, obj
        assert obj["confidence"] >= min_score, obj
        assert len(obj["bbox"]) == 4 and obj["bbox"][2] > 0 and obj["bbox"][3] > 0, obj


def _genai_server(config_path: Path) -> tuple[str, int] | None:
    """The GenAI server the shipped config names when it answers, and None otherwise."""
    import urllib.error
    import urllib.request

    vlm = yaml.safe_load(config_path.read_text(encoding="utf-8"))["genai"]
    host, port = str(vlm["host"]), int(vlm["port"])
    try:
        with urllib.request.urlopen(f"http://{host}:{port}/v1/models", timeout=5) as answer:
            return (host, port) if 200 <= answer.status < 300 else None
    except (OSError, urllib.error.URLError):
        return None


def test_a_tracked_object_is_described_by_the_vlm(e2e_config_writer, skip_unless_e2e_ready):
    """#805's description criterion: a track reaches Insight carrying what the VLM said about
    it. Needs genai_server.py already serving the model genai.model names."""
    shipped = EXAMPLE_DIR / "src" / "common" / "config.yaml"
    source = _usb_camera_id()
    input_type = "usb" if source else "mipi"
    skip_unless_e2e_ready(
        source is not None or _mipi_camera_present(), "no USB or MIPI camera attached"
    )
    server = _genai_server(shipped)
    skip_unless_e2e_ready(server is not None, "no GenAI server: start genai_server.py first")

    video_port, metadata_port = _ports()
    config = e2e_config_writer(
        {
            "input": {"type": input_type, "source": source or ""},
            "inference": {"frames": DESCRIBED_FRAMES},
            "output": {
                "insight": {
                    "host": "127.0.0.1",
                    "video_port_base": video_port,
                    "metadata_port_base": metadata_port,
                }
            },
            "app": {"describe": True},
        }
    )
    messages, _, output = _run_example(config)

    assert f"frames={DESCRIBED_FRAMES}" in output, output
    assert f"genai=http://{server[0]}:{server[1]}/v1/chat/completions" in output, output
    reported = re.search(r"^described=(\d+)$", output, flags=re.M)
    assert reported and int(reported.group(1)) >= 1, output
    assert messages, f"no metadata reached Insight: {output}"
    payloads = [json.loads(message.payload) for message in messages]
    labels = set(LABELS.read_text(encoding="utf-8").splitlines())
    described = [
        track["label"].split(": ", 1)
        for payload in payloads
        for track in payload["data"]["tracks"]
        if ": " in track["label"]
    ]
    assert described, f"no track reached Insight with a description: {output}"
    for label, description in described:
        assert label in labels, label
        assert description.strip(), "a track was published with an empty description"


def test_tracks_keep_their_plain_labels_while_no_genai_server_answers(
    e2e_config_writer, skip_unless_e2e_ready
):
    """What the README promises for a server that is not running: the run tracks as before and
    reports how many description requests failed."""
    source = _usb_camera_id()
    input_type = "usb" if source else "mipi"
    skip_unless_e2e_ready(
        source is not None or _mipi_camera_present(), "no USB or MIPI camera attached"
    )
    with socket.socket() as unused:
        unused.bind(("127.0.0.1", 0))
        closed_port = unused.getsockname()[1]

    video_port, metadata_port = _ports()
    config = e2e_config_writer(
        {
            "input": {"type": input_type, "source": source or ""},
            "inference": {"frames": DESCRIBED_FRAMES},
            "output": {
                "insight": {
                    "host": "127.0.0.1",
                    "video_port_base": video_port,
                    "metadata_port_base": metadata_port,
                }
            },
            "app": {"describe": True},
            "genai": {"host": "127.0.0.1", "port": closed_port},
        }
    )
    messages, _, output = _run_example(config)

    assert f"frames={DESCRIBED_FRAMES}" in output, output
    assert "described=0" in output, output
    assert re.search(r"^[1-9]\d* description requests failed$", output, flags=re.M), output
    payloads = [json.loads(message.payload) for message in messages]
    tracks = [track for payload in payloads for track in payload["data"]["tracks"]]
    assert tracks, f"every frame published an empty track list: {output}"
    labels = set(LABELS.read_text(encoding="utf-8").splitlines())
    assert all(track["label"] in labels for track in tracks), tracks
