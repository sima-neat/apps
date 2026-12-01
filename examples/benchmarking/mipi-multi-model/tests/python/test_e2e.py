"""End-to-end tests: the MIPI camera reaches Insight as video and, for a detection, segmentation,
or pose model, as metadata; classification and depth results are printed.
tests/cpp/test_e2e.cpp runs the same tests in C++.

The camera must see a person: COCO's `person` is in both label files, and the pose model finds
only people.
"""

from __future__ import annotations

import json
import os
import re
import signal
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
LABELS_DIR = APPS_ROOT / "support" / "labels"
FRAMES = 20
# VideoSender encodes the camera's frames as H.264: RTP payload type 96.
H264_PAYLOAD_TYPE = 96
# Each model ID's package in the models directory, and the thresholds its config comments give.
PACKAGES = {
    "yolo26": "yolo26n_w8a8_mpk.tar.gz",
    "yolo26-seg": "yolo26n_seg_w16a16_mpk.tar.gz",
    "yolo26-pose": "yolo26n_pose_w16a16_mpk.tar.gz",
    "ssd-mobilenet-v2": "ssd_mobilenet_v2_modalix_int8_tess_mla_mpk.tar.gz",
    "resnet-50": "resnet_50_w8a8_mpk.tar.gz",
    "midas-small": "midas_v21_small_256_mpk.tar.gz",
}
THRESHOLDS = {
    "yolo26": {"min_score": 0.55, "nms_iou": 0.45, "max_detections": 50},
    "yolo26-seg": {"min_score": 0.55, "nms_iou": 0.60, "max_detections": 50},
    "yolo26-pose": {"min_score": 0.30, "nms_iou": 0.60, "max_detections": 50},
    "ssd-mobilenet-v2": {"min_score": 0.55, "nms_iou": 0.60, "max_detections": 100},
}
# The metadata type and data key of each ID that sends metadata, and its label file.
METADATA = {
    "yolo26": ("object-detection", "objects", "coco80.txt"),
    "yolo26-seg": ("segmentation", "segments", "coco80.txt"),
    "yolo26-pose": ("pose-estimation", "poses", None),
    "ssd-mobilenet-v2": ("object-detection", "objects", "coco91.txt"),
}
RESULT_LINES = {
    "resnet-50": r"class_id=\d+ score=-?\d+\.\d{3}",
    "midas-small": r"depth min=-?\d+\.\d{3} max=-?\d+\.\d{3}",
}


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name, "").strip()
    return int(value) if value else default


def _ports() -> tuple[int, int]:
    return (
        _env_int("SIMANEAT_APPS_TEST_INSIGHT_VIDEO_PORT", 9000),
        _env_int("SIMANEAT_APPS_TEST_INSIGHT_METADATA_PORT", 9100),
    )


def _write_config(
    model_id: str, inference: dict, models_dir, skip_unless_e2e_ready, e2e_config_writer
) -> Path:
    package = models_dir / PACKAGES[model_id]
    skip_unless_e2e_ready(package.is_file(), f"missing model package: {package}")
    model = {"id": model_id, "path": str(package)}
    if model_id in METADATA and METADATA[model_id][2]:
        model["labels"] = str(LABELS_DIR / METADATA[model_id][2])
    video_port, metadata_port = _ports()
    return e2e_config_writer(
        {
            "model": model,
            "inference": THRESHOLDS.get(model_id, {}) | inference,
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


def _run_example(
    config: Path,
    metadata_type: str,
    data_key: str,
    timeout_s: float,
    stop_signal: signal.Signals | None = None,
):
    """Run the example as Insight would receive it: the exit, its output, the metadata messages,
    and the first video packet. A `stop_signal` goes to the example after the first message."""
    video_port, metadata_port = _ports()
    messages = []
    errors = []
    with (
        MetadataJsonListener(
            "127.0.0.1",
            metadata_port,
            num_ports=1,
            metadata_type=metadata_type,
            data_array_key=data_key,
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
                if stop_signal is not None and messages:
                    process.send_signal(stop_signal)
                    stop_signal = None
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


def _assert_h264_video(packet: bytes) -> None:
    assert len(packet) > 12 and packet[0] >> 6 == 2, "no RTP video reached Insight"
    assert packet[1] & 0x7F == H264_PAYLOAD_TYPE, "the video is not H.264"


@pytest.mark.e2e
@pytest.mark.parametrize("model_id", list(METADATA))
def test_sends_video_and_metadata(
    model_id, models_dir, skip_unless_e2e_ready, e2e_config_writer, test_timeout_ms
):
    config = _write_config(
        model_id, {"frames": FRAMES}, models_dir, skip_unless_e2e_ready, e2e_config_writer
    )
    metadata_type, data_key, labels_file = METADATA[model_id]
    returncode, stdout, stderr, messages, packet = _run_example(
        config, metadata_type, data_key, test_timeout_ms / 1000
    )

    assert returncode == 0, f"stdout:\n{stdout}\nstderr:\n{stderr}"
    assert f"mipi-multi-model {model_id}: sent {FRAMES} results to Insight" in stdout, stdout
    _assert_h264_video(packet)
    # Every result sends one message, even with nothing found.
    assert len(messages) == FRAMES, len(messages)
    entries = [e for message in messages for e in json.loads(message.payload)["data"][data_key]]
    assert entries, f"no frame carried {data_key}; is a person in view?"
    labels = (LABELS_DIR / labels_file).read_text().splitlines() if labels_file else None
    for entry in entries:
        if labels is not None:
            assert entry["label"] in labels, entry["label"]
        assert entry["confidence"] >= THRESHOLDS[model_id]["min_score"], entry["confidence"]


@pytest.mark.e2e
@pytest.mark.parametrize("model_id", list(RESULT_LINES))
def test_sends_video_and_prints_results(
    model_id, models_dir, skip_unless_e2e_ready, e2e_config_writer, test_timeout_ms
):
    config = _write_config(
        model_id, {"frames": FRAMES}, models_dir, skip_unless_e2e_ready, e2e_config_writer
    )
    returncode, stdout, stderr, messages, packet = _run_example(
        config, "object-detection", "objects", test_timeout_ms / 1000
    )

    assert returncode == 0, f"stdout:\n{stdout}\nstderr:\n{stderr}"
    assert f"mipi-multi-model {model_id}: processed {FRAMES} results" in stdout, stdout
    assert re.search(RESULT_LINES[model_id], stdout), stdout
    _assert_h264_video(packet)
    assert not messages, "classification and depth results are printed, not sent"


@pytest.mark.e2e
def test_min_score_of_one_sends_empty_results(
    models_dir, skip_unless_e2e_ready, e2e_config_writer, test_timeout_ms
):
    config = _write_config(
        "yolo26",
        {"frames": FRAMES, "min_score": 1.0},
        models_dir,
        skip_unless_e2e_ready,
        e2e_config_writer,
    )
    returncode, stdout, stderr, messages, _ = _run_example(
        config, "object-detection", "objects", test_timeout_ms / 1000
    )

    assert returncode == 0, f"stdout:\n{stdout}\nstderr:\n{stderr}"
    assert len(messages) == FRAMES, len(messages)
    assert all(message.object_count == 0 for message in messages), "a box passed min_score 1.0"


@pytest.mark.e2e
def test_sigterm_stops_the_run_cleanly(
    models_dir, skip_unless_e2e_ready, e2e_config_writer, test_timeout_ms
):
    config = _write_config(
        "yolo26", {"frames": 0}, models_dir, skip_unless_e2e_ready, e2e_config_writer
    )
    returncode, stdout, stderr, messages, _ = _run_example(
        config, "object-detection", "objects", test_timeout_ms / 1000, signal.SIGTERM
    )

    assert messages, f"no metadata before the stop\nstderr:\n{stderr}"
    assert returncode == 0, f"stdout:\n{stdout}\nstderr:\n{stderr}"
    assert re.search(r"mipi-multi-model yolo26: sent [1-9]\d* results to Insight", stdout), stdout
