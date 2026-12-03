"""End-to-end test: two to four RTSP streams reach Insight as video and poses, each stream on its
own channel."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

from tests.utils.metadata_json_listener import MetadataJsonListener

EXAMPLE_DIR = Path(__file__).resolve().parents[2]
APPS_ROOT = EXAMPLE_DIR.parents[2]
MAIN_PY = EXAMPLE_DIR / "src" / "python" / "main.py"
ESTIMATOR = "yolo26m_pose_w8a8_mpk.tar.gz"
FRAMES = 60
KEYPOINT_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
    "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle",
]


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name, "").strip()
    return int(value) if value else default


def _run_example(config: Path, streams: int, video_port: int, metadata_port: int, timeout_s: float):
    """Run the example as Insight would receive it: the exit, its output, the metadata
    messages, and the streams whose video arrived."""
    videos = []
    messages = []
    errors = []
    with MetadataJsonListener(
        "127.0.0.1",
        metadata_port,
        num_ports=streams,
        metadata_type="pose-estimation",
        data_array_key="poses",
        # Each wait reads every stream's port, not only the first one with a message.
        require_all_ports=True,
    ) as listener:
        try:
            for index in range(streams):
                video = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                video.bind(("127.0.0.1", video_port + index))
                video.setblocking(False)
                videos.append(video)
            process = subprocess.Popen(
                [sys.executable, str(MAIN_PY), "--config", str(config)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                cwd=str(APPS_ROOT),
            )
            deadline = time.monotonic() + timeout_s
            # Read while the example runs, so the socket buffers never drop a message.
            while process.poll() is None and time.monotonic() < deadline:
                received = listener.wait_for_messages(0.2)
                messages += received.messages
                if received.error and not received.timed_out:
                    errors.append(received.error)
            if process.poll() is None:
                process.kill()
            stdout, stderr = process.communicate()
            rest = listener.drain_pending()
            messages += rest.messages
            if rest.error:
                errors.append(rest.error)
            video_streams = set()
            for index, video in enumerate(videos):
                try:
                    packet = video.recv(65536)
                except BlockingIOError:
                    continue
                if len(packet) > 12 and packet[0] >> 6 == 2:
                    video_streams.add(index)
        finally:
            for video in videos:
                video.close()
    assert not errors, f"invalid metadata: {errors}\nstderr:\n{stderr}"
    return process.returncode, stdout, stderr, messages, video_streams


def _sent_poses(messages, metadata_port: int) -> dict[int, int]:
    """The poses each stream sent, after checking every pose."""
    poses: dict[int, int] = {}
    for message in messages:
        index = message.port - metadata_port
        for number, pose in enumerate(json.loads(message.payload)["data"]["poses"], start=1):
            assert pose["id"] == f"pose_{number}", pose
            assert pose["label"] == "person", pose
            assert 0 <= pose["confidence"] <= 1, pose
            assert pose["bbox"][2] > 0 and pose["bbox"][3] > 0, pose
            assert [point["name"] for point in pose["keypoints"]] == KEYPOINT_NAMES, pose
            assert all(0 <= point["confidence"] <= 1 for point in pose["keypoints"]), pose
        poses[index] = poses.get(index, 0) + len(json.loads(message.payload)["data"]["poses"])
    return poses


def _config(e2e_config_writer, models_dir, urls, codec, video_port, metadata_port) -> Path:
    return e2e_config_writer(
        {
            "model": {"path": str(models_dir / ESTIMATOR)},
            "input": {"source": urls, "codec": codec},
            "inference": {"frames": FRAMES},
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


@pytest.mark.e2e
# One stream takes its own path: Core names its samples after the decoder, not the stream.
@pytest.mark.parametrize(("codec", "streams"), [("h264", 4), ("h265", 4), ("h264", 1)])
def test_sends_video_and_poses_for_every_stream(
    codec, streams, request, models_dir, skip_unless_e2e_ready, e2e_config_writer, test_timeout_ms
):
    skip_unless_e2e_ready(
        (models_dir / ESTIMATOR).is_file(), f"{ESTIMATOR} not found under {models_dir}"
    )
    urls = request.getfixturevalue(f"rtsp_{codec}_urls")[:streams]
    needed = min(streams, 2)
    skip_unless_e2e_ready(len(urls) >= needed, f"need {needed} {codec} RTSP URLs for this run")
    video_port = _env_int("SIMANEAT_APPS_TEST_INSIGHT_VIDEO_PORT", 9000)
    metadata_port = _env_int("SIMANEAT_APPS_TEST_INSIGHT_METADATA_PORT", 9100)
    config = _config(e2e_config_writer, models_dir, urls, codec, video_port, metadata_port)
    returncode, stdout, stderr, messages, video_streams = _run_example(
        config, len(urls), video_port, metadata_port, test_timeout_ms / 1000
    )

    assert returncode == 0, f"stdout:\n{stdout}\nstderr:\n{stderr}"
    poses = _sent_poses(messages, metadata_port)
    for index in range(len(urls)):
        assert f"stream {index}: frames={FRAMES} poses={poses.get(index, 0)}" in stdout, stdout
    assert video_streams == set(range(len(urls))), "a stream's video did not reach its channel"
    # Every frame sends a message, even without poses, so each stream sends FRAMES.
    per_stream = {}
    for message in messages:
        per_stream[message.port - metadata_port] = per_stream.get(message.port - metadata_port, 0) + 1
    assert per_stream == {index: FRAMES for index in range(len(urls))}, per_stream
    # The test streams show people, so several streams find some; one stream's 60 frames may not.
    if len(urls) > 1:
        assert sum(poses.values()) > 0, "no frame carried a pose"
