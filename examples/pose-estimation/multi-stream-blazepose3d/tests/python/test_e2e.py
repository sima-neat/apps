"""End-to-end test: one to four RTSP streams reach Insight as video, 2D landmarks, and the 3D
world view, each on its own channel."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

from tests.utils.config_cases import load_example_main
from tests.utils.metadata_json_listener import MetadataJsonListener

EXAMPLE_DIR = Path(__file__).resolve().parents[2]
MAIN_PY = EXAMPLE_DIR / "src" / "python" / "main.py"
DETECTOR = "yolo26m_w8a8_mpk.tar.gz"
BLAZEPOSE = "blazepose_ghum_heavy_w16a16_mpk.tar.gz"
FRAMES = 60
MIN_SCORE = 0.30  # The shipped inference.min_score.
PRESENCE_THRESHOLD = 0.50  # The shipped app.presence_threshold.
LANDMARK_NAMES = [
    "nose", "left_eye_inner", "left_eye", "left_eye_outer", "right_eye_inner",
    "right_eye", "right_eye_outer", "left_ear", "right_ear", "mouth_left",
    "mouth_right", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_pinky", "right_pinky", "left_index",
    "right_index", "left_thumb", "right_thumb", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle", "left_heel",
    "right_heel", "left_foot_index", "right_foot_index",
]


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name, "").strip()
    return int(value) if value else default


def _pose_problem(pose) -> str:
    """Why one sent pose breaks the README's metadata, or an empty string."""
    if [point["name"] for point in pose["keypoints"]] != LANDMARK_NAMES:
        return "keypoints are not the 33 named body landmarks"
    if [point["name"] for point in pose["world_keypoints"]] != LANDMARK_NAMES:
        return "world_keypoints are not the 33 named body landmarks"
    if not all(0.0 <= point["confidence"] <= 1.0 for point in pose["keypoints"]):
        return "a landmark confidence is outside 0 to 1"
    if not PRESENCE_THRESHOLD <= pose["presence"] <= 1.0:
        return "presence is below app.presence_threshold"
    if not MIN_SCORE <= pose["confidence"] <= 1.0:
        return "person confidence is below inference.min_score"
    x, y, width, height = pose["bbox"]
    if width <= 0 or height <= 0:
        return "bbox is empty"
    return ""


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
        metadata_contracts={"pose-estimation": "poses", "auxiliary-visualization": "payload.poses"},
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
    """The poses each stream sent, after checking every frame's two messages."""
    frames: dict[tuple[int, str], dict[str, dict]] = {}
    for message in messages:
        payload = json.loads(message.payload)
        frames.setdefault((message.port, message.frame_id), {})[message.metadata_type] = payload
    poses: dict[int, int] = {}
    for (port, frame_id), pair in frames.items():
        assert set(pair) == {"pose-estimation", "auxiliary-visualization"}, (port, frame_id)
        overlay = pair["pose-estimation"]
        view = pair["auxiliary-visualization"]
        assert overlay["timestamp"] == view["timestamp"]
        stream = f"stream{port - metadata_port}"
        assert overlay["data"]["stream_id"] == stream and view["data"]["stream_id"] == stream
        assert view["data"]["renderer"] == "blazepose-3d"
        for pose in overlay["data"]["poses"]:
            assert not _pose_problem(pose), (_pose_problem(pose), pose)
        assert view["data"]["payload"]["poses"] == [
            {"id": pose["id"], "presence": pose["presence"], "keypoints": pose["world_keypoints"]}
            for pose in overlay["data"]["poses"]
        ]
        index = port - metadata_port
        poses[index] = poses.get(index, 0) + len(overlay["data"]["poses"])
    return poses


def _config(e2e_config_writer, models_dir, urls, codec, video_port, metadata_port) -> Path:
    return e2e_config_writer(
        {
            "model": [
                {"id": "detector", "path": str(models_dir / DETECTOR)},
                {"id": "pose", "path": str(models_dir / BLAZEPOSE)},
            ],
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


@pytest.fixture
def insight_ports(models_dir, skip_unless_e2e_ready) -> tuple[int, int]:
    skip_unless_e2e_ready(
        (models_dir / DETECTOR).is_file() and (models_dir / BLAZEPOSE).is_file(),
        f"{DETECTOR} and {BLAZEPOSE} not found under {models_dir}",
    )
    return (
        _env_int("SIMANEAT_APPS_TEST_INSIGHT_VIDEO_PORT", 9000),
        _env_int("SIMANEAT_APPS_TEST_INSIGHT_METADATA_PORT", 9100),
    )


@pytest.mark.e2e
@pytest.mark.parametrize("codec", ["h264", "h265"])
def test_sends_landmarks_and_the_world_view_for_every_stream(
    codec, request, models_dir, insight_ports, e2e_config_writer, test_timeout_ms
):
    urls = request.getfixturevalue(f"rtsp_{codec}_urls")[:4]
    video_port, metadata_port = insight_ports
    config = _config(e2e_config_writer, models_dir, urls, codec, video_port, metadata_port)
    returncode, stdout, stderr, messages, video_streams = _run_example(
        config, len(urls), video_port, metadata_port, test_timeout_ms / 1000
    )

    assert returncode == 0, f"stdout:\n{stdout}\nstderr:\n{stderr}"
    for index in range(len(urls)):
        assert f"stream {index}: frames={FRAMES}" in stdout, stdout
    assert video_streams == set(range(len(urls))), "a stream's video did not reach its channel"
    poses = _sent_poses(messages, metadata_port)
    assert set(poses) == set(range(len(urls))), "a stream's landmarks did not reach its channel"
    # The test streams show people, so the example finds some.
    assert sum(poses.values()) > 0, "no frame carried a pose"


@pytest.mark.e2e
def test_a_camera_that_never_answers_stops_only_itself(
    rtsp_h264_urls, models_dir, insight_ports, e2e_config_writer, test_timeout_ms
):
    video_port, metadata_port = insight_ports
    # Nothing listens on port 1, so the second camera fails at once.
    urls = [rtsp_h264_urls[0], "rtsp://127.0.0.1:1/no-camera"]
    config = _config(e2e_config_writer, models_dir, urls, "h264", video_port, metadata_port)
    returncode, stdout, stderr, messages, video_streams = _run_example(
        config, 2, video_port, metadata_port, test_timeout_ms / 1000
    )

    assert returncode == 0, f"stdout:\n{stdout}\nstderr:\n{stderr}"
    assert "[warn] stream 1 stopped" in stderr, stderr
    assert f"stream 0: frames={FRAMES}" in stdout and "stream 1: frames=0" in stdout, stdout
    assert video_streams == {0}
    assert set(_sent_poses(messages, metadata_port)) == {0}


@pytest.mark.e2e
def test_the_model_preprocesses_crops_as_blazepose_expects(models_dir, skip_unless_e2e_ready):
    """Each person crop is scaled to [0, 1] (#893)."""
    skip_unless_e2e_ready((models_dir / BLAZEPOSE).is_file(), f"missing model: {BLAZEPOSE}")
    import pyneat

    main = load_example_main(EXAMPLE_DIR, "multi_stream_blazepose3d_main")
    plan = pyneat.Model(str(models_dir / BLAZEPOSE), main.pose_options()).resolved_preprocess_plan()
    assert plan.effective.normalize.enable == pyneat.AutoFlag.On
    assert list(plan.effective.normalize.mean) == pytest.approx([0, 0, 0])
    assert list(plan.effective.normalize.stddev) == pytest.approx([1, 1, 1])
