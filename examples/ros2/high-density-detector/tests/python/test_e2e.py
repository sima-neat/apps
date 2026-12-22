"""Every stream's detections reach its ROS topic, and the same detections reach Insight.

Needs a DevKit with ROS 2 sourced and `rclpy` importable in the Neat Python environment.
"""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from tests.utils.metadata_json_listener import MetadataJsonListener

EXAMPLE_DIR = Path(__file__).resolve().parents[2]
APPS_ROOT = EXAMPLE_DIR.parents[2]
LABELS = set((APPS_ROOT / "support" / "labels" / "coco80.txt").read_text().splitlines())
STREAMS = 3
FRAMES_PER_STREAM = 30
NAMESPACE = "/apps_e2e"


@pytest.fixture
def ros_results():
    """The messages each stream's topic delivers, received on their own thread, by stream."""
    rclpy = pytest.importorskip("rclpy")
    from rclpy.executors import SingleThreadedExecutor
    from std_msgs.msg import String

    context = rclpy.Context()
    rclpy.init(args=[], context=context)
    node = rclpy.create_node("detections_test", context=context)
    received = [[] for _ in range(STREAMS)]
    for index, messages in enumerate(received):
        # Depth 10 with the default QoS, as a customer's subscriber is written.
        node.create_subscription(
            String, f"{NAMESPACE}/stream{index}/detections",
            lambda message, messages=messages: messages.append(json.loads(message.data)), 10,
        )
    executor = SingleThreadedExecutor(context=context)
    executor.add_node(node)
    stop = threading.Event()

    def receive() -> None:
        while not stop.is_set():
            executor.spin_once(timeout_sec=0.1)

    thread = threading.Thread(target=receive)
    thread.start()
    yield received
    stop.set()
    thread.join()
    executor.shutdown()
    node.destroy_node()
    rclpy.shutdown(context=context)


@pytest.fixture
def insight_video():
    """One bound UDP socket per stream, as Insight listens for its video."""
    port = int(os.environ.get("SIMANEAT_APPS_TEST_INSIGHT_VIDEO_PORT", "9000"))
    sockets = [socket.socket(socket.AF_INET, socket.SOCK_DGRAM) for _ in range(STREAMS)]
    for index, video in enumerate(sockets):
        video.bind(("127.0.0.1", port + index))
        video.setblocking(False)
    yield sockets
    for video in sockets:
        video.close()


@pytest.mark.e2e
def test_every_stream_publishes_its_detections(
    ros_results, insight_video, rtsp_h264_url, e2e_model_path, e2e_config_writer,
    test_timeout_ms, process_log_dir,
):
    port = int(os.environ.get("SIMANEAT_APPS_TEST_INSIGHT_METADATA_PORT", "9100"))
    config = e2e_config_writer(
        {
            "input": {"source": [rtsp_h264_url] * STREAMS, "codec": "h264"},
            "output": {
                "video_enabled": True,
                "insight": {
                    "host": "127.0.0.1",
                    "metadata_port_base": port,
                    "video_port_base": insight_video[0].getsockname()[1],
                },
            },
        }
    )
    insight = [{} for _ in range(STREAMS)]
    started_ns = time.time_ns()
    deadline = time.monotonic() + test_timeout_ms / 1000
    with MetadataJsonListener("127.0.0.1", port, num_ports=STREAMS) as listener:
        process = subprocess.Popen(
            # The namespace checks that ROS arguments pass the example's own parser.
            [sys.executable, str(EXAMPLE_DIR / "src/python/main.py"), "--config", str(config),
             "--ros-args", "-r", f"__ns:={NAMESPACE}"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=APPS_ROOT,
        )
        try:
            while (
                min(len(messages) for messages in ros_results) < FRAMES_PER_STREAM
                and process.poll() is None
                and time.monotonic() < deadline
            ):
                for message in listener.wait_for_messages(0.2).messages:
                    payload = json.loads(message.payload)
                    insight[message.port - port][payload["frame_id"]] = payload
        finally:
            forced_kill = False
            if process.poll() is None:
                process.send_signal(signal.SIGINT)
            try:
                stdout, stderr = process.communicate(timeout=10)
            except subprocess.TimeoutExpired:
                forced_kill = True
                process.kill()
                stdout, stderr = process.communicate()
        for message in listener.drain_pending().messages:
            payload = json.loads(message.payload)
            insight[message.port - port][payload["frame_id"]] = payload

    if process_log_dir is not None:
        (process_log_dir / "stdout.log").write_text(stdout, encoding="utf-8")
        (process_log_dir / "stderr.log").write_text(stderr, encoding="utf-8")
    assert not forced_kill, f"the application ignored SIGINT\n{stdout}{stderr}"
    assert process.returncode == 0, stdout + stderr

    for index, messages in enumerate(ros_results):
        # An RTP packet starts with its version, 2.
        assert insight_video[index].recv(2048)[0] >> 6 == 2
        assert len(messages) >= FRAMES_PER_STREAM, f"stream {index}: {len(messages)} messages"
        previous_ns = started_ns
        matched = 0
        for message in messages:
            assert next(iter(message)) == "header"
            header = message.pop("header")
            assert header["frame_id"] == f"stream{index}"
            stamp_ns = header["stamp"]["sec"] * 1_000_000_000 + header["stamp"]["nanosec"]
            assert previous_ns <= stamp_ns <= time.time_ns(), "the stamp is not ROS time"
            previous_ns = stamp_ns
            assert message["stream_index"] == index
            for item in message["data"]["objects"]:
                assert item["label"] in LABELS, f"label not in coco80.txt: {item['label']}"
                assert item["confidence"] >= 0.3, "confidence below inference.min_score"
            if message["frame_id"] in insight[index]:
                assert message == insight[index][message["frame_id"]]
                matched += 1
        assert matched, f"stream {index}: no frame reached both ROS and Insight"
        assert any(message["data"]["objects"] for message in messages), (
            f"stream {index}: no detections; use a stream with COCO objects"
        )
