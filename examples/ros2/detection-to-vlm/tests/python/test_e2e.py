"""End-to-end test: both nodes start with the launch file, detections, a crop, and its description
arrive on their ROS 2 topics, and Insight receives the video and the boxes.

CI DevKits have no ROS 2, so test-scope.yaml disables this suite. Run it by hand on a DevKit, in a
shell that sourced ROS 2 and then the Neat Python environment. SIMANEAT_TEST_RTSP_H264_URL names a
stream that shows a person, and the VLM lies in the genai.model_dir of the shipped config.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import socket
import subprocess
import time
from itertools import pairwise
from pathlib import Path

import pytest
import yaml

from tests.utils.metadata_json_listener import MetadataJsonListener

EXAMPLE_DIR = Path(__file__).resolve().parents[2]
APPS_ROOT = EXAMPLE_DIR.parents[2]
LAUNCH_FILE = EXAMPLE_DIR / "src" / "python" / "app.launch.py"
SHIPPED_CONFIG = EXAMPLE_DIR / "src" / "common" / "config.yaml"
LABELS = APPS_ROOT / "support" / "labels" / "coco80.txt"
# Two model loads, and a person who may take a while to appear.
START_TIMEOUT_S = 180.0
# Launch escalates to SIGKILL 40 s after the stop signal.
STOP_TIMEOUT_S = 60.0

pytestmark = pytest.mark.e2e


def _port(name: str, default: int) -> int:
    return int(os.environ.get(name, "").strip() or default)


def _stamp(header: dict) -> tuple[int, int]:
    return header["stamp"]["sec"], header["stamp"]["nanosec"]


def test_a_person_is_detected_cropped_and_described(
    e2e_config_writer, rtsp_h264_url, skip_unless_e2e_ready, tmp_output_dir
):
    skip_unless_e2e_ready(shutil.which("ros2") is not None, "ROS 2 is not sourced in this shell")
    model_dir = yaml.safe_load(SHIPPED_CONFIG.read_text(encoding="utf-8"))["genai"]["model_dir"]
    skip_unless_e2e_ready((APPS_ROOT / model_dir).is_dir(), f"no VLM at {APPS_ROOT / model_dir}")
    import rclpy
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import Image
    from std_msgs.msg import String

    newest_value = QoSProfile(
        depth=1,
        reliability=ReliabilityPolicy.RELIABLE,
        durability=DurabilityPolicy.TRANSIENT_LOCAL,
    )
    video_port = _port("SIMANEAT_APPS_TEST_INSIGHT_VIDEO_PORT", 9000)
    metadata_port = _port("SIMANEAT_APPS_TEST_INSIGHT_METADATA_PORT", 9100)
    config = e2e_config_writer(
        {
            "input": {"source": rtsp_h264_url, "codec": "h264"},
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
    min_score = yaml.safe_load(config.read_text(encoding="utf-8"))["inference"]["min_score"]

    detections: list[dict] = []
    crops: list[Image] = []
    descriptions: list[dict] = []
    late: list[dict] = []

    rclpy.init()
    node = rclpy.create_node("detection_to_vlm_e2e")
    node.create_subscription(
        String, "detections", lambda message: detections.append(json.loads(message.data)), 10
    )
    node.create_subscription(Image, "crop", crops.append, newest_value)
    node.create_subscription(
        String,
        "description",
        lambda message: descriptions.append(json.loads(message.data)),
        newest_value,
    )

    log_path = tmp_output_dir.parent / "launch.log"
    with (
        MetadataJsonListener("127.0.0.1", metadata_port, num_ports=1) as insight_metadata,
        socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as insight_video,
        log_path.open("w", encoding="utf-8") as log,
    ):
        insight_video.bind(("127.0.0.1", video_port))
        insight_video.settimeout(5.0)
        # Its own process group, so the cleanup below reaches launch and both nodes.
        process = subprocess.Popen(
            ["ros2", "launch", str(LAUNCH_FILE), f"config:={config}"],
            # Without a terminal, launch passes a stop signal on to its nodes.
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            cwd=str(APPS_ROOT),
            start_new_session=True,
        )
        messages = []
        try:
            deadline = time.monotonic() + START_TIMEOUT_S
            # The first crop waits while the VLM loads. The second one finds it ready.
            while (
                len(descriptions) < 2 and process.poll() is None and time.monotonic() < deadline
            ):
                rclpy.spin_once(node, timeout_sec=0.05)
                messages += insight_metadata.drain_pending().messages
            # A subscriber that starts now still gets the last description.
            node.create_subscription(
                String,
                "description",
                lambda message: late.append(json.loads(message.data)),
                newest_value,
            )
            deadline = time.monotonic() + 2.0
            while process.poll() is None and time.monotonic() < deadline:
                rclpy.spin_once(node, timeout_sec=0.05)
            assert process.poll() is None, log_path.read_text(encoding="utf-8")
            video_packet = insight_video.recv(2048)
            process.send_signal(signal.SIGINT)
            process.wait(timeout=STOP_TIMEOUT_S)
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            node.destroy_node()
            rclpy.shutdown()
    output = log_path.read_text(encoding="utf-8")

    # ROS: every message is one JSON object that starts with its header.
    assert detections and crops and len(descriptions) >= 2, output
    labels = set(LABELS.read_text(encoding="utf-8").splitlines())
    objects = [found for message in detections for found in message["data"]["objects"]]
    assert objects, "no frame carried a detection"
    for found in objects:
        assert found["label"] in labels, found
        assert found["confidence"] >= min_score, found
    for message in detections + descriptions:
        assert next(iter(message)) == "header", message

    # One header links a frame's detections, its crop, and the crop's description.
    detection_stamps = {_stamp(message["header"]) for message in detections}
    crop_stamps = {(crop.header.stamp.sec, crop.header.stamp.nanosec) for crop in crops}
    assert crop_stamps & detection_stamps, "no crop has the header of a detections message"
    assert _stamp(descriptions[0]["header"]) in crop_stamps
    for crop in crops:
        assert crop.encoding == "bgr8"
        assert len(crop.data) == crop.step * crop.height > 0
    assert descriptions[0]["description"].strip()
    assert late, "a late subscriber got no description"
    # The split's point: detections keep arriving while the model writes, for about a second.
    times = [
        seconds + nanoseconds / 1e9
        for seconds, nanoseconds in (_stamp(message["header"]) for message in detections)
        if (seconds, nanoseconds) >= _stamp(descriptions[0]["header"])
    ]
    longest_gap = max(later - earlier for earlier, later in pairwise(times))
    assert longest_gap < 0.5, f"no detections for {longest_gap:.2f} s"

    # Insight: the camera's own video as RTP version 2, and one metadata message per frame.
    assert video_packet[0] >> 6 == 2
    assert messages, "no metadata reached Insight"

    # The VLM takes all free accelerator memory, so it loads after the detector took its part.
    assert output.index("detector ready") < output.index("vlm_node-2]: process started"), output

    # Both nodes stopped in order, without launch escalating.
    assert "frames=" in output and "described=" in output, output
    assert "failed to terminate" not in output and "has died" not in output, output
