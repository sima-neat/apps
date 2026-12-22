"""End-to-end tests: the launch file starts the nodes, every result arrives on its ROS 2 topic,
the switches work while the application runs, and Insight receives both views.

CI DevKits have no ROS 2, so test-scope.yaml disables this suite. Run it by hand on a DevKit, in a
shell that sourced ROS 2 and then the Neat Python environment, with both model packages where
scripts/download_models.sh puts them and the VLM in the genai.model_dir of the shipped config.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import socket
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest
import yaml

EXAMPLE_DIR = Path(__file__).resolve().parents[2]
APPS_ROOT = EXAMPLE_DIR.parents[2]
LAUNCH_FILE = EXAMPLE_DIR / "src" / "python" / "app.launch.py"
SHIPPED_CONFIG = EXAMPLE_DIR / "src" / "common" / "config.yaml"
LABELS = set((APPS_ROOT / "support/labels/coco80.txt").read_text(encoding="utf-8").splitlines())
# Three model loads, one after another.
START_TIMEOUT_S = 180.0
RESULT_TIMEOUT_S = 60.0
# Launch escalates to SIGKILL 40 s after the stop signal.
STOP_TIMEOUT_S = 60.0

pytestmark = pytest.mark.e2e


class Application:
    """The launched nodes, as a ROS 2 subscriber and as Insight sees them."""

    def __init__(self, process, log_path, node, videos) -> None:
        self.process = process
        self.log_path = log_path
        self.node = node
        self.videos = videos
        self.segments: list[dict] = []
        self.depths: list = []
        self.answers: list[dict] = []

    def output(self) -> str:
        return self.log_path.read_text(encoding="utf-8")

    def spin_for(self, seconds: float) -> None:
        import rclpy

        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            rclpy.spin_once(self.node, timeout_sec=0.05)

    def wait_until(self, condition, timeout_s: float, what: str, each_round=lambda: None) -> None:
        deadline = time.monotonic() + timeout_s
        while not condition():
            assert self.process.poll() is None, f"the application stopped\n{self.output()}"
            assert time.monotonic() < deadline, f"no {what}\n{self.output()}"
            each_round()
            self.spin_for(0.1)

    def image_and_segment_counts(self, seconds: float) -> tuple[int, int]:
        """How many images this test receives in a time window, and how many of the images sent
        in that window have a yolo/segments result."""
        from sensor_msgs.msg import Image

        stamps = set()
        subscription = self.node.create_subscription(
            Image, "image",
            lambda image: stamps.add((image.header.stamp.sec, image.header.stamp.nanosec)), 1,
        )
        self.wait_until(lambda: stamps, RESULT_TIMEOUT_S, "image")
        self.spin_for(seconds)
        self.node.destroy_subscription(subscription)
        # The results of the last images still arrive.
        self.spin_for(1)
        segmented = {
            (message["header"]["stamp"]["sec"], message["header"]["stamp"]["nanosec"])
            for message in self.segments
        }
        return len(stamps), sum(min(stamps) <= stamp <= max(stamps) for stamp in segmented)

    def wait_for_exit(self, each_round=lambda: None) -> str:
        """The whole output, once launch has ended by itself."""
        deadline = time.monotonic() + STOP_TIMEOUT_S
        while self.process.poll() is None and time.monotonic() < deadline:
            each_round()
            self.spin_for(0.1)
        assert self.process.poll() is not None, f"still running\n{self.output()}"
        return self.output()

    def set_enabled(self, node_name: str, value: str) -> str:
        result = subprocess.run(
            ["ros2", "param", "set", f"/{node_name}", "enabled", value],
            capture_output=True, text=True, timeout=30, check=False,
        )
        return result.stdout + result.stderr

    def video_arrived(self, channel: int) -> bool:
        """Whether an RTP packet, which starts with its version, 2, reached this channel."""
        try:
            return self.videos[channel].recv(2048)[0] >> 6 == 2
        except BlockingIOError:
            return False


@pytest.fixture
def launch(e2e_config_writer, models_dir, skip_unless_e2e_ready, tmp_output_dir):
    """Start the launch file with the shipped config's models, and stop it after the test."""
    skip_unless_e2e_ready(shutil.which("ros2") is not None, "ROS 2 is not sourced in this shell")
    shipped = yaml.safe_load(SHIPPED_CONFIG.read_text(encoding="utf-8"))
    # The test config lies in another folder, so its model paths are absolute.
    models = [
        {**entry, "path": str(models_dir / Path(entry["path"]).name)}
        for entry in shipped["model"]
    ]
    for entry in models:
        skip_unless_e2e_ready(Path(entry["path"]).is_file(), f"no model at {entry['path']}")
    model_dir = APPS_ROOT / shipped["genai"]["model_dir"]
    skip_unless_e2e_ready(model_dir.is_dir(), f"no VLM at {model_dir}")

    import rclpy
    from sensor_msgs.msg import Image
    from std_msgs.msg import String

    video_port = int(os.environ.get("SIMANEAT_APPS_TEST_INSIGHT_VIDEO_PORT", "").strip() or 9000)
    started: list[Application] = []

    def start(source: str, *arguments: str) -> Application:
        config = e2e_config_writer(
            {
                "model": models,
                "input": {"source": source, "codec": "h264"},
                # Low enough that the test streams' people are found.
                "inference": {"min_score": 0.25},
                # This test is the Insight receiver, so the example publishes to loopback.
                "output": {"insight": {"host": "127.0.0.1", "video_port_base": video_port}},
            }
        )
        videos = []
        for channel in range(2):
            video = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            video.bind(("127.0.0.1", video_port + channel))
            video.setblocking(False)
            videos.append(video)
        rclpy.init()
        node = rclpy.create_node("perception_switchboard_e2e")
        log_path = tmp_output_dir.parent / "launch.log"
        with log_path.open("w", encoding="utf-8") as log:
            # Its own process group, so the cleanup below reaches launch and every node.
            process = subprocess.Popen(
                ["ros2", "launch", str(LAUNCH_FILE), f"config:={config}", *arguments],
                # Without a terminal, launch passes a stop signal on to its nodes.
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                cwd=str(APPS_ROOT), start_new_session=True,
            )
        app = Application(process, log_path, node, videos)
        started.append(app)
        node.create_subscription(
            String, "yolo/segments", lambda text: app.segments.append(json.loads(text.data)), 10
        )
        node.create_subscription(Image, "depth/image", app.depths.append, 1)
        node.create_subscription(
            String, "answer", lambda text: app.answers.append(json.loads(text.data)), 1
        )
        return app

    yield start

    for app in started:
        if app.process.poll() is None:
            os.killpg(app.process.pid, signal.SIGKILL)
            app.process.wait()
        for video in app.videos:
            video.close()
        app.node.destroy_node()
        rclpy.shutdown()


def test_nodes_share_one_camera_and_switch_while_running(launch, rtsp_h264_url):
    from rclpy.qos import DurabilityPolicy, QoSProfile
    from std_msgs.msg import String

    app = launch(rtsp_h264_url)
    app.wait_until(lambda: app.segments, START_TIMEOUT_S, "segments")
    app.wait_until(lambda: app.video_arrived(0), RESULT_TIMEOUT_S, "segments video")
    app.wait_until(
        lambda: any(message["segments"] for message in app.segments),
        RESULT_TIMEOUT_S, "image with a segment",
    )
    for message in app.segments:
        assert next(iter(message)) == "header" and message["header"]["frame_id"] == "camera"
        for segment in message["segments"]:
            assert segment["label"] in LABELS and segment["confidence"] >= 0.25, segment

    # Depth starts on standby, without a subscription or a result.
    app.wait_until(lambda: "depth on standby" in app.output(), START_TIMEOUT_S, "depth node")
    app.spin_for(2)
    assert not app.depths and not app.video_arrived(1)

    app.wait_until(lambda: "vlm ready" in app.output(), START_TIMEOUT_S, "vlm node")
    app.wait_until(
        lambda: app.node.count_subscribers("image") == 2, RESULT_TIMEOUT_S, "yolo and vlm"
    )

    # The segmenter keeps up with the camera. A slower DevKit may skip some images.
    images, segmented = app.image_and_segment_counts(5)
    assert images >= 5, f"only {images} images in 5 s"
    assert segmented >= images / 2, f"{segmented} of {images} images segmented"

    assert "successful" in app.set_enabled("depth", "true")
    app.wait_until(lambda: app.depths, RESULT_TIMEOUT_S, "depth image")
    app.wait_until(lambda: app.video_arrived(1), RESULT_TIMEOUT_S, "depth video")
    depth = app.depths[-1]
    assert (depth.height, depth.width, depth.encoding) == (280, 504, "32FC1")
    values = np.frombuffer(depth.data, dtype=np.float32)
    assert values.size == 280 * 504 and np.isfinite(values).all() and values.std() > 0
    assert depth.header.frame_id == "camera"

    # Standby destroys the subscription, and enabling creates it again.
    assert "Wrong parameter type" in app.set_enabled("yolo", "5")
    app.wait_until(
        lambda: app.node.count_subscribers("image") == 3, RESULT_TIMEOUT_S, "third subscriber"
    )
    assert "successful" in app.set_enabled("yolo", "false")
    app.wait_until(
        lambda: app.node.count_subscribers("image") == 2, RESULT_TIMEOUT_S, "yolo standby"
    )
    app.spin_for(1)
    count = len(app.segments)
    app.spin_for(2)
    assert len(app.segments) == count, "yolo published on standby"
    assert "successful" in app.set_enabled("yolo", "true")
    app.wait_until(lambda: len(app.segments) > count, RESULT_TIMEOUT_S, "segments after standby")

    questions = app.node.create_publisher(String, "question", 1)
    app.wait_until(
        lambda: questions.get_subscription_count() == 1, RESULT_TIMEOUT_S, "question subscriber"
    )
    questions.publish(String(data="What is in the image?"))
    app.wait_until(lambda: app.answers, RESULT_TIMEOUT_S, "answer")
    answer = app.answers[-1]
    assert list(answer) == ["header", "question", "text"]
    assert answer["header"]["frame_id"] == "camera"
    assert answer["question"] == "What is in the image?"
    assert answer["text"].strip() and "generation failed" not in answer["text"], answer

    # A subscriber that starts after the answer still gets it.
    late: list = []
    last_answer = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    app.node.create_subscription(String, "answer", late.append, last_answer)
    app.wait_until(lambda: late, RESULT_TIMEOUT_S, "answer for a late subscriber")

    # A stop during an answer: the node publishes it, and every node ends in order.
    questions.publish(String(data="Describe the whole image in detail."))
    app.spin_for(0.3)
    app.process.send_signal(signal.SIGINT)
    output = app.wait_for_exit()
    assert "failed to terminate" not in output and "has died" not in output, output
    assert app.answers[-1]["question"] == "Describe the whole image in detail.", app.answers
    for name in ("camera", "yolo", "depth", "vlm"):
        assert f"{name} stopped: " in output, output
    # Each model takes its accelerator memory before the next one loads, and the VLM is last.
    assert output.index("yolo ready") < output.index("depth_node-3]: process started"), output
    assert output.index("depth ready") < output.index("vlm_node-4]: process started"), output


@pytest.mark.parametrize("reliability", ["reliable", "best_effort"])
def test_nodes_read_your_camera_topic(launch, reliability):
    """With image_topic, no camera node starts, every model node receives from a driver of
    either reliability, and each result carries the image's own header."""
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import Image
    from std_msgs.msg import String

    # The source is unread, so it needs no stream.
    app = launch(
        "rtsp://127.0.0.1/unread", "image_topic:=/my_camera/image_raw"
    )
    questions = app.node.create_publisher(String, "question", 1)
    app.wait_until(
        lambda: questions.get_subscription_count() == 1, START_TIMEOUT_S, "question subscriber"
    )
    questions.publish(String(data="What is this?"))
    app.wait_until(lambda: app.answers, RESULT_TIMEOUT_S, "answer without an image")
    assert app.answers[-1]["text"] == "no image yet"

    policy = ReliabilityPolicy[reliability.upper()]
    camera = app.node.create_publisher(
        Image, "/my_camera/image_raw", QoSProfile(depth=1, reliability=policy)
    )
    image = Image(height=480, width=640, encoding="rgb8", step=640 * 3)
    image.data = np.random.default_rng(0).integers(0, 255, 480 * 640 * 3, np.uint8).tobytes()
    image.header.frame_id = "my_camera"
    image.header.stamp.sec, image.header.stamp.nanosec = 12, 34

    def publish_image() -> None:
        camera.publish(image)

    app.wait_until(lambda: app.segments, START_TIMEOUT_S, "segments", publish_image)
    header = {"stamp": {"sec": 12, "nanosec": 34}, "frame_id": "my_camera"}
    assert app.segments[-1]["header"] == header

    app.wait_until(lambda: "depth on standby" in app.output(), START_TIMEOUT_S, "depth node")
    assert "successful" in app.set_enabled("depth", "true")
    app.wait_until(lambda: app.depths, RESULT_TIMEOUT_S, "depth image", publish_image)
    assert app.depths[-1].header == image.header

    # The VLM node received the images too, so its next answer describes one.
    questions.publish(String(data="What is in the image?"))
    app.wait_until(lambda: len(app.answers) == 2, RESULT_TIMEOUT_S, "answer", publish_image)
    assert app.answers[-1]["header"] == header
    assert "camera_node" not in app.output()

    # An image no model can read ends the segmentation node, and launch stops the others.
    image.encoding = "mono8"
    output = app.wait_for_exit(publish_image)
    assert "unknown image encoding 'mono8'" in output and "vlm stopped: " in output, output
