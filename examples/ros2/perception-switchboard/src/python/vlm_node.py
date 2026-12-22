"""Answer questions about the newest ROS 2 image with a vision-language model (VLM).

A question arrives on the topic question, and its answer leaves on the topic answer.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pyneat
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.signals import SignalHandlerOptions
from rclpy.utilities import remove_ros_args
from sensor_msgs.msg import Image
from std_msgs.msg import Header, String

# The helpers the examples share live in <apps root>/support/python.
for apps_root in Path(__file__).resolve().parents:
    if (apps_root / "support" / "python" / "sima_examples").is_dir():
        sys.path.insert(0, str(apps_root / "support" / "python"))
        break
else:
    raise SystemExit("support/python not found above this example; reinstall the Apps package")

from sima_examples.config import Config
from sima_examples.ros_messages import bgr_pixels, stamped_json
from sima_examples.stop_signals import stop_on_signals

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "common" / "config.yaml"
# A new image replaces one that still waits while the model runs. A best effort subscriber
# receives from every camera driver, reliable or not.
NEWEST_IMAGE = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
# The last answer also reaches a subscriber that starts after it.
LAST_ANSWER = QoSProfile(
    depth=1,
    reliability=ReliabilityPolicy.RELIABLE,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
)


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser.parse_args(argv)


def vision_language_model(config: Config) -> pyneat.VisionLanguageModel:
    model_dir = Path(config.string("genai.model_dir"))
    if not model_dir.is_dir():
        raise ValueError(f"genai.model_dir is not a directory: {model_dir}")
    model = pyneat.VisionLanguageModel(model_dir)
    if not model.accepts_image():
        raise ValueError(f"genai.model_dir needs a model that accepts images: {model_dir}")
    return model


class VlmNode(Node):
    """Subscribes to image and question, and publishes answer."""

    def __init__(self, config: Config, model: pyneat.VisionLanguageModel) -> None:
        super().__init__("vlm")
        self.model = model
        self.system_prompt = config.string("genai.system_prompt")
        self.max_tokens = config.integer("genai.max_tokens")
        self.image = None
        self.answered = 0
        self.publisher = self.create_publisher(String, "answer", LAST_ANSWER)
        # The executor serves subscriptions in this order, so an image that waited during an
        # answer is taken before the next question.
        self.create_subscription(Image, "image", self.keep_image, NEWEST_IMAGE)
        self.create_subscription(String, "question", self.answer_question, 1)

    def keep_image(self, image: Image) -> None:
        self.image = image

    def generation_request(self, question: str, rgb: np.ndarray) -> pyneat.GenerationRequest:
        request = pyneat.GenerationRequest()
        request.system_prompt = self.system_prompt
        request.prompt = question
        # pyneat reads a list of HxWx3 uint8 arrays as RGB images.
        request.images = [rgb]
        request.max_new_tokens = self.max_tokens
        return request

    def answer_question(self, question: String) -> None:
        if self.image is None:
            self.publish_answer(Header(), question.data, "no image yet")
            return
        rgb = cv2.cvtColor(bgr_pixels(self.image), cv2.COLOR_BGR2RGB)
        started = time.monotonic()
        try:
            text = self.model.run(self.generation_request(question.data, rgb)).text.strip()
        except (RuntimeError, ValueError) as error:
            # Such as a question longer than the model's context. The node keeps answering.
            text = f"generation failed: {error}"
        self.publish_answer(self.image.header, question.data, text)
        print(f"answered in {time.monotonic() - started:.1f} s: {text}", flush=True)

    def publish_answer(self, header: Header, question: str, text: str) -> None:
        answer = json.dumps({"question": question, "text": text}, ensure_ascii=False)
        self.publisher.publish(String(data=stamped_json(header, answer)))
        self.answered += 1


def main() -> int:
    # First, so a stop signal while the model loads ends the node in order too.
    stop = stop_on_signals()
    args = parse_args(remove_ros_args(sys.argv)[1:])
    config = Config.load(args.config)
    model = vision_language_model(config)

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = VlmNode(config, model)
    print(f"vlm ready: {config.string('genai.model_dir')}", flush=True)
    try:
        # A signal during an answer only sets the flag, so the callback still publishes it.
        while not stop.is_set():
            rclpy.spin_once(node, timeout_sec=0.1)
    finally:
        node.destroy_node()
        rclpy.shutdown()

    print(f"vlm stopped: {node.answered} questions answered", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:  # noqa: BLE001 - report the cause in one line, not a traceback
        print(f"[ERR] {error}", file=sys.stderr)
        sys.exit(1)
