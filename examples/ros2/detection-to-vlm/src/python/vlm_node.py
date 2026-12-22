"""Describe the newest crop on a ROS 2 topic with a vision-language model (VLM).

The model runs inside the subscription callback, on the node's only thread. A crop that arrives
meanwhile waits in the depth-1 topic, where a newer one replaces it.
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
from std_msgs.msg import String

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
# Only the newest message is kept, also for a subscriber that starts later.
NEWEST_VALUE_QOS = QoSProfile(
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
    """Subscribes to crop and publishes description."""

    def __init__(self, config: Config, model: pyneat.VisionLanguageModel) -> None:
        super().__init__("vlm")
        self.model = model
        self.system_prompt = config.string("genai.system_prompt")
        self.user_prompt = config.string("genai.user_prompt")
        self.max_tokens = config.integer("genai.max_tokens")
        self.described = 0
        self.publisher = self.create_publisher(String, "description", NEWEST_VALUE_QOS)
        self.create_subscription(Image, "crop", self.describe_crop, NEWEST_VALUE_QOS)

    def generation_request(self, rgb: np.ndarray) -> pyneat.GenerationRequest:
        request = pyneat.GenerationRequest()
        request.system_prompt = self.system_prompt
        request.prompt = self.user_prompt
        # pyneat reads a list of HxWx3 uint8 arrays as RGB images.
        request.images = [rgb]
        request.max_new_tokens = self.max_tokens
        return request

    def describe_crop(self, crop: Image) -> None:
        started = time.monotonic()
        try:
            rgb = cv2.cvtColor(bgr_pixels(crop), cv2.COLOR_BGR2RGB)
            text = self.model.run(self.generation_request(rgb)).text.strip()
            if not text:
                raise ValueError("the model returned no text")
        except (RuntimeError, ValueError) as error:
            # One crop without a description does not stop the node.
            self.get_logger().error(f"no description: {error}")
            return
        # The crop's header, unchanged, so a subscriber can find the detections it belongs to.
        result = stamped_json(crop.header, json.dumps({"description": text}, ensure_ascii=False))
        self.publisher.publish(String(data=result))
        self.described += 1
        print(f"described in {time.monotonic() - started:.1f} s: {text}", flush=True)


def main() -> int:
    # First, so a stop signal while the model loads ends the node in order too.
    stop = stop_on_signals()
    args = parse_args(remove_ros_args(sys.argv)[1:])
    config = Config.load(args.config)
    model = vision_language_model(config)

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = VlmNode(config, model)
    print(f"genai={config.string('genai.model_dir')}", flush=True)
    try:
        # A signal during a generation only sets the flag, so the callback still publishes.
        while not stop.is_set():
            rclpy.spin_once(node, timeout_sec=0.1)
    finally:
        node.destroy_node()
        rclpy.shutdown()

    print(f"described={node.described}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:  # noqa: BLE001 - report the cause in one line, not a traceback
        print(f"[ERR] {error}", file=sys.stderr)
        sys.exit(1)
