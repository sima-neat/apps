"""Estimate the depth of ROS 2 images with Depth Anything 3 and publish it as an image.

The node starts on standby. `ros2 param set /depth enabled true` switches it on while the
application runs.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pyneat
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.signals import SignalHandlerOptions
from rclpy.utilities import remove_ros_args
from sensor_msgs.msg import Image

# The helpers the examples share live in <apps root>/support/python.
for apps_root in Path(__file__).resolve().parents:
    if (apps_root / "support" / "python" / "sima_examples").is_dir():
        sys.path.insert(0, str(apps_root / "support" / "python"))
        break
else:
    raise SystemExit("support/python not found above this example; reinstall the Apps package")

from sima_examples.config import Config, lookup
from sima_examples.ros_messages import bgr_pixels, write_image
from sima_examples.stop_signals import stop_on_signals
from utils.views import color_depth

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "common" / "config.yaml"
INSIGHT_CHANNEL = 1
# A new image replaces one that still waits while the model runs. A best effort subscriber
# receives from every camera driver, reliable or not.
NEWEST_IMAGE = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser.parse_args(argv)


def model_options() -> pyneat.ModelOptions:
    """BGR images of any size: scaled to cover the model input, its center cut out, and
    normalized as for ImageNet."""
    options = pyneat.ModelOptions()
    options.preprocess.kind = pyneat.InputKind.Image
    options.preprocess.color_convert.input_format = pyneat.PreprocessColorFormat.BGR
    options.preprocess.resize.mode = pyneat.ResizeMode.Crop
    # Antialiased, so an image much larger than the model input does not alias when shrunk.
    options.preprocess.resize.interpolation = pyneat.ResizeInterpolation.BilinearAntialiased
    options.preprocess.preset = pyneat.NormalizePreset.ImageNet
    return options


def video_options(config: Config) -> pyneat.VideoSenderOptions:
    """Encode the colored depth as H.264 and send it to Insight."""
    options = pyneat.VideoSenderOptions.from_raw(pyneat.SimaEncodeOptions())
    options.host = config.string("output.insight.host")
    options.video_port_base = config.integer("output.insight.video_port_base")
    options.channel = INSIGHT_CHANNEL
    return options


def view_tensor(view: np.ndarray) -> pyneat.Tensor:
    return pyneat.Tensor.from_numpy(
        view, copy=True, image_format=pyneat.PixelFormat.BGR, memory=pyneat.TensorMemory.CPU
    )


def start_view(config: Config, view: np.ndarray) -> pyneat.Run:
    """Start the graph that sends images of this view's size to Insight."""
    source = pyneat.InputOptions()
    source.payload_type = pyneat.PayloadType.Image
    source.format = pyneat.Format.BGR
    source.height, source.width, source.depth = view.shape
    source.fps_n = 30  # The rate the encoder plans its bitrate for, not a limit.
    graph = pyneat.Graph()
    graph.add(pyneat.nodes.input(source))
    graph.add(pyneat.groups.video_sender(video_options(config)))
    options = pyneat.RunOptions()
    options.preset = pyneat.RunPreset.Realtime
    return graph.build([view_tensor(view)], options)


class DepthNode(Node):
    """Subscribes to image while the parameter enabled is true, and publishes depth/image."""

    def __init__(self, config: Config, model: pyneat.Model) -> None:
        super().__init__("depth")
        self.config = config
        self.model = model
        self.view_run = None
        self.processed = 0
        self.publisher = self.create_publisher(Image, "depth/image", 1)
        self.subscription = None
        # Declared with a bool, so ROS refuses a value of another type.
        self.declare_parameter("enabled", False)
        self.add_post_set_parameters_callback(lambda _: self.apply_enabled())
        self.apply_enabled()

    def apply_enabled(self) -> None:
        """Subscribe only while enabled, so a node on standby receives no images."""
        enabled = self.get_parameter("enabled").value
        if enabled and self.subscription is None:
            self.subscription = self.create_subscription(
                Image, "image", self.estimate_depth, NEWEST_IMAGE
            )
        elif not enabled and self.subscription is not None:
            self.destroy_subscription(self.subscription)
            self.subscription = None
        print(f"depth {'enabled' if enabled else 'on standby'}", flush=True)

    def estimate_depth(self, image: Image) -> None:
        tensor = pyneat.Tensor.from_numpy(
            bgr_pixels(image), copy=True, image_format=pyneat.PixelFormat.BGR
        )
        outputs = self.model.run([tensor])
        if len(outputs) != 2:
            raise ValueError(f"expected depth and depth_conf outputs, got {len(outputs)} tensors")
        # Height x width, without the model's size-1 axes.
        depth = np.squeeze(outputs[0].to_numpy(copy=False)).astype(np.float32)
        result = Image(header=image.header)
        write_image(result, depth, "32FC1")
        self.publisher.publish(result)
        self.processed += 1

        self.show(color_depth(depth))

    def show(self, view: np.ndarray) -> None:
        if self.view_run is None:
            self.view_run = start_view(self.config, view)
        # Unlike push(), try_push() never waits: a full queue drops its oldest view.
        if not self.view_run.try_push([view_tensor(view)]):
            raise RuntimeError(f"the Insight view stopped: {self.view_run.last_error()}")

    def close(self) -> None:
        if self.view_run is not None:
            self.view_run.close()
        self.destroy_node()


def main() -> int:
    # First, so a stop signal while the model loads ends the node in order too.
    stop = stop_on_signals()
    # OpenCV would spread each short job over every CPU core, which costs more than it saves.
    cv2.setNumThreads(1)
    args = parse_args(remove_ros_args(sys.argv)[1:])
    config = Config.load(args.config)
    models = {entry.string("id"): entry for entry in config.mapping_list("model")}
    depth = lookup("model.id", "depth", models)
    model_path = args.config.absolute().parent / depth.string("path")
    model = pyneat.Model(str(model_path), model_options())
    # The first run takes the model's accelerator memory, for images of any size. Taken here, it
    # is there when the node is switched on, also after the VLM has loaded.
    blank = np.zeros((480, 640, 3), np.uint8)
    model.run([pyneat.Tensor.from_numpy(blank, copy=True, image_format=pyneat.PixelFormat.BGR)])

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = DepthNode(config, model)
    print("depth ready", flush=True)
    try:
        while not stop.is_set():
            rclpy.spin_once(node, timeout_sec=0.1)
    finally:
        node.close()
        rclpy.shutdown()

    print(f"depth stopped: {node.processed} images processed", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:  # noqa: BLE001 - report the cause in one line, not a traceback
        print(f"[ERR] {error}", file=sys.stderr)
        sys.exit(1)
