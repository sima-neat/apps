"""Segment the objects in ROS 2 images with YOLO26 and publish their outlines.

`ros2 param set /yolo enabled false` puts the node on standby while the application runs.
"""

from __future__ import annotations

import argparse
import json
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
from std_msgs.msg import String

# The helpers the examples share live in <apps root>/support/python.
for apps_root in Path(__file__).resolve().parents:
    if (apps_root / "support" / "python" / "sima_examples").is_dir():
        sys.path.insert(0, str(apps_root / "support" / "python"))
        break
else:
    raise SystemExit("support/python not found above this example; reinstall the Apps package")

from sima_examples import segmentation_egress
from sima_examples.config import Config, lookup
from sima_examples.labels import load_labels
from sima_examples.ros_messages import bgr_pixels, stamped_json
from sima_examples.stop_signals import stop_on_signals
from utils.views import draw_segments

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "common" / "config.yaml"
INSIGHT_CHANNEL = 0
# A new image replaces one that still waits while the model runs. A best effort subscriber
# receives from every camera driver, reliable or not.
NEWEST_IMAGE = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser.parse_args(argv)


def model_options(config: Config) -> pyneat.ModelOptions:
    """Letterbox each BGR image onto the model input and decode the instances on the device."""
    options = pyneat.ModelOptions()
    options.preprocess.kind = pyneat.InputKind.Image
    options.preprocess.color_convert.input_format = pyneat.PreprocessColorFormat.BGR
    options.preprocess.preset = pyneat.NormalizePreset.COCO_YOLO
    options.decode_type = pyneat.BoxDecodeType.YoloV26Seg
    options.score_threshold = config.number("inference.min_score")
    options.nms_iou_threshold = config.number("inference.nms_iou")
    options.top_k = config.integer("inference.max_detections")
    return options


def video_options(config: Config) -> pyneat.VideoSenderOptions:
    """Encode the drawn images as H.264 and send them to Insight."""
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


class YoloNode(Node):
    """Subscribes to image while the parameter enabled is true, and publishes yolo/segments."""

    def __init__(self, config: Config, model: pyneat.Model, labels: list[str]) -> None:
        super().__init__("yolo")
        self.config = config
        self.model = model
        self.labels = labels
        self.max_detections = config.integer("inference.max_detections")
        self.view_run = None
        self.view_shape = None
        self.processed = 0
        self.publisher = self.create_publisher(String, "yolo/segments", 10)
        self.subscription = None
        # Declared with a bool, so ROS refuses a value of another type.
        self.declare_parameter("enabled", True)
        self.add_post_set_parameters_callback(lambda _: self.apply_enabled())
        self.apply_enabled()

    def apply_enabled(self) -> None:
        """Subscribe only while enabled, so a node on standby receives no images."""
        enabled = self.get_parameter("enabled").value
        if enabled and self.subscription is None:
            self.subscription = self.create_subscription(
                Image, "image", self.segment_image, NEWEST_IMAGE
            )
        elif not enabled and self.subscription is not None:
            self.destroy_subscription(self.subscription)
            self.subscription = None
        print(f"yolo {'enabled' if enabled else 'on standby'}", flush=True)

    def segment_image(self, image: Image) -> None:
        bgr = bgr_pixels(image)
        height, width = bgr.shape[:2]
        tensor = pyneat.Tensor.from_numpy(bgr, copy=True, image_format=pyneat.PixelFormat.BGR)
        segments = []
        for decoded in pyneat.decode_segmentation(
            self.model.run([tensor]),
            clamp_to=(width, height),
            top_k=self.max_detections,
            strict=True,
        ):
            segments += segmentation_egress.decoded_segments(decoded, self.labels, width, height)
        text = json.dumps({"segments": segments}, separators=(",", ":"))
        self.publisher.publish(String(data=stamped_json(image.header, text)))
        self.processed += 1

        draw_segments(bgr, segments)
        self.show(bgr)

    def show(self, view: np.ndarray) -> None:
        # A ROS image brings its size with it, so the graph starts with the first one.
        if self.view_run is None:
            self.view_run = start_view(self.config, view)
            self.view_shape = view.shape
        if view.shape != self.view_shape:
            raise RuntimeError(
                f"the image size changed from {self.view_shape[1]}x{self.view_shape[0]} to "
                f"{view.shape[1]}x{view.shape[0]}; the camera must keep one size"
            )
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
    segmenter = lookup("model.id", "segmenter", models)
    labels = load_labels(Path(segmenter.string("labels")))
    model_path = args.config.absolute().parent / segmenter.string("path")
    model = pyneat.Model(str(model_path), model_options(config))
    # The first run takes the model's accelerator memory, for images of any size. Taken here, it
    # is there when the node is switched on, also after the VLM has loaded.
    blank = np.zeros((480, 640, 3), np.uint8)
    model.run([pyneat.Tensor.from_numpy(blank, copy=True, image_format=pyneat.PixelFormat.BGR)])

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = YoloNode(config, model, labels)
    print("yolo ready", flush=True)
    try:
        while not stop.is_set():
            rclpy.spin_once(node, timeout_sec=0.1)
    finally:
        node.close()
        rclpy.shutdown()

    print(f"yolo stopped: {node.processed} images segmented", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:  # noqa: BLE001 - report the cause in one line, not a traceback
        print(f"[ERR] {error}", file=sys.stderr)
        sys.exit(1)
