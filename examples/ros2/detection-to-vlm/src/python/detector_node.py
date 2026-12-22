"""Detect objects on one RTSP stream with YOLO26 and publish the results on ROS 2 topics.

One Neat graph decodes the stream, runs the model, and sends the video to Insight. ROS carries
each frame's boxes as text and, every few seconds, one small crop for vlm_node.py.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pyneat
import rclpy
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

from sima_examples import detection_egress
from sima_examples.config import Config
from sima_examples.crop import crop_box
from sima_examples.labels import load_labels
from sima_examples.nv12 import nv12_to_bgr
from sima_examples.ros_messages import stamped_json, write_image
from sima_examples.rtsp_probe import RtspStreamInfo, probe_rtsp_stream_info
from sima_examples.stop_signals import stop_on_signals
from utils.crop_picker import CropPicker

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "common" / "config.yaml"
RTSP_CODECS = {"h264": pyneat.RtspCodec.H264, "h265": pyneat.RtspCodec.H265}
DECODE_TYPES = {"h264": pyneat.SimaDecodeType.H264, "h265": pyneat.SimaDecodeType.H265}
PULL_TIMEOUT_MS = 100
# The joined output: one frame paired with the detections found in it.
OUTPUT_NAME = "frame_with_detections"
# Results kept while they are delivered, with ROS's default reliable QoS.
DETECTIONS_DEPTH = 10
# Only the newest crop is kept, also for a subscriber that starts later.
NEWEST_VALUE_QOS = QoSProfile(
    depth=1,
    reliability=ReliabilityPolicy.RELIABLE,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
)


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser.parse_args(argv)


def rtsp_options(config: Config, stream: RtspStreamInfo) -> pyneat.RtspEncodedInputOptions:
    options = pyneat.RtspEncodedInputOptions()
    options.url = config.string("input.source")
    options.codec = config.choice("input.codec", RTSP_CODECS)
    options.tcp = config.boolean("input.rtsp.tcp")
    options.latency_ms = config.integer("input.rtsp.latency_ms")
    options.source_fps = config.integer("input.fps")
    options.auto_caps_from_stream = options.source_fps == 0
    if options.codec == pyneat.RtspCodec.H264:
        options.fallback_h264_width = stream.width
        options.fallback_h264_height = stream.height
        options.fallback_h264_fps = stream.fps
    return options


def decoder_graph(config: Config, stream: RtspStreamInfo) -> pyneat.Graph:
    """Hardware decode to NV12 frames at the stream's size."""
    decode = pyneat.SimaDecodeOptions()
    decode.type = config.choice("input.codec", DECODE_TYPES)
    decode.dec_width = stream.width
    decode.dec_height = stream.height
    graph = pyneat.Graph("decoder")
    graph.add(pyneat.nodes.sima_decode(decode))
    return graph


def model_options(
    config: Config, stream: RtspStreamInfo, max_detections: int
) -> pyneat.ModelOptions:
    options = pyneat.ModelOptions()
    options.preprocess.kind = pyneat.InputKind.Image
    options.preprocess.color_convert.input_format = pyneat.PreprocessColorFormat.NV12
    options.preprocess.input_max_width = stream.width
    options.preprocess.input_max_height = stream.height
    options.preprocess.preset = pyneat.NormalizePreset.COCO_YOLO
    options.decode_type = pyneat.BoxDecodeType.YoloV26
    options.score_threshold = config.number("inference.min_score")
    options.nms_iou_threshold = config.number("inference.nms_iou")
    options.top_k = max_detections
    return options


def detector_graph(model: pyneat.Model) -> pyneat.Graph:
    """The "detector" branch -> YOLO26 -> "detections" output."""
    frames = pyneat.Graph()
    frames.add(pyneat.nodes.input("detector"))
    detections = pyneat.Graph()
    detections.add(pyneat.nodes.output("detections"))
    model_graph = model.graph()
    graph = pyneat.Graph("detector")
    graph.connect(frames, model_graph)
    graph.connect(model_graph, detections)
    return graph


def newest_frame_link() -> pyneat.GraphLinkOptions:
    """Hand over the newest decoded frame, so a slow model cannot hold back the stream."""
    link = pyneat.GraphLinkOptions()
    link.policy = pyneat.GraphLinkPolicy.RealtimeLatestByStream
    return link


def video_options(config: Config) -> pyneat.VideoSenderOptions:
    """Send the encoded stream to Insight unchanged."""
    options = pyneat.VideoSenderOptions.passthrough(config.choice("input.codec", RTSP_CODECS))
    options.host = config.string("output.insight.host")
    options.video_port_base = config.integer("output.insight.video_port_base")
    return options


def metadata_options(config: Config) -> pyneat.MetadataSenderOptions:
    options = pyneat.MetadataSenderOptions()
    options.host = config.string("output.insight.host")
    options.metadata_port_base = config.integer("output.insight.metadata_port_base")
    return options


def run_options() -> pyneat.RunOptions:
    options = pyneat.RunOptions()
    options.preset = pyneat.RunPreset.Realtime
    options.output_memory = pyneat.OutputMemory.ZeroCopy
    return options


def field_tensor(sample: pyneat.Sample, label: str) -> pyneat.Tensor:
    """The first tensor of the field `label` of a joined sample."""
    # Core candidate: pyneat has no tensors_from_sample, so a field's tensors are read by hand.
    field = next((field for field in sample.fields if field.stream_label == label), None)
    if field is None:
        raise RuntimeError(f"the joined sample has no {label} field")
    return field.tensor if field.kind == pyneat.SampleKind.Tensor else field.tensors[0]


def check_output_open(run: pyneat.Run) -> None:
    """Raise when a pull returned nothing because the output closed, not because it timed out."""
    # Core candidate: Python pull() has no PullStatus, so None is a timeout or a closed output.
    if run.last_error() or not run.running() or not run.can_pull():
        detail = run.last_error()
        raise RuntimeError(f"{OUTPUT_NAME} output closed" + (f": {detail}" if detail else ""))


def main() -> int:
    # First, so a stop signal while the model loads ends the node in order too.
    stop = stop_on_signals()
    args = parse_args(remove_ros_args(sys.argv)[1:])
    config = Config.load(args.config)
    stream = probe_rtsp_stream_info(
        config.string("input.source"),
        config.boolean("input.rtsp.tcp"),
        RtspStreamInfo(
            config.integer("input.width"),
            config.integer("input.height"),
            config.integer("input.fps"),
        ),
    )
    labels = load_labels(Path(config.string("model.labels")))
    crop_picker = CropPicker(
        config.choice("app.crop_label", {label: index for index, label in enumerate(labels)}),
        config.number("app.crop_interval_seconds"),
    )
    # Used by both the model and the box decode.
    max_detections = config.integer("inference.max_detections")
    model_path = args.config.absolute().parent / config.string("model.path")
    model = pyneat.Model(str(model_path), model_options(config, stream, max_detections))

    graph = pyneat.Graph()
    rtsp = pyneat.groups.rtsp_encoded_input(rtsp_options(config, stream))
    decoder = decoder_graph(config, stream)
    video = pyneat.groups.video_sender(video_options(config))
    # Each frame goes to the model and to the host, and Combine pairs the two again by frame ID.
    decoded = pyneat.graphs.branch("decoded", ["detector", "frame"])
    detector = detector_graph(model)
    joined = pyneat.graphs.combine(["frame", "detections"], OUTPUT_NAME)
    graph.connect(rtsp, video)
    graph.connect(rtsp, decoder)
    graph.connect(decoder, decoded, newest_frame_link())
    graph.connect(decoded, detector)
    graph.connect(decoded, joined)
    graph.connect(detector, joined)
    metadata_sender = pyneat.MetadataSender(metadata_options(config))

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    # The node never spins, so it offers no parameter services that would never answer.
    node = rclpy.create_node("detector", start_parameter_services=False)
    detections_publisher = node.create_publisher(String, "detections", DETECTIONS_DEPTH)
    crop_publisher = node.create_publisher(Image, "crop", NEWEST_VALUE_QOS)

    run = graph.build(run_options())
    print(
        f"stream={stream.width}x{stream.height}@{stream.fps} "
        f"insight={config.string('output.insight.host')} "
        f"video={config.integer('output.insight.video_port_base')} "
        f"metadata={config.integer('output.insight.metadata_port_base')}",
        flush=True,
    )
    frames = crops = 0
    try:
        while not stop.is_set():
            sample = run.pull(OUTPUT_NAME, PULL_TIMEOUT_MS)
            if sample is None:
                check_output_open(run)
                continue
            # One header for the frame's boxes and its crop, so a subscriber can match them.
            header = Header(stamp=node.get_clock().now().to_msg(), frame_id="camera")
            boxes = pyneat.detections.decode_bbox_tensor(
                field_tensor(sample, "detections"),
                stream.width,
                stream.height,
                max_detections,
                strict=True,
            ).boxes
            message = detection_egress.serialize(
                boxes,
                labels,
                stream.width,
                stream.height,
                detection_egress.frame_metadata(sample, 0),
            )
            # A nonblocking send drops the message while the socket buffer is full.
            metadata_sender.send_raw_json(message)
            detections_publisher.publish(String(data=stamped_json(header, message)))
            frames += 1
            if frames == 1:
                # The first frame took the detector's accelerator memory, so the VLM can load now.
                print("detector ready", flush=True)

            box = crop_picker.pick(boxes, time.monotonic())
            if box is not None:
                crop = crop_box(nv12_to_bgr(field_tensor(sample, "frame")), box)
                if crop is not None:
                    image = Image(header=header)
                    write_image(image, crop, "bgr8")
                    crop_publisher.publish(image)
                    crops += 1
            # A zero-copy sample holds its decoded frame, so release it before the next pull.
            del sample
    finally:
        run.close()
        node.destroy_node()
        rclpy.shutdown()

    print(f"frames={frames} crops={crops}", flush=True)
    if metadata_sender.stats().send_failures:
        print(f"{metadata_sender.stats().send_failures} metadata messages dropped", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:  # noqa: BLE001 - report the cause in one line, not a traceback
        print(f"[ERR] {error}", file=sys.stderr)
        sys.exit(1)
