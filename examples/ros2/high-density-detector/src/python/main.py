"""Detect objects on many RTSP streams with one shared YOLO26 model, as a ROS 2 node.

Every stream's detections go to its ROS topic, /stream<i>/detections, and to Insight with its video.
"""

from __future__ import annotations

import argparse
import sys
import threading
from pathlib import Path

import pyneat
import rclpy
from rclpy.node import Node
from rclpy.publisher import Publisher
from rclpy.signals import SignalHandlerOptions
from rclpy.utilities import remove_ros_args
from std_msgs.msg import Header, String

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "common" / "config.yaml"

# The helpers the examples share live in <apps root>/support/python.
for apps_root in Path(__file__).resolve().parents:
    if (apps_root / "support" / "python" / "sima_examples").is_dir():
        sys.path.insert(0, str(apps_root / "support" / "python"))
        break
else:
    raise SystemExit("support/python not found above this example; reinstall the Apps package")

from sima_examples import detection_egress
from sima_examples.config import Config
from sima_examples.labels import load_labels
from sima_examples.ros_messages import stamped_json
from sima_examples.rtsp_probe import RtspStreamInfo, probe_rtsp_streams
from sima_examples.stop_signals import stop_on_signals

RTSP_CODECS = {"h264": pyneat.RtspCodec.H264, "h265": pyneat.RtspCodec.H265}
DECODE_TYPES = {"h264": pyneat.SimaDecodeType.H264, "h265": pyneat.SimaDecodeType.H265}
PULL_TIMEOUT_MS = 100
# Results kept per topic while they are delivered, with ROS's default reliable QoS.
DETECTIONS_DEPTH = 10


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser.parse_args(argv)


def model_options(config: Config, max_detections: int) -> pyneat.ModelOptions:
    options = pyneat.ModelOptions()
    options.verbose = pyneat.VerboseOptions.quiet()
    options.preprocess.kind = pyneat.InputKind.Image
    options.preprocess.color_convert.input_format = pyneat.PreprocessColorFormat.NV12
    options.preprocess.preset = pyneat.NormalizePreset.COCO_YOLO
    options.decode_type = pyneat.BoxDecodeType.YoloV26
    options.score_threshold = config.number("inference.min_score")
    options.nms_iou_threshold = config.number("inference.nms_iou")
    options.top_k = max_detections
    return options


def detection_output_options(config: Config) -> pyneat.OutputOptions:
    depth = config.integer("inference.queue_depth")
    return pyneat.OutputOptions() if depth == -1 else pyneat.OutputOptions.every_frame(depth)


def detector_graph(model: pyneat.Model, config: Config) -> pyneat.Graph:
    """The model every stream shares: "detector_frame" input -> model -> "detections" output."""
    frames = pyneat.Graph()
    frames.add(pyneat.nodes.input("detector_frame", model.input_appsrc_options(False)))

    detections = pyneat.Graph()
    detections.add(pyneat.nodes.output("detections", detection_output_options(config)))

    model_graph = model.graph()
    graph = pyneat.Graph()
    graph.connect(frames, model_graph)
    graph.connect(model_graph, detections)
    return graph


def rtsp_options(
    config: Config, url: str, stream: RtspStreamInfo
) -> pyneat.RtspEncodedInputOptions:
    options = pyneat.RtspEncodedInputOptions()
    options.url = url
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
    """Hardware decode to NV12 frames at the stream's size, ending at "detector_frame"."""
    decode = pyneat.SimaDecodeOptions()
    decode.type = config.choice("input.codec", DECODE_TYPES)
    decode.decoder_name = "decoder"
    decode.next_element = "DSP"
    decode.dec_width = stream.width
    decode.dec_height = stream.height
    decode.num_buffers = config.integer("input.decoder_buffers")
    decode.input_buffers = 2
    decode.decoder_tuning = "throughput-low-latency"
    decode.memory_opt = True
    graph = pyneat.Graph("decoder")
    graph.add(pyneat.nodes.sima_decode(decode))
    graph.add(
        pyneat.nodes.caps_raw(
            "NV12",
            stream.width,
            stream.height,
            config.integer("input.fps"),
        )
    )
    graph.add(pyneat.nodes.output("detector_frame"))
    return graph


def stream_id(index: int) -> str:
    return f"stream{index}"


def detector_link(config: Config, index: int) -> pyneat.GraphLinkOptions:
    """Feed the shared model the latest frame of each stream, with bounded frames in flight."""
    link = pyneat.GraphLinkOptions()
    link.policy = pyneat.GraphLinkPolicy.RealtimeLatestByStream
    link.stream_id = stream_id(index)
    link.max_inflight_per_stream = config.integer("inference.max_inflight_per_stream")
    link.max_inflight_total = config.integer("inference.max_inflight_total")
    return link


def video_options(config: Config, index: int) -> pyneat.VideoSenderOptions:
    """Send the encoded stream to Insight unchanged, on video port base + index."""
    options = pyneat.VideoSenderOptions.passthrough(config.choice("input.codec", RTSP_CODECS))
    options.host = config.string("output.insight.host")
    options.channel = index
    options.video_port_base = config.integer("output.insight.video_port_base")
    return options


def metadata_options(config: Config, index: int) -> pyneat.MetadataSenderOptions:
    options = pyneat.MetadataSenderOptions()
    options.host = config.string("output.insight.host")
    options.channel = index
    options.metadata_port_base = config.integer("output.insight.metadata_port_base")
    return options


def graph_options(config: Config) -> pyneat.GraphOptions:
    options = pyneat.GraphOptions()
    options.advanced_execution.internal_queue_depth = config.integer("inference.internal_queue_depth")
    return options


def run_options(config: Config) -> pyneat.RunOptions:
    options = pyneat.RunOptions()
    options.preset = pyneat.RunPreset.Realtime
    options.queue_depth = config.integer("inference.queue_depth")
    options.output_memory = pyneat.OutputMemory.ZeroCopy
    return options


def decode_boxes(sample: pyneat.Sample, stream: RtspStreamInfo, max_detections: int) -> list:
    """The boxes in a detections sample, whose first tensor is the BBOX payload."""
    if sample.kind == pyneat.SampleKind.TensorSet and sample.tensors:
        bbox = sample.tensors[0]
    elif sample.kind == pyneat.SampleKind.Tensor:
        bbox = sample.tensor
    else:
        raise RuntimeError(f"expected a BBOX tensor, got {sample.kind}")
    result = pyneat.detections.decode_bbox_tensor(
        bbox, stream.width, stream.height, max_detections, strict=True
    )
    return result.boxes


def send_detections(
    run: pyneat.Run,
    node: Node,
    publishers: list[Publisher],
    metadata_senders: list[pyneat.MetadataSender],
    streams: list[RtspStreamInfo],
    labels: list[str],
    max_detections: int,
    stop: threading.Event,
) -> None:
    """Send every detections sample to its stream's Insight channel and ROS topic until a stop
    signal."""
    message = String()
    while not stop.is_set():
        sample = run.pull("detections", PULL_TIMEOUT_MS)
        if sample is None:
            # Core candidate: Python pull() has no PullStatus, so None is a timeout or a closed
            # output. With one output, can_pull() tells them apart on a Core with core#1431.
            if run.last_error() or not run.running() or not run.can_pull():
                detail = run.last_error()
                raise RuntimeError(
                    "detections output closed unexpectedly" + (f": {detail}" if detail else "")
                )
            continue

        # With one source, Core names the sample after the decoder instead of the stream.
        index = 0
        if len(metadata_senders) > 1:
            index = int(sample.stream_id.removeprefix("stream"))
        stream = streams[index]
        payload = detection_egress.serialize(
            decode_boxes(sample, stream, max_detections),
            labels,
            stream.width,
            stream.height,
            detection_egress.frame_metadata(sample, index),
        )
        # A nonblocking send drops the message while the socket buffer is full; the drops are
        # counted in the sender's stats and reported when the run ends. Any other failure raises.
        metadata_senders[index].send_raw_json(payload)
        if publishers[index].get_subscription_count():
            header = Header(stamp=node.get_clock().now().to_msg(), frame_id=stream_id(index))
            message.data = stamped_json(header, payload)
            publishers[index].publish(message)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = Config.load(args.config)
    sources = config.string_list("input.source")
    # Each stream's frame size and rate: the configured values, and a probe's for each 0.
    streams = probe_rtsp_streams(
        sources,
        config.boolean("input.rtsp.tcp"),
        RtspStreamInfo(
            config.integer("input.width"),
            config.integer("input.height"),
            config.integer("input.fps"),
        ),
    )
    labels = load_labels(Path(config.string("model.labels")))
    model_path = args.config.resolve().parent / config.string("model.path")
    # Used by both the model and the box decode.
    max_detections = config.integer("inference.max_detections")
    model = pyneat.Model(str(model_path), model_options(config, max_detections))
    detector = detector_graph(model, config)

    graph = pyneat.Graph(options=graph_options(config))
    metadata_senders = []
    for index, url in enumerate(sources):
        rtsp = pyneat.groups.rtsp_encoded_input(rtsp_options(config, url, streams[index]))
        decoder = decoder_graph(config, streams[index])
        graph.connect(rtsp, decoder)
        graph.connect(decoder, detector, detector_link(config, index))
        if config.boolean("output.video_enabled"):
            graph.connect(rtsp, pyneat.groups.video_sender(video_options(config, index)))
        metadata_senders.append(pyneat.MetadataSender(metadata_options(config, index)))
    print(
        f"streams={len(sources)} insight={config.string('output.insight.host')} "
        f"video_ports={config.integer('output.insight.video_port_base')}+ "
        f"metadata_ports={config.integer('output.insight.metadata_port_base')}+"
    )

    # The signal handlers are the example's, so a result in progress is still published.
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    # This node never spins, so it offers no parameter services, which would never answer.
    node = rclpy.create_node("detector", start_parameter_services=False)
    publishers = [
        node.create_publisher(String, f"{stream_id(index)}/detections", DETECTIONS_DEPTH)
        for index in range(len(sources))
    ]

    stop = stop_on_signals()
    run = graph.build(run_options(config))
    try:
        send_detections(
            run,
            node,
            publishers,
            metadata_senders,
            streams,
            labels,
            max_detections,
            stop,
        )
    finally:
        run.close()
        rclpy.shutdown()

    for index, sender in enumerate(metadata_senders):
        if sender.stats().send_failures:
            print(
                f"stream {index}: {sender.stats().send_failures} metadata messages dropped"
            )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(remove_ros_args(sys.argv)[1:]))
    except Exception as error:  # noqa: BLE001 - report the cause in one line, not a traceback
        print(f"[ERR] {error}", file=sys.stderr)
        sys.exit(1)
