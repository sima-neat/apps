"""Track objects on up to four RTSP streams with one shared YOLO26 model and ByteTrack per class.

Every stream's video and its tracks, each with a stable ID, go to Insight, one channel per
stream.
"""

from __future__ import annotations

import argparse
import sys
import threading
from pathlib import Path

import pyneat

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
from sima_examples.rtsp_probe import RtspStreamInfo, probe_rtsp_streams
from sima_examples.stop_signals import stop_on_signals
from utils import tracker

RTSP_CODECS = {"h264": pyneat.RtspCodec.H264, "h265": pyneat.RtspCodec.H265}
DECODE_TYPES = {"h264": pyneat.SimaDecodeType.H264, "h265": pyneat.SimaDecodeType.H265}
PULL_TIMEOUT_MS = 100
QUEUE_DEPTH = 4  # Detections waiting for the tracker, and the run's queue depth.


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser.parse_args(argv)


def model_options(
    config: Config, stream: RtspStreamInfo, max_detections: int
) -> pyneat.ModelOptions:
    """YOLO26 on the decoded NV12 frames of every stream, which all have the size of `stream`."""
    options = pyneat.ModelOptions()
    options.preprocess.kind = pyneat.InputKind.Image
    options.preprocess.enable = pyneat.AutoFlag.On
    options.preprocess.color_convert.input_format = pyneat.PreprocessColorFormat.NV12
    # Lets streams above Core's 1920x1080 default in.
    options.preprocess.input_max_width = stream.width
    options.preprocess.input_max_height = stream.height
    options.preprocess.preset = pyneat.NormalizePreset.COCO_YOLO
    options.decode_type = pyneat.BoxDecodeType.YoloV26
    options.score_threshold = config.number("inference.min_score")
    options.nms_iou_threshold = config.number("inference.nms_iou")
    options.top_k = max_detections
    return options


def detector_graph(model: pyneat.Model) -> pyneat.Graph:
    """The model every stream shares: "detector_frame" input -> model -> "detections" output."""
    frames = pyneat.Graph()
    frames.add(pyneat.nodes.input("detector_frame", model.input_appsrc_options(False)))

    detections = pyneat.Graph()
    detections.add(
        pyneat.nodes.output("detections", pyneat.OutputOptions.every_frame(QUEUE_DEPTH))
    )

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
    decode.dec_width = stream.width
    decode.dec_height = stream.height
    decode.dec_fps = stream.fps
    graph = pyneat.Graph("decoder")
    graph.add(pyneat.nodes.sima_decode(decode))
    graph.add(
        pyneat.nodes.caps_raw("NV12", stream.width, stream.height, config.integer("input.fps"))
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


def run_options() -> pyneat.RunOptions:
    options = pyneat.RunOptions()
    options.preset = pyneat.RunPreset.Realtime
    options.queue_depth = QUEUE_DEPTH
    options.output_memory = pyneat.OutputMemory.ZeroCopy
    return options


def class_settings(config: Config, labels: list[str]) -> list[tracker.ClassSettings]:
    """The tracker settings of each class under app.tracking.classes."""
    class_ids = {label: class_id for class_id, label in enumerate(labels)}
    return [
        tracker.ClassSettings(
            class_id=entry.choice("class", class_ids),
            high_score_threshold=entry.number("high_score_threshold"),
            low_score_threshold=entry.number("low_score_threshold"),
            new_track_threshold=entry.number("new_track_threshold"),
            match_iou_threshold=entry.number("match_iou_threshold"),
            low_match_iou_threshold=entry.number("low_match_iou_threshold"),
            max_missing_frames=entry.integer("max_missing_frames"),
            min_confirmed_hits=entry.integer("min_confirmed_hits"),
            position_noise=entry.number("position_noise"),
            velocity_noise=entry.number("velocity_noise"),
        )
        for entry in config.mapping_list("app.tracking.classes")
    ]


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


def send_tracks(
    run: pyneat.Run,
    trackers: list[tracker.MultiClassTracker],
    metadata_senders: list[pyneat.MetadataSender],
    streams: list[RtspStreamInfo],
    labels: list[str],
    max_detections: int,
    frames: int,
    stop: threading.Event,
) -> list[int]:
    """Track every detections sample and send the tracks to its stream's Insight channel, until
    every stream has tracked inference.frames frames (0: no limit) or a stop signal; return the
    frames tracked per stream."""
    tracked = [0] * len(trackers)
    while not stop.is_set() and (frames == 0 or min(tracked) < frames):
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
        if len(trackers) > 1:
            index = int(sample.stream_id.removeprefix("stream"))
        if frames and tracked[index] >= frames:
            continue
        stream = streams[index]
        # The tracker counts frames, so a lost track ages by the frames it misses.
        tracks = trackers[index].update(
            decode_boxes(sample, stream, max_detections), tracked[index]
        )
        tracked[index] += 1
        payload = detection_egress.serialize_tracks(
            tracks,
            labels,
            stream.width,
            stream.height,
            detection_egress.frame_metadata(sample, index),
        )
        # A nonblocking send drops the message while the socket buffer is full; the drops are
        # counted in the sender's stats and reported when the run ends. Any other failure raises.
        metadata_senders[index].send_raw_json(payload)
    return tracked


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
    settings = class_settings(config, labels)
    model_path = args.config.resolve().parent / config.string("model.path")
    # Used by both the model and the box decode.
    max_detections = config.integer("inference.max_detections")
    model = pyneat.Model(str(model_path), model_options(config, streams[0], max_detections))
    detector = detector_graph(model)

    graph = pyneat.Graph()
    metadata_senders = []
    for index, url in enumerate(sources):
        rtsp = pyneat.groups.rtsp_encoded_input(rtsp_options(config, url, streams[index]))
        decoder = decoder_graph(config, streams[index])
        graph.connect(rtsp, decoder)
        graph.connect(decoder, detector, detector_link(config, index))
        if config.boolean("output.video_enabled"):
            # A plain link sends every encoded frame, so each tracking message has its frame in
            # Insight; a realtime link would drop frames in a burst and leave their tracks unshown.
            graph.connect(rtsp, pyneat.groups.video_sender(video_options(config, index)))
        metadata_senders.append(pyneat.MetadataSender(metadata_options(config, index)))
    # One tracker set per stream, so track IDs are unique within a stream.
    trackers = [tracker.MultiClassTracker(settings) for _ in sources]
    print(
        f"streams={len(sources)} classes={','.join(labels[s.class_id] for s in settings)} "
        f"insight={config.string('output.insight.host')} "
        f"video_ports={config.integer('output.insight.video_port_base')}+ "
        f"metadata_ports={config.integer('output.insight.metadata_port_base')}+",
        flush=True,
    )

    stop = stop_on_signals()
    run = graph.build(run_options())
    try:
        tracked = send_tracks(
            run,
            trackers,
            metadata_senders,
            streams,
            labels,
            max_detections,
            config.integer("inference.frames"),
            stop,
        )
    finally:
        run.close()

    for index, sender in enumerate(metadata_senders):
        print(f"stream {index}: frames={tracked[index]}", flush=True)
        if sender.stats().send_failures:
            print(
                f"stream {index}: {sender.stats().send_failures} metadata messages dropped",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:  # noqa: BLE001 - report the cause in one line, not a traceback
        print(f"[ERR] {error}", file=sys.stderr)
        sys.exit(1)
