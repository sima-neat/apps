"""Estimate 17-point COCO poses on up to four RTSP streams with one shared YOLO26 Pose model.

Every stream's video and its poses go to Insight, one channel per stream.
"""

from __future__ import annotations

import argparse
import json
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

from sima_examples import pose_egress
from sima_examples.config import Config
from sima_examples.rtsp_probe import RtspStreamInfo, probe_rtsp_streams
from sima_examples.stop_signals import stop_on_signals

RTSP_CODECS = {"h264": pyneat.RtspCodec.H264, "h265": pyneat.RtspCodec.H265}
DECODE_TYPES = {"h264": pyneat.SimaDecodeType.H264, "h265": pyneat.SimaDecodeType.H265}
PULL_TIMEOUT_MS = 100
QUEUE_DEPTH = 4  # Poses waiting in the output queue to be sent.


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser.parse_args(argv)


def model_options(
    config: Config, stream: RtspStreamInfo, max_detections: int
) -> pyneat.ModelOptions:
    """YOLO26 Pose on the decoded NV12 frames of every stream, which all have the size of
    `stream`."""
    options = pyneat.ModelOptions()
    options.preprocess.kind = pyneat.InputKind.Image
    options.preprocess.enable = pyneat.AutoFlag.On
    options.preprocess.color_convert.input_format = pyneat.PreprocessColorFormat.NV12
    # Lets streams above Core's 1920x1080 default in.
    options.preprocess.input_max_width = stream.width
    options.preprocess.input_max_height = stream.height
    options.preprocess.preset = pyneat.NormalizePreset.COCO_YOLO
    options.decode_type = pyneat.BoxDecodeType.YoloV26Pose
    options.score_threshold = config.number("inference.min_score")
    options.nms_iou_threshold = config.number("inference.nms_iou")
    options.top_k = max_detections
    return options


def estimator_graph(model: pyneat.Model) -> pyneat.Graph:
    """The model every stream shares: "estimator_frame" input -> model -> "poses" output."""
    frames = pyneat.Graph()
    frames.add(pyneat.nodes.input("estimator_frame", model.input_appsrc_options(False)))

    poses = pyneat.Graph()
    poses.add(pyneat.nodes.output("poses", pyneat.OutputOptions.every_frame(QUEUE_DEPTH)))

    model_graph = model.graph()
    graph = pyneat.Graph()
    graph.connect(frames, model_graph)
    graph.connect(model_graph, poses)
    return graph


def rtsp_options(
    config: Config, url: str, stream: RtspStreamInfo
) -> pyneat.RtspEncodedInputOptions:
    options = pyneat.RtspEncodedInputOptions()
    options.url = url
    options.codec = config.choice("input.codec", RTSP_CODECS)
    options.tcp = config.boolean("input.rtsp.tcp")
    options.latency_ms = config.integer("input.rtsp.latency_ms")
    # input.fps declares the rate of a stream that does not announce one. A probed rate stays out:
    # it is whole, and 30 for a stream at 30000/1001 fails the build.
    if config.integer("input.fps") > 0:
        options.source_fps = config.integer("input.fps")
    if options.codec == pyneat.RtspCodec.H264:
        options.fallback_h264_width = stream.width
        options.fallback_h264_height = stream.height
    return options


def decoder_graph(config: Config, stream: RtspStreamInfo) -> pyneat.Graph:
    """Hardware decode to NV12 frames at the stream's size, ending at "estimator_frame"."""
    decode = pyneat.SimaDecodeOptions()
    decode.type = config.choice("input.codec", DECODE_TYPES)
    decode.decoder_name = "decoder"
    decode.dec_width = stream.width
    decode.dec_height = stream.height
    graph = pyneat.Graph("decoder")
    graph.add(pyneat.nodes.sima_decode(decode))
    # Core takes the rate from the stream unless input.fps sets one. A probed rate is whole: a
    # probed 30 for 30000/1001 failed the build as dec_fps on H.264 and as source_fps on H.265.
    graph.add(
        pyneat.nodes.caps_raw("NV12", stream.width, stream.height, config.integer("input.fps"))
    )
    graph.add(pyneat.nodes.output("estimator_frame"))
    return graph


def stream_id(index: int) -> str:
    return f"stream{index}"


def estimator_link(config: Config, index: int) -> pyneat.GraphLinkOptions:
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
    options.output_memory = pyneat.OutputMemory.ZeroCopy
    return options


def sample_tensors(sample: pyneat.Sample) -> list[pyneat.Tensor]:
    # Core gap: Python has no binding of tensors_from_sample, which the C++ example calls.
    if sample.kind == pyneat.SampleKind.TensorSet and sample.tensors:
        return list(sample.tensors)
    if sample.kind == pyneat.SampleKind.Tensor and sample.tensor is not None:
        return [sample.tensor]
    raise RuntimeError(f"expected a pose tensor, got {sample.kind}")


def decode_poses(sample: pyneat.Sample, stream: RtspStreamInfo, max_detections: int) -> list:
    """The `poses` entries of a poses sample, in the stream's frame pixels."""
    entries = []
    for decoded in pyneat.decode_pose(
        sample_tensors(sample),
        clamp_to=(stream.width, stream.height),
        top_k=max_detections,
        strict=True,
    ):
        entries += pose_egress.decoded_poses(decoded)
    return entries


def send_poses(
    run: pyneat.Run,
    metadata_senders: list[pyneat.MetadataSender],
    streams: list[RtspStreamInfo],
    max_detections: int,
    frames: int,
    stop: threading.Event,
) -> tuple[list[int], list[int]]:
    """Send every poses sample to its stream's Insight channel, until every stream has sent
    inference.frames frames (0: no limit) or a stop signal; return the frames and the poses sent
    per stream."""
    sent = [0] * len(metadata_senders)
    poses_sent = [0] * len(metadata_senders)
    while not stop.is_set() and (frames == 0 or min(sent) < frames):
        sample = run.pull("poses", PULL_TIMEOUT_MS)
        if sample is None:
            # Core candidate: Python pull() has no PullStatus, so None is a timeout or a closed
            # output. With one output, can_pull() tells them apart on a Core with core#1431.
            if run.last_error() or not run.running() or not run.can_pull():
                detail = run.last_error()
                raise RuntimeError(
                    "poses output closed unexpectedly" + (f": {detail}" if detail else "")
                )
            continue

        # With one source, Core names the sample after the decoder instead of the stream.
        index = 0
        if len(metadata_senders) > 1:
            index = int(sample.stream_id.removeprefix("stream"))
        if frames and sent[index] >= frames:
            continue
        poses = decode_poses(sample, streams[index], max_detections)
        sent[index] += 1
        poses_sent[index] += len(poses)
        # A nonblocking send drops the message while the socket buffer is full; the drops are
        # counted in the sender's stats and reported when the run ends. Any other failure raises.
        metadata_senders[index].send_metadata(
            "pose-estimation",
            json.dumps({"poses": poses}, separators=(",", ":")),
            sample.pts_ns // 1_000_000 if sample.pts_ns >= 0 else -1,
            str(sample.frame_id) if sample.frame_id >= 0 else "",
        )
    return sent, poses_sent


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
    model_path = args.config.resolve().parent / config.string("model.path")
    # Used by both the model and the pose decode.
    max_detections = config.integer("inference.max_detections")
    model = pyneat.Model(str(model_path), model_options(config, streams[0], max_detections))
    estimator = estimator_graph(model)

    graph = pyneat.Graph()
    metadata_senders = []
    for index, url in enumerate(sources):
        rtsp = pyneat.groups.rtsp_encoded_input(rtsp_options(config, url, streams[index]))
        decoder = decoder_graph(config, streams[index])
        graph.connect(rtsp, decoder)
        graph.connect(decoder, estimator, estimator_link(config, index))
        if config.boolean("output.video_enabled"):
            # A plain link sends every encoded frame, so each pose message has its frame in
            # Insight; a realtime link would drop frames in a burst and leave their poses unshown.
            graph.connect(rtsp, pyneat.groups.video_sender(video_options(config, index)))
        metadata_senders.append(pyneat.MetadataSender(metadata_options(config, index)))
    print(
        f"streams={len(sources)} insight={config.string('output.insight.host')} "
        f"video_ports={config.integer('output.insight.video_port_base')}+ "
        f"metadata_ports={config.integer('output.insight.metadata_port_base')}+",
        flush=True,
    )

    stop = stop_on_signals()
    run = graph.build(run_options())
    try:
        sent, poses_sent = send_poses(
            run,
            metadata_senders,
            streams,
            max_detections,
            config.integer("inference.frames"),
            stop,
        )
    finally:
        run.close()

    for index, sender in enumerate(metadata_senders):
        print(f"stream {index}: frames={sent[index]} poses={poses_sent[index]}", flush=True)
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
