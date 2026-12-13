"""Segment the objects in one RTSP stream with YOLO26 and show their outlines in Insight.

The model decodes its instances on the device. The host traces each instance's mask as a
polygon in frame pixels and sends it to Insight with the video.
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

from sima_examples import segmentation_egress
from sima_examples.config import Config
from sima_examples.labels import load_labels
from sima_examples.rtsp_probe import RtspStreamInfo, probe_rtsp_stream_info
from sima_examples.stop_signals import stop_on_signals

RTSP_CODECS = {
    "h264": pyneat.RtspCodec.H264,
    "h265": pyneat.RtspCodec.H265,
    "mjpeg": pyneat.RtspCodec.MJPEG,
}
DECODE_TYPES = {
    "h264": pyneat.SimaDecodeType.H264,
    "h265": pyneat.SimaDecodeType.H265,
    "mjpeg": pyneat.SimaDecodeType.MJPEG,
}
PULL_TIMEOUT_MS = 100


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser.parse_args(argv)


def model_options(
    config: Config, stream: RtspStreamInfo, max_detections: int
) -> pyneat.ModelOptions:
    """Letterbox each NV12 frame onto the model input and decode the instances on the device."""
    options = pyneat.ModelOptions()
    options.preprocess.kind = pyneat.InputKind.Image
    options.preprocess.color_convert.input_format = pyneat.PreprocessColorFormat.NV12
    # Lets streams above Core's 1920x1080 default in.
    options.preprocess.input_max_width = stream.width
    options.preprocess.input_max_height = stream.height
    options.preprocess.preset = pyneat.NormalizePreset.COCO_YOLO
    options.decode_type = pyneat.BoxDecodeType.YoloV26Seg
    options.score_threshold = config.number("inference.min_score")
    options.nms_iou_threshold = config.number("inference.nms_iou")
    options.top_k = max_detections
    return options


def rtsp_options(config: Config, stream: RtspStreamInfo) -> pyneat.RtspEncodedInputOptions:
    options = pyneat.RtspEncodedInputOptions()
    options.url = config.string("input.source")
    options.codec = config.choice("input.codec", RTSP_CODECS)
    options.tcp = config.boolean("input.rtsp.tcp")
    options.latency_ms = config.integer("input.rtsp.latency_ms")
    options.source_fps = (
        stream.fps if options.codec == pyneat.RtspCodec.MJPEG else config.integer("input.fps")
    )
    if options.codec == pyneat.RtspCodec.H264:
        options.fallback_h264_width = stream.width
        options.fallback_h264_height = stream.height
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


def video_options(config: Config) -> pyneat.VideoSenderOptions:
    """Send the stream to Insight as received."""
    options = pyneat.VideoSenderOptions.passthrough(config.choice("input.codec", RTSP_CODECS))
    options.host = config.string("output.insight.host")
    options.video_port_base = config.integer("output.insight.video_port_base")
    return options


def segmenter_graph(model: pyneat.Model) -> pyneat.Graph:
    """Newest decoded frames -> model -> "segments" output.

    The queue replaces its oldest frame instead of slowing the decoder when inference lags.
    """
    newest_frames = pyneat.QueueOptions()
    newest_frames.max_buffers = 4
    newest_frames.overflow_policy = pyneat.OverflowPolicy.KeepLatest
    graph = pyneat.Graph("segmenter")
    graph.add(pyneat.nodes.queue(newest_frames))
    graph.add(model.graph())
    graph.add(pyneat.nodes.output("segments", pyneat.OutputOptions.every_frame(4)))
    return graph


def metadata_options(config: Config) -> pyneat.MetadataSenderOptions:
    options = pyneat.MetadataSenderOptions()
    options.host = config.string("output.insight.host")
    options.metadata_port_base = config.integer("output.insight.metadata_port_base")
    return options


def run_options() -> pyneat.RunOptions:
    options = pyneat.RunOptions()
    options.preset = pyneat.RunPreset.Realtime
    # Each result is read and released before the next pull, so it stays in its runtime buffer.
    options.output_memory = pyneat.OutputMemory.ZeroCopy
    return options


def sample_tensors(sample: pyneat.Sample) -> list[pyneat.Tensor]:
    # Core gap: Python has no binding of tensors_from_sample, which the C++ example calls.
    if sample.kind == pyneat.SampleKind.TensorSet and sample.tensors:
        return list(sample.tensors)
    if sample.kind == pyneat.SampleKind.Tensor and sample.tensor is not None:
        return [sample.tensor]
    raise RuntimeError("expected a tensor result")


def segments_json(
    sample: pyneat.Sample, labels: list[str], stream: RtspStreamInfo, max_detections: int
) -> tuple[str, int]:
    """The `segments` data of one result, and how many segments the byte budget left out."""
    entries = []
    for item in pyneat.decode_segmentation(
        sample_tensors(sample),
        clamp_to=(stream.width, stream.height),
        top_k=max_detections,
        strict=True,
    ):
        entries += segmentation_egress.decoded_segments(item, labels, stream.width, stream.height)
    return segmentation_egress.data_json("segments", entries)


def send_segments(
    run: pyneat.Run,
    metadata_sender: pyneat.MetadataSender,
    labels: list[str],
    stream: RtspStreamInfo,
    max_detections: int,
    frames: int,
    stop: threading.Event,
) -> tuple[int, int]:
    """Send every result to Insight until `frames` (0: no limit) or a stop. Returns the
    results sent and the segments the byte budget left out."""
    sent = 0
    left_out = 0
    while not stop.is_set() and (frames == 0 or sent < frames):
        sample = run.pull("segments", PULL_TIMEOUT_MS)
        if sample is None:
            # Core gap: Python's pull returns None both on a timeout and on a closed output. With
            # one output, can_pull() tells them apart on a Core with core#1431.
            if run.last_error() or not run.running() or not run.can_pull():
                raise RuntimeError(f"segments output closed: {run.last_error()}")
            continue
        data, dropped = segments_json(sample, labels, stream, max_detections)
        # A nonblocking send drops the message while the socket buffer is full; the drops are
        # counted in the sender's stats and reported when the run ends. Any other failure raises.
        metadata_sender.send_metadata(
            "segmentation",
            data,
            sample.pts_ns // 1_000_000 if sample.pts_ns >= 0 else -1,
            str(sample.frame_id) if sample.frame_id >= 0 else "",
        )
        sent += 1
        left_out += dropped
    return sent, left_out


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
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
    # Used by both the model and the decode of its results.
    max_detections = config.integer("inference.max_detections")
    model_path = args.config.resolve().parent / config.string("model.path")
    model = pyneat.Model(str(model_path), model_options(config, stream, max_detections))
    # The model's class IDs index the labels directly.
    labels = load_labels(Path(config.string("model.labels")))

    rtsp = pyneat.groups.rtsp_encoded_input(rtsp_options(config, stream))
    decoder = decoder_graph(config, stream)
    graph = pyneat.Graph()
    graph.connect(rtsp, decoder)
    # A plain link sends Insight every encoded frame, so each result has its frame.
    graph.connect(rtsp, pyneat.groups.video_sender(video_options(config)))
    graph.connect(decoder, segmenter_graph(model))

    run = graph.build(run_options())
    metadata_sender = pyneat.MetadataSender(metadata_options(config))
    print(
        f"YOLO26 segmentation {config.string('input.codec')}: {config.string('input.source')} "
        f"({stream.width}x{stream.height}@{stream.fps}) "
        f"-> Insight {config.string('output.insight.host')} "
        f"video={config.integer('output.insight.video_port_base')} "
        f"metadata={config.integer('output.insight.metadata_port_base')}"
    )

    stop = stop_on_signals()
    try:
        sent, left_out = send_segments(
            run,
            metadata_sender,
            labels,
            stream,
            max_detections,
            config.integer("inference.frames"),
            stop,
        )
    finally:
        run.close()

    # Core candidate (#673): stdout is not flushed at exit after an RTSP run, so each line is.
    print(
        f"sent {sent} results to Insight, {left_out} segments over the metadata budget",
        flush=True,
    )
    if metadata_sender.stats().send_failures:
        print(f"{metadata_sender.stats().send_failures} metadata messages dropped", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:  # noqa: BLE001 - report the cause in one line, not a traceback
        print(f"[ERR] {error}", file=sys.stderr)
        sys.exit(1)
