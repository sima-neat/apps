"""Detect objects in one RTSP, HTTP MJPEG, or USB camera stream with YOLO26, shown in Insight.

The decoded frames, or a USB camera's YUYV frames, feed the model. Insight receives the video
and every frame's boxes.
"""

from __future__ import annotations

import argparse
import sys
import threading
from pathlib import Path

import pyneat

# The helpers the examples share live in <apps root>/support/python.
for apps_root in Path(__file__).resolve().parents:
    if (apps_root / "support" / "python" / "sima_examples").is_dir():
        sys.path.insert(0, str(apps_root / "support" / "python"))
        break
else:
    raise SystemExit("support/python not found above this example; reinstall the Apps package")

from sima_examples import detection_egress
from sima_examples.config import Config, lookup
from sima_examples.labels import load_labels
from sima_examples.rtsp_probe import RtspStreamInfo, probe_rtsp_stream_info
from sima_examples.stop_signals import stop_on_signals

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "common" / "config.yaml"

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
USB_FORMATS = {
    "mjpeg": pyneat.UsbCameraFormat.MJPEG,
    "yuyv": pyneat.UsbCameraFormat.YUYV,
}
# The codec of each input type: HTTP carries only MJPEG, RTSP names it in input.codec, and a
# USB camera names its capture format in input.usb.format.
INPUT_CODECS = {"rtsp": "", "http": "mjpeg", "usb": ""}
PULL_TIMEOUT_MS = 100


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser.parse_args(argv)


def model_options(
    config: Config, stream: RtspStreamInfo, frame_format: pyneat.Format, max_detections: int
) -> pyneat.ModelOptions:
    """YOLO26 on the frames: NV12, NV16 from a 4:2:2 USB camera's JPEG, or the camera's YUYV."""
    options = pyneat.ModelOptions()
    options.preprocess.kind = pyneat.InputKind.Image
    options.preprocess.color_convert.input_format = (
        pyneat.PreprocessColorFormat.YUYV
        if frame_format == pyneat.Format.YUYV
        else pyneat.PreprocessColorFormat.NV16
        if frame_format == pyneat.Format.NV16
        else pyneat.PreprocessColorFormat.NV12
    )
    options.preprocess.input_max_width = stream.width
    options.preprocess.input_max_height = stream.height
    options.preprocess.preset = pyneat.NormalizePreset.COCO_YOLO
    options.decode_type = pyneat.BoxDecodeType.YoloV26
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
    # For H.264 and H.265 with input.fps at 0, let Core read the stream caps. Above 60 fps,
    # caps set from the probe alone failed to negotiate in some runs.
    options.source_fps = (
        stream.fps if options.codec == pyneat.RtspCodec.MJPEG else config.integer("input.fps")
    )
    options.auto_caps_from_stream = options.source_fps == 0
    if options.codec == pyneat.RtspCodec.H264:
        options.fallback_h264_width = stream.width
        options.fallback_h264_height = stream.height
        options.fallback_h264_fps = stream.fps
    return options


def http_options(config: Config, stream: RtspStreamInfo) -> pyneat.HttpMjpegDecodedInputOptions:
    """Receive the HTTP MJPEG stream and decode it to NV12 frames of the configured size."""
    options = pyneat.HttpMjpegDecodedInputOptions()
    options.url = config.string("input.source")
    options.source_fps = stream.fps
    options.ssl_strict = config.boolean("app.ssl_strict")
    options.output_caps.enable = True
    options.output_caps.width = stream.width
    options.output_caps.height = stream.height
    options.output_caps.fps = stream.fps
    return options


def usb_camera_options(config: Config, stream: RtspStreamInfo) -> pyneat.UsbCameraInputOptions:
    """One of the camera's modes in input.usb.format, exactly: width, height, and frame rate."""
    options = pyneat.UsbCameraInputOptions()
    options.camera_name = config.string("input.source")
    options.format = config.choice("input.usb.format", USB_FORMATS)
    options.width = stream.width
    options.height = stream.height
    options.framerate_num = stream.fps
    return options


def camera_graph(
    options: pyneat.UsbCameraInputOptions, camera: pyneat.UsbCameraInfo
) -> pyneat.Graph:
    graph = pyneat.Graph("usb_camera")
    graph.add(pyneat.nodes.usb_camera_input(options, camera))
    return graph


def decoder_graph(
    codec: str, stream: RtspStreamInfo, frame_format: pyneat.Format, configured_fps: int
) -> pyneat.Graph:
    """Hardware decode of the RTSP stream or the camera's JPEG: NV12, or NV16 for a 4:2:2
    camera."""
    decode = pyneat.SimaDecodeOptions()
    decode.type = lookup("input.codec", codec, DECODE_TYPES)
    decode.out_format = frame_format
    decode.dec_width = stream.width
    decode.dec_height = stream.height
    if configured_fps > 0:
        decode.dec_fps = configured_fps
    graph = pyneat.Graph("decoder")
    graph.add(pyneat.nodes.sima_decode(decode))
    return graph


def detector_graph(model: pyneat.Model) -> pyneat.Graph:
    """Decoded frames -> model -> "detections" output."""
    graph = pyneat.Graph("detector")
    graph.add(model.graph())
    graph.add(pyneat.nodes.output("detections"))
    return graph


def yuyv_detector_graph(model: pyneat.Model, camera: pyneat.UsbCameraInfo) -> pyneat.Graph:
    """YUYV frames -> model -> "detections" output. A YUYV frame does not say which color
    matrix and range it uses, so the model's Preproc takes them from the camera."""
    # Core candidate: Model options have no input color, so model.graph() cannot read YUYV
    # frames and the route is built from the model's three stages.
    preproc = pyneat.PreprocOptions(model)
    preproc.input_color = camera.color
    graph = pyneat.Graph("detector")
    graph.add(pyneat.nodes.preproc(preproc))
    graph.add(model.inference())
    graph.add(model.postprocess())
    graph.add(pyneat.nodes.output("detections"))
    return graph


def video_options(
    config: Config, input_type: str, codec: str, stream: RtspStreamInfo
) -> pyneat.VideoSenderOptions:
    """RTSP H.264, H.265, and MJPEG and a USB camera's JPEG go to Insight as received; decoded
    HTTP MJPEG frames and a USB camera's YUYV frames are encoded as H.264."""
    # Core candidate: no HTTP MJPEG input keeps the stream encoded, so its decoded frames are
    # encoded again for Insight.
    if input_type == "http" or codec == "yuyv":
        encode = pyneat.SimaEncodeOptions()
        encode.fps = stream.fps
        if codec == "yuyv":
            # Fail instead of copying or converting a frame on the CPU before the encoder.
            encode.input_policy = pyneat.EncoderInputPolicy.RequireDirect
        options = pyneat.VideoSenderOptions.from_raw(encode)
    else:
        # Passthrough(MJPEG) carries RTP/JPEG, at most 2040 pixels per side.
        options = pyneat.VideoSenderOptions.passthrough(lookup("input.codec", codec, RTSP_CODECS))
    options.host = config.string("output.insight.host")
    options.video_port_base = config.integer("output.insight.video_port_base")
    return options


def yuyv_video_graph(
    camera: pyneat.UsbCameraInfo, options: pyneat.VideoSenderOptions
) -> pyneat.Graph:
    """YUYV frames -> NV12 in the encoder's layout -> H.264 to Insight."""
    convert = pyneat.ColorConvertOptions()
    convert.output_format = pyneat.ImageFormat.NV12
    convert.surface = pyneat.ImageSurfaceLayout.EncoderNv12
    convert.color = camera.color
    convert.color.output_siting = [
        pyneat.ImageChromaSiting.Cosited,
        pyneat.ImageChromaSiting.Centered,
    ]
    convert.input_colorimetry = camera.colorimetry
    graph = pyneat.Graph("video")
    graph.add(pyneat.nodes.color_convert(convert))
    graph.add(pyneat.groups.video_sender(options))
    return graph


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


def decode_boxes(sample: pyneat.Sample, stream: RtspStreamInfo, max_detections: int) -> list:
    """The boxes in a detections sample, whose first tensor is the BBOX payload."""
    # Core candidate: decode_bbox_tensor takes a Tensor, so each example picks the BBOX tensor
    # out of the Sample itself.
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
    metadata_sender: pyneat.MetadataSender,
    labels: list[str],
    stream: RtspStreamInfo,
    max_detections: int,
    frames: int,
    stop: threading.Event,
) -> int:
    """Send every frame's boxes to Insight until `frames` (0: no limit) or a stop signal; return
    the count."""
    processed = 0
    while not stop.is_set() and (frames == 0 or processed < frames):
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
        payload = detection_egress.serialize(
            decode_boxes(sample, stream, max_detections),
            labels,
            stream.width,
            stream.height,
            detection_egress.frame_metadata(sample, 0),
        )
        # A nonblocking send drops the message while the socket buffer is full; the drops are
        # counted in the sender's stats and reported when the run ends. Any other failure raises.
        metadata_sender.send_raw_json(payload)
        processed += 1
    return processed


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = Config.load(args.config)
    input_type = config.string("input.type")
    codec = config.choice("input.type", INPUT_CODECS) or config.string(
        "input.usb.format" if input_type == "usb" else "input.codec"
    )
    # Used by both the model and the box decode.
    max_detections = config.integer("inference.max_detections")
    configured = RtspStreamInfo(
        config.integer("input.width"), config.integer("input.height"), config.integer("input.fps")
    )
    # An RTSP stream's size and rate come from the probe for each value the config leaves at 0;
    # HTTP and USB use the configured values.
    stream = (
        probe_rtsp_stream_info(
            config.string("input.source"), config.boolean("input.rtsp.tcp"), configured
        )
        if input_type == "rtsp"
        else configured
    )
    labels = load_labels(Path(config.string("model.labels")))
    camera_options = usb_camera_options(config, stream) if input_type == "usb" else None
    camera = pyneat.usb_camera_info(camera_options) if camera_options else None
    frame_format = camera.decoded_format if camera else pyneat.Format.NV12
    yuyv = frame_format == pyneat.Format.YUYV
    model_path = args.config.absolute().parent / config.string("model.path")
    model = pyneat.Model(
        str(model_path), model_options(config, stream, frame_format, max_detections)
    )
    detector = yuyv_detector_graph(model, camera) if yuyv else detector_graph(model)
    sender_options = video_options(config, input_type, codec, stream)
    video = (
        yuyv_video_graph(camera, sender_options)
        if yuyv
        else pyneat.groups.video_sender(sender_options)
    )

    graph = pyneat.Graph()
    if input_type == "http":
        frames = pyneat.groups.http_mjpeg_decoded_input(http_options(config, stream))
        graph.connect(frames, video)
    elif yuyv:
        # A YUYV camera needs no decoder: its frames feed the sender and the model as captured.
        frames = camera_graph(camera_options, camera)
        graph.connect(frames, video)
    elif input_type == "usb":
        source = camera_graph(camera_options, camera)
        frames = decoder_graph(codec, stream, frame_format, configured.fps)
        graph.connect(source, frames)
        graph.connect(source, video)
    else:
        source = pyneat.groups.rtsp_encoded_input(rtsp_options(config, stream))
        frames = decoder_graph(codec, stream, frame_format, configured.fps)
        graph.connect(source, frames)
        # Core tees H.264 or H.265 to the decoder and the video sender. RTSP MJPEG stays separate.
        graph.connect(source, video)
    graph.connect(frames, detector)

    metadata_sender = pyneat.MetadataSender(metadata_options(config))
    stop = stop_on_signals()
    run = graph.build(run_options())
    host = config.string("output.insight.host")
    video_port = config.integer("output.insight.video_port_base")
    print(
        f"source={config.string('input.source')} type={input_type} codec={codec} "
        f"stream={stream.width}x{stream.height}@{stream.fps} insight={host} "
        f"video={video_port} metadata={config.integer('output.insight.metadata_port_base')}"
    )
    try:
        processed = send_detections(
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

    print(f"processed={processed} video_sender={host}:{video_port}")
    if metadata_sender.stats().send_failures:
        print(f"{metadata_sender.stats().send_failures} metadata messages dropped")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:  # noqa: BLE001 - report the cause in one line, not a traceback
        print(f"[ERR] {error}", file=sys.stderr)
        sys.exit(1)
