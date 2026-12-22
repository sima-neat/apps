"""Track objects in a MIPI or USB camera stream with YOLO26, described by a VLM in Insight.

The camera's frames feed the model and, through a `Branch`, the host. Each frame's boxes go to
one ByteTrack tracker per class under `tracking`, so Insight receives the video and one tracking
message per frame, carrying only those classes and only the tracks their class's
`min_confirmed_hits` has confirmed. A first sighting, and any class the config does not track,
therefore reach Insight as nothing. Each confirmed track is described once by a vision-language
model this process holds beside the detector, and the description follows its label.
"""

from __future__ import annotations

import argparse
import functools
import sys
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyneat

# The helpers the examples share live in <apps root>/support/python.
for apps_root in Path(__file__).resolve().parents:
    if (apps_root / "support" / "python" / "sima_examples").is_dir():
        sys.path.insert(0, str(apps_root / "support" / "python"))
        break
else:
    raise SystemExit("support/python not found above this example; reinstall the Apps package")

from sima_examples import detection_egress, tracker
from sima_examples.config import Config
from sima_examples.crop import crop_box
from sima_examples.labels import load_labels
from sima_examples.rtsp_probe import RtspStreamInfo
from sima_examples.stop_signals import stop_on_signals
from utils import describer, frame_rgb

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "common" / "config.yaml"

# The input kinds the config may name, each naming itself for config.choice().
INPUT_TYPES = {"mipi": "mipi", "usb": "usb"}
# RTP/JPEG carries these sides, so a valid USB mode outside them never reaches Insight.
RTP_JPEG_SIDES = range(8, 2041, 8)
# A USB camera carries MJPEG, which the hardware decoder turns into frames.
USB_DECODE_TYPE = pyneat.SimaDecodeType.MJPEG
PULL_TIMEOUT_MS = 100
# The joined output: one frame paired with the detections found in it.
OUTPUT_NAME = "tracked"


@dataclass(frozen=True)
class GenerationSettings:
    """What each request asks the VLM: both prompts and the token cap."""

    system_prompt: str
    user_prompt: str
    max_new_tokens: int


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser.parse_args(argv)


def require_rtp_jpeg_dimensions(stream: RtspStreamInfo) -> None:
    """Fail on a USB camera mode Insight cannot receive, rather than in graph.build()."""
    for key, value in (("input.width", stream.width), ("input.height", stream.height)):
        if value not in RTP_JPEG_SIDES:
            raise ValueError(
                f"{key}={value}: a usb camera mode must be {RTP_JPEG_SIDES.start} to "
                f"{RTP_JPEG_SIDES.stop - RTP_JPEG_SIDES.step} pixels and a multiple of "
                f"{RTP_JPEG_SIDES.step}, because Insight receives its JPEG over RTP/JPEG"
            )


def model_options(
    config: Config, stream: RtspStreamInfo, frame_format: pyneat.Format, max_detections: int
) -> pyneat.ModelOptions:
    """YOLO26 on the camera's frames: NV12, or NV16 from a 4:2:2 USB camera."""
    options = pyneat.ModelOptions()
    options.preprocess.kind = pyneat.InputKind.Image
    options.preprocess.color_convert.input_format = (
        pyneat.PreprocessColorFormat.NV16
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


def mipi_camera_options(stream: RtspStreamInfo) -> pyneat.CameraInputOptions:
    """One of the camera's modes: width, height, and frame rate."""
    options = pyneat.CameraInputOptions()
    options.width = stream.width
    options.height = stream.height
    options.framerate_num = stream.fps
    return options


def usb_camera_options(config: Config, stream: RtspStreamInfo) -> pyneat.UsbCameraInputOptions:
    """One of the camera's MJPEG modes, exactly: width, height, and frame rate."""
    options = pyneat.UsbCameraInputOptions()
    options.camera_name = config.string("input.source")
    options.width = stream.width
    options.height = stream.height
    options.framerate_num = stream.fps
    return options


def mipi_camera_graph(options: pyneat.CameraInputOptions) -> pyneat.Graph:
    graph = pyneat.Graph("mipi_camera")
    graph.add(pyneat.nodes.camera_input(options))
    return graph


def usb_camera_graph(
    options: pyneat.UsbCameraInputOptions, camera: pyneat.UsbCameraInfo
) -> pyneat.Graph:
    graph = pyneat.Graph("usb_camera")
    graph.add(pyneat.nodes.usb_camera_input(options, camera))
    return graph


def decoder_graph(stream: RtspStreamInfo, frame_format: pyneat.Format) -> pyneat.Graph:
    """Hardware decode of the USB camera's JPEG: NV12, or NV16 for a 4:2:2 camera."""
    decode = pyneat.SimaDecodeOptions()
    decode.type = USB_DECODE_TYPE
    decode.out_format = frame_format
    decode.dec_width = stream.width
    decode.dec_height = stream.height
    decode.dec_fps = stream.fps
    graph = pyneat.Graph("decoder")
    graph.add(pyneat.nodes.sima_decode(decode))
    return graph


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


def field_tensors(sample: pyneat.Sample, label: str) -> list[pyneat.Tensor]:
    """The tensors of the field `label` of a joined sample."""
    # Core candidate: pyneat has no tensors_from_sample, so a field's tensors are read by hand.
    field = next((field for field in sample.fields if field.stream_label == label), None)
    if field is None:
        raise RuntimeError(f"the joined sample has no {label} field")
    return [field.tensor] if field.kind == pyneat.SampleKind.Tensor else list(field.tensors)


def video_options(
    config: Config, input_type: str, stream: RtspStreamInfo
) -> pyneat.VideoSenderOptions:
    """A MIPI camera delivers raw frames, which are encoded here; a USB camera's JPEG is sent
    as it arrives."""
    if input_type == "mipi":
        encode = pyneat.SimaEncodeOptions()
        encode.fps = stream.fps
        options = pyneat.VideoSenderOptions.from_raw(encode)
    else:
        # Passthrough(MJPEG) carries RTP/JPEG, at most 2040 pixels per side.
        options = pyneat.VideoSenderOptions.passthrough(pyneat.RtspCodec.MJPEG)
    options.host = config.string("output.insight.host")
    options.video_port_base = config.integer("output.insight.video_port_base")
    return options


def model_link() -> pyneat.GraphLinkOptions:
    """Send the newest frame to the model, so a slow model cannot hold back the camera."""
    link = pyneat.GraphLinkOptions()
    link.policy = pyneat.GraphLinkPolicy.RealtimeLatestByStream
    return link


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


def class_settings(config: Config, labels: list[str]) -> list[tracker.ClassSettings]:
    """The tracker settings of each class under tracking."""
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
        for entry in config.mapping_list("tracking")
    ]


def decode_boxes(bbox: pyneat.Tensor, stream: RtspStreamInfo, max_detections: int) -> list:
    """The boxes of a detections field, whose first tensor is the BBOX payload."""
    result = pyneat.detections.decode_bbox_tensor(
        bbox, stream.width, stream.height, max_detections, strict=True
    )
    return result.boxes


def describer_options(config: Config) -> describer.DescriberOptions:
    """How many descriptions may be outstanding, and how far apart they are asked for."""
    return describer.DescriberOptions(
        max_pending_descriptions=config.integer("app.max_pending_descriptions"),
        description_interval_seconds=config.number("app.description_interval_seconds"),
    )


def generation_settings(config: Config) -> GenerationSettings:
    return GenerationSettings(
        system_prompt=config.string("genai.system_prompt"),
        user_prompt=config.string("genai.user_prompt"),
        max_new_tokens=config.integer("genai.max_tokens"),
    )


def vision_language_model(config: Config) -> pyneat.VisionLanguageModel:
    """The VLM that describes each track, loaded onto the MLA beside the detector's Model."""
    model_dir = Path(config.string("genai.model_dir"))
    if not model_dir.is_dir():
        raise ValueError(f"genai.model_dir is not a directory: {model_dir}")
    return pyneat.VisionLanguageModel(model_dir)


def generation_request(crop: np.ndarray, settings: GenerationSettings) -> pyneat.GenerationRequest:
    """One request: both prompts, the crop as the prompt's image, and the token cap."""
    request = pyneat.GenerationRequest()
    request.system_prompt = settings.system_prompt
    request.prompt = settings.user_prompt
    # pyneat reads a list of HxWx3 uint8 arrays as RGB images.
    request.images = [crop]
    request.max_new_tokens = settings.max_new_tokens
    return request


def describe_crop(
    model: pyneat.VisionLanguageModel, settings: GenerationSettings, crop: np.ndarray
) -> str:
    """The model's answer about one crop, on the describer's worker thread. pyneat raises
    RuntimeError when generation fails."""
    text = model.run(generation_request(crop, settings)).text.strip()
    if not text:
        raise ValueError("the model returned no description")
    return text


def describe_new_tracks(
    track_describer: describer.TrackDescriber, sample: pyneat.Sample, tracks: list
) -> None:
    """Ask for a description of every track that has none. The frame is converted once, and
    only for a frame that brought a new track."""
    pending = [track for track in tracks if track_describer.wants(track.track_id)]
    if not pending:
        return
    # The limit admits one track per interval, so the tracks that have failed least go first.
    pending.sort(key=lambda track: track_describer.failed_attempts(track.track_id))
    rgb = frame_rgb.to_rgb(field_tensors(sample, "frame")[0])
    for track in pending:
        patch = crop_box(rgb, track)
        if patch is not None:
            track_describer.request(track.track_id, patch)


def send_tracks(
    run: pyneat.Run,
    multi_tracker: tracker.MultiClassTracker,
    track_describer: describer.TrackDescriber | None,
    metadata_sender: pyneat.MetadataSender,
    labels: list[str],
    stream: RtspStreamInfo,
    max_detections: int,
    frames: int,
    stop: threading.Event,
) -> int:
    """Track every frame's boxes, describe the new tracks, and send both to Insight until
    `frames` (0: no limit) or a stop signal; return the count."""
    processed = 0
    while not stop.is_set() and (frames == 0 or processed < frames):
        sample = run.pull(OUTPUT_NAME, PULL_TIMEOUT_MS)
        if sample is None:
            # Core candidate: Python pull() has no PullStatus, so None is a timeout or a closed
            # output. With one output, can_pull() tells them apart on a Core with core#1431.
            if run.last_error() or not run.running() or not run.can_pull():
                detail = run.last_error()
                raise RuntimeError(
                    f"{OUTPUT_NAME} output closed unexpectedly" + (f": {detail}" if detail else "")
                )
            continue
        boxes = decode_boxes(field_tensors(sample, "detections")[0], stream, max_detections)
        # The tracker counts frames, so a lost track ages by the frames it misses.
        tracks = multi_tracker.update(boxes, processed)
        processed += 1
        if track_describer is not None and tracks:
            describe_new_tracks(track_describer, sample, tracks)
        payload = detection_egress.serialize_tracks(
            tracks,
            labels,
            stream.width,
            stream.height,
            detection_egress.frame_metadata(sample, 0),
            track_describer.descriptions() if track_describer is not None else None,
        )
        # A nonblocking send drops the message while the socket buffer is full; the drops are
        # counted in the sender's stats and reported when the run ends. Any other failure raises.
        metadata_sender.send_raw_json(payload)
        # A zero-copy sample holds its camera frame, so release it before the next pull waits.
        del sample
    return processed


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = Config.load(args.config)
    input_type = config.choice("input.type", INPUT_TYPES)
    # A camera's size and rate are the mode it is opened in, so both come from the config.
    stream = RtspStreamInfo(
        config.integer("input.width"), config.integer("input.height"), config.integer("input.fps")
    )
    # Used by both the model and the box decode.
    max_detections = config.integer("inference.max_detections")
    labels = load_labels(Path(config.string("model.labels")))
    tracking = class_settings(config, labels)
    model_path = args.config.absolute().parent / config.string("model.path")

    graph = pyneat.Graph()
    video = pyneat.groups.video_sender(video_options(config, input_type, stream))
    # The frames go two ways: to the model, and to the host, so a track is described from the
    # frame it was found in. Combine pairs the two again by frame ID.
    decoded = pyneat.graphs.branch("decoded", ["detector", "frame"])
    joined = pyneat.graphs.combine(["frame", "detections"], OUTPUT_NAME)
    if input_type == "mipi":
        model = pyneat.Model(
            str(model_path), model_options(config, stream, pyneat.Format.NV12, max_detections)
        )
        source = mipi_camera_graph(mipi_camera_options(stream))
        graph.connect(source, decoded, model_link())
        graph.connect(source, video)
    else:
        require_rtp_jpeg_dimensions(stream)
        camera_options = usb_camera_options(config, stream)
        camera = pyneat.usb_camera_info(camera_options)
        model = pyneat.Model(
            str(model_path),
            model_options(config, stream, camera.decoded_format, max_detections),
        )
        source = usb_camera_graph(camera_options, camera)
        frames = decoder_graph(stream, camera.decoded_format)
        graph.connect(source, frames)
        graph.connect(source, video)
        graph.connect(frames, decoded)

    detections = detector_graph(model)
    graph.connect(decoded, detections)
    graph.connect(decoded, joined)
    graph.connect(detections, joined)

    track_describer = None
    if config.boolean("app.describe"):
        describe = functools.partial(
            describe_crop, vision_language_model(config), generation_settings(config)
        )
        track_describer = describer.TrackDescriber(describe, describer_options(config))
    metadata_sender = pyneat.MetadataSender(metadata_options(config))
    stop = stop_on_signals()
    run = graph.build(run_options())
    host = config.string("output.insight.host")
    # A MIPI camera reads no source, so the banner names one only where the config sets it.
    source = f"source={config.string('input.source')} " if input_type == "usb" else ""
    genai = config.string("genai.model_dir") if track_describer is not None else "off"
    print(
        f"{source}type={input_type} "
        f"stream={stream.width}x{stream.height}@{stream.fps} "
        f"classes={','.join(labels[entry.class_id] for entry in tracking)} insight={host} "
        f"video={config.integer('output.insight.video_port_base')} "
        f"metadata={config.integer('output.insight.metadata_port_base')} "
        f"genai={genai}"
    )
    if track_describer is not None:
        track_describer.start()
    try:
        processed = send_tracks(
            run,
            tracker.MultiClassTracker(tracking),
            track_describer,
            metadata_sender,
            labels,
            stream,
            max_detections,
            config.integer("inference.frames"),
            stop,
        )
    finally:
        # The description in flight finishes first, so no generation is on the MLA while the
        # run closes.
        if track_describer is not None:
            track_describer.close()
        run.close()

    print(f"frames={processed}", flush=True)
    if track_describer is not None:
        print(f"described={track_describer.described}", flush=True)
        if track_describer.failures:
            print(
                f"{track_describer.failures} description requests failed; "
                f"last: {track_describer.last_failure}",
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
