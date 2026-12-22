"""Track people in one to four RTSP streams with YOLO26 and BlazePose Heavy.

Every stream's video, the 2D landmarks over it, and the 3D world landmarks go to Insight, one
channel per stream.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyneat

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "common" / "config.yaml"

# The helpers the examples share live in <apps root>/support/python.
for apps_root in Path(__file__).resolve().parents:
    if (apps_root / "support" / "python" / "sima_examples").is_dir():
        sys.path.insert(0, str(apps_root / "support" / "python"))
        break
else:
    raise SystemExit("support/python not found above this example; reinstall the Apps package")

from sima_examples.config import Config, lookup
from sima_examples.nv12 import nv12_planes
from sima_examples.rtsp_probe import RtspStreamInfo, probe_rtsp_stream_info
from sima_examples.stop_signals import stop_on_signals
from utils import pose

RTSP_CODECS = {"h264": pyneat.RtspCodec.H264, "h265": pyneat.RtspCodec.H265}
DECODE_TYPES = {"h264": pyneat.SimaDecodeType.H264, "h265": pyneat.SimaDecodeType.H265}
# How long a round with no new frame waits on one camera before it polls them all again.
IDLE_WAIT_MS = 5
MAX_DETECTIONS = 100  # Boxes YOLO26 keeps per frame, before the person filter.
# How long one model call may wait; past it, run() raises and the application stops instead of
# hanging.
INFERENCE_TIMEOUT_MS = 5000


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser.parse_args(argv)


def detector_options(config: Config, streams: list[RtspStreamInfo]) -> pyneat.ModelOptions:
    """YOLO26 on decoded NV12 frames of any stream, with the boxes decoded."""
    options = pyneat.ModelOptions()
    options.preprocess.kind = pyneat.InputKind.Image
    options.preprocess.color_convert.input_format = pyneat.PreprocessColorFormat.NV12
    options.preprocess.input_max_width = max(stream.width for stream in streams)
    options.preprocess.input_max_height = max(stream.height for stream in streams)
    options.preprocess.preset = pyneat.NormalizePreset.COCO_YOLO
    options.decode_type = pyneat.BoxDecodeType.YoloV26
    options.score_threshold = config.number("inference.min_score")
    options.nms_iou_threshold = config.number("inference.nms_iou")
    options.top_k = MAX_DETECTIONS
    return options


def pose_options() -> pyneat.ModelOptions:
    """BlazePose on the host's RGB person crops."""
    options = pyneat.ModelOptions()
    options.preprocess.kind = pyneat.InputKind.Image
    options.preprocess.color_convert.input_format = pyneat.PreprocessColorFormat.RGB
    # The default mean 0 and stddev 1, marked explicit, turn normalization on: pixels / 255.
    options.preprocess.normalize.has_explicit_stats = True
    options.preprocess.input_max_width = pose.INPUT_SIZE
    options.preprocess.input_max_height = pose.INPUT_SIZE
    # Core would convert every output to float32, the segmentation mask nothing reads included.
    # The application converts only the outputs it uses.
    terminal = options.inference_terminal
    terminal.mla_only = True
    options.inference_terminal = terminal
    return options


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
    """Hardware decode to NV12 frames at the stream's size, ending at the "frames" output.

    The output keeps only the newest frame, so a stream the host is behind on skips frames
    instead of delaying its video.
    """
    decode = pyneat.SimaDecodeOptions()
    decode.type = config.choice("input.codec", DECODE_TYPES)
    decode.dec_width = stream.width
    decode.dec_height = stream.height
    graph = pyneat.Graph("decoder")
    graph.add(pyneat.nodes.sima_decode(decode))
    graph.add(pyneat.nodes.output("frames", pyneat.OutputOptions.latest()))
    return graph


def stream_id(index: int) -> str:
    return f"stream{index}"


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


def pose_seed() -> list[pyneat.Tensor]:
    """A black crop, which the build runs once to plan BlazePose for its input size."""
    return [
        pyneat.Tensor.from_numpy(
            np.zeros((pose.INPUT_SIZE, pose.INPUT_SIZE, 3), dtype=np.uint8),
            image_format=pyneat.PixelFormat.RGB,
        )
    ]


def frame_tensor(sample: pyneat.Sample) -> pyneat.Tensor:
    tensors = [sample.tensor] if sample.kind == pyneat.SampleKind.Tensor else sample.tensors
    if len(tensors) != 1 or not tensors[0].is_nv12():
        raise RuntimeError("expected one decoded NV12 frame")
    return tensors[0]


def pull_frame(run: pyneat.Run, timeout_ms: int) -> pyneat.Sample | None:
    """The stream's newest decoded frame, or None when none arrived within timeout_ms. Raises
    when the stream's run stopped."""
    sample = run.pull("frames", timeout_ms)
    # Core candidate: Python pull() has no PullStatus, so None is a timeout or a closed
    # output. With one output, can_pull() tells them apart on a Core with core#1431.
    if sample is None and (run.last_error() or not run.running() or not run.can_pull()):
        raise RuntimeError(f"frames output closed: {run.last_error()}")
    return sample


def bf16_values(output: pyneat.Tensor) -> np.ndarray:
    """A BlazePose output's BF16 values as float32."""
    if output.dtype != pyneat.TensorDType.BFloat16:
        raise RuntimeError(
            "BlazePose returned an output that is not BF16: "
            "use blazepose_ghum_heavy from the model browser"
        )
    return output.to_numpy(copy=False).reshape(-1)


def estimate_poses(
    frame: pyneat.Tensor,
    tracker: pose.RoiTracker,
    detector: pyneat.ModelRunner,
    blazepose: pyneat.ModelRunner,
    config: Config,
) -> list[pose.Pose]:
    """The poses of one frame: YOLO26 refreshes the tracked people when due, and BlazePose
    runs on a crop around each of them."""
    max_people = config.integer("inference.max_detections")
    now_s = time.monotonic()
    if tracker.needs_detection(now_s):
        boxes = pyneat.detections.decode_bbox_tensor(
            detector.run([frame], timeout_ms=INFERENCE_TIMEOUT_MS)[0],
            frame.width(),
            frame.height(),
            MAX_DETECTIONS,
            strict=True,
        ).boxes
        tracker.detected(pose.people(boxes, max_people), now_s)
    if not tracker.people:
        return []

    y, uv = nv12_planes(frame)
    poses = []
    for index, person in enumerate(tracker.people):
        roi = pose.square_roi(person, config.number("app.roi_scale"))
        crop = pyneat.Tensor.from_numpy(
            pose.crop_rgb(y, uv, roi), image_format=pyneat.PixelFormat.RGB
        )
        outputs = blazepose.run([crop], timeout_ms=INFERENCE_TIMEOUT_MS)
        if len(outputs) != pose.MODEL_OUTPUTS:
            raise RuntimeError(
                f"BlazePose returned {len(outputs)} outputs, expected {pose.MODEL_OUTPUTS}: "
                "use blazepose_ghum_heavy from the model browser"
            )
        # The segmentation mask, output 2, is never read.
        landmarks, presence, heatmap, world = (
            bf16_values(outputs[index]) for index in (0, 1, 3, 4)
        )
        # The model's last layer is a sigmoid, so presence is already a probability. A NaN or
        # infinite presence is dropped, because JSON cannot carry it.
        threshold = config.number("app.presence_threshold")
        if not (np.isfinite(presence[0]) and presence[0] >= threshold):
            continue
        found = pose.decode_pose(
            landmarks, heatmap, world, float(presence[0]), roi, person, index
        )
        if found is not None:
            poses.append(found)
    tracker.observe(poses, max_people)
    return poses


def send_poses(
    runs: list[pyneat.Run | None],
    detector_model: pyneat.Model,
    blazepose: pyneat.ModelRunner,
    metadata_senders: list[pyneat.MetadataSender],
    config: Config,
    stop: threading.Event,
) -> list[int]:
    """Send each stream's poses to its Insight channel until every stream has sent
    inference.frames frames (0: no limit) or stopped, or a stop signal; return the frames sent
    per stream. A stream whose run stops is reported and left; the others go on."""
    frames = config.integer("inference.frames")
    trackers = [pose.RoiTracker() for _ in runs]
    smoothers = [pose.PoseSmoother() for _ in runs]
    sent = [0] * len(runs)
    # A runner keeps the input size it was built with, so cameras of another size get their own.
    detectors: dict[tuple[int, int], pyneat.ModelRunner] = {}
    idle = True  # The last round found no new frame.
    try:
        while not stop.is_set():
            active = [
                index for index, run in enumerate(runs)
                if run is not None and (frames == 0 or sent[index] < frames)
            ]
            if not active:
                break
            found = False
            for position, index in enumerate(active):
                # One thread polls every camera, so a camera without a new frame must not hold
                # up the others: only a round after one that found nothing waits, and only on
                # its first camera.
                timeout_ms = IDLE_WAIT_MS if idle and position == 0 else 0
                try:
                    sample = pull_frame(runs[index], timeout_ms)
                except RuntimeError as error:
                    stop_stream(runs, index, str(error))
                    continue
                if sample is None:
                    continue
                found = True
                frame = frame_tensor(sample)
                size = (frame.width(), frame.height())
                if size not in detectors:
                    # The first frame of each size plans YOLO26 for decoded NV12 input.
                    detectors[size] = detector_model.build([frame])
                poses = smoothers[index].smooth(
                    estimate_poses(frame, trackers[index], detectors[size], blazepose, config)
                )
                send_frame(metadata_senders[index], pose.pose_message(poses, stream_id(index)), sample)
                sent[index] += 1
            idle = not found
    finally:
        for detector in detectors.values():
            detector.close()
    return sent


def stop_stream(runs: list[pyneat.Run | None], index: int, reason: str) -> None:
    print(f"[warn] stream {index} stopped: {reason}", file=sys.stderr, flush=True)
    if runs[index] is not None:
        runs[index].close()
        runs[index] = None


def send_frame(sender: pyneat.MetadataSender, data: dict, sample: pyneat.Sample) -> None:
    """Send one frame's 2D landmarks and its 3D view, stamped with the frame's time."""
    timestamp_ms = sample.pts_ns // 1_000_000 if sample.pts_ns >= 0 else -1
    frame_id = str(sample.frame_id) if sample.frame_id >= 0 else ""
    # A frame with nobody in it sends empty poses, which clears the overlay. A nonblocking send
    # drops the message while the socket buffer is full; the drops are counted in the sender's
    # stats and reported when the run ends. Any other failure raises.
    sender.send_metadata("pose-estimation", json.dumps(data), timestamp_ms, frame_id)
    sender.send_metadata(
        "auxiliary-visualization", json.dumps(pose.world_view_message(data)), timestamp_ms, frame_id
    )


@dataclass
class Camera:
    """One camera's graph and run, or why it could not start."""

    graph: pyneat.Graph | None = None
    run: pyneat.Run | None = None
    stream: RtspStreamInfo | None = None
    error: str = ""


def start_camera(
    config: Config, index: int, url: str, configured: RtspStreamInfo, camera: Camera
) -> None:
    """Probe one camera and start its run: RTSP to the decoder and the "frames" output, and RTSP
    to the Insight video sender. A failure is kept in camera.error."""
    try:
        # The stream's frame size and rate: the configured values, and a probe's for each 0.
        camera.stream = probe_rtsp_stream_info(url, config.boolean("input.rtsp.tcp"), configured)
        rtsp = pyneat.groups.rtsp_encoded_input(rtsp_options(config, url, camera.stream))
        camera.graph = pyneat.Graph(stream_id(index))
        camera.graph.connect(rtsp, decoder_graph(config, camera.stream))
        # A plain link lets Core tee the encoded stream to the decoder and the video sender.
        camera.graph.connect(rtsp, pyneat.groups.video_sender(video_options(config, index)))
        camera.run = camera.graph.build(run_options())
    except Exception as error:  # noqa: BLE001 - a camera's failure stops only that camera
        camera.error = str(error)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = Config.load(args.config)
    sources = config.string_list("input.source")
    configured = RtspStreamInfo(
        config.integer("input.width"), config.integer("input.height"), config.integer("input.fps")
    )
    config_dir = args.config.resolve().parent
    model_paths = {
        entry.string("id"): config_dir / entry.string("path")
        for entry in config.mapping_list("model")
    }
    pose_model = pyneat.Model(str(lookup("model.id", "pose", model_paths)), pose_options())

    metadata_senders = [
        pyneat.MetadataSender(metadata_options(config, index)) for index in range(len(sources))
    ]
    # Each camera is its own run, so a camera that drops or never answers stops only itself. Each
    # starts on its own thread, so the startup waits for the slowest camera, not for each in turn.
    cameras = [Camera() for _ in sources]
    starts = [
        threading.Thread(target=start_camera, args=(config, index, url, configured, cameras[index]))
        for index, url in enumerate(sources)
    ]
    for start in starts:
        start.start()
    for start in starts:
        start.join()
    runs: list[pyneat.Run | None] = []
    streams: list[RtspStreamInfo] = []
    for index, camera in enumerate(cameras):
        runs.append(camera.run)
        if camera.run is None:
            print(f"[warn] stream {index} stopped: {camera.error}", file=sys.stderr, flush=True)
        else:
            streams.append(camera.stream)
    if not streams:
        raise RuntimeError("no stream could be read")
    detector_model = pyneat.Model(
        str(lookup("model.id", "detector", model_paths)), detector_options(config, streams)
    )
    print(
        f"streams={len(sources)} insight={config.string('output.insight.host')} "
        f"video_ports={config.integer('output.insight.video_port_base')}+ "
        f"metadata_ports={config.integer('output.insight.metadata_port_base')}+",
        flush=True,
    )

    stop = stop_on_signals()
    blazepose = pose_model.build(pose_seed())
    try:
        sent = send_poses(runs, detector_model, blazepose, metadata_senders, config, stop)
    finally:
        for run in runs:
            if run is not None:
                run.close()
        blazepose.close()

    for index, sender in enumerate(metadata_senders):
        print(f"stream {index}: frames={sent[index]}", flush=True)
        if sender.stats().send_failures:
            print(
                f"stream {index}: {sender.stats().send_failures} metadata messages dropped",
                flush=True,
            )
    if not any(sent):
        raise RuntimeError("no stream sent a frame")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:  # noqa: BLE001 - report the cause in one line, not a traceback
        print(f"[ERR] {error}", file=sys.stderr)
        sys.exit(1)
