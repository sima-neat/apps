"""Match a live stream's SuperPoint Open keypoints to a reference frame with LightGlue (SiMa).

The first frame with 512 keypoints becomes the reference. SuperPoint Open runs on every later
frame, LightGlue matches its keypoints to the reference's, and Insight receives the reference on
the left and the live frame on the right, with one line per match colored by its score.
"""

from __future__ import annotations

import argparse
import collections
import os
import queue
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

# The example runs frames in parallel on its own threads, so OpenBLAS uses one thread; its idle
# workers otherwise spin on every core. OpenBLAS reads this when it is first imported.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import cv2
import numpy as np
import pyneat

# The helpers the examples share live in <apps root>/support/python.
for apps_root in Path(__file__).resolve().parents:
    if (apps_root / "support" / "python" / "sima_examples").is_dir():
        sys.path.insert(0, str(apps_root / "support" / "python"))
        break
else:
    raise SystemExit("support/python not found above this example; reinstall the Apps package")

from sima_examples.config import Config
from sima_examples.rtsp_probe import RtspStreamInfo, probe_rtsp_stream_info
from sima_examples.stop_signals import stop_on_signals
from utils import lightglue, nv12_compose

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "common" / "config.yaml"
MODEL_IDS = ("superpoint_open", "lightglue_sima")
INPUT_TYPES = {name: name for name in ("rtsp", "http", "usb", "mipi")}
RTSP_CODECS = {
    "h264": pyneat.RtspCodec.H264,
    "h265": pyneat.RtspCodec.H265,
    "mjpeg": pyneat.RtspCodec.MJPEG,
}
SOURCE_TIMEOUT_MS = 20000
MODEL_TIMEOUT_MS = 10000
# Frames waiting between two stages; a full queue holds back the stage before it.
STAGE_QUEUE_DEPTH = 2
# Frames drawn at once, each on its own worker: OpenCV and numpy release the GIL.
RENDER_WORKERS = 3


@dataclass(frozen=True)
class Frame:
    """A frame's NV12 pixels and its features, None when it has fewer than 512 keypoints."""

    nv12: np.ndarray
    features: lightglue.Features | None


@dataclass(frozen=True)
class StageLinks:
    """The queues and event the three stages share."""

    # Stage 1 to 2: each frame's NV12 pixels, then None after the last.
    captured: queue.Queue = field(default_factory=lambda: queue.Queue(STAGE_QUEUE_DEPTH))
    # Stage 2 to 3: each Frame, then None after the last.
    matched: queue.Queue = field(default_factory=lambda: queue.Queue(STAGE_QUEUE_DEPTH))
    # A stage raised; the others stop.
    failed: threading.Event = field(default_factory=threading.Event)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser.parse_args(argv)


def model_paths(config: Config, config_dir: Path) -> tuple[Path, Path]:
    """The SuperPoint Open and LightGlue (SiMa) packages the two `model` entries name."""
    models = config.mapping_list("model")
    if len(models) != len(MODEL_IDS):
        raise ValueError(f"model must list two entries: {MODEL_IDS[0]}, then {MODEL_IDS[1]}")
    paths = []
    for index, (model, model_id) in enumerate(zip(models, MODEL_IDS)):
        if model.string("id") != model_id:
            raise ValueError(f"model[{index}].id must be {model_id}, got '{model.string('id')}'")
        path = config_dir / model.string("path")
        if not path.is_file():
            raise FileNotFoundError(f"model[{index}].path does not exist: {path}")
        paths.append(path)
    return paths[0], paths[1]


def stream_fps(config: Config, input_type: str) -> int:
    """input.fps, or, when it is 0, the rate an RTSP or HTTP stream reports. The encoder needs it
    before the first frame."""
    fps = config.integer("input.fps")
    if fps > 0 or input_type in ("usb", "mipi"):
        return fps
    url = config.string("input.source")
    if input_type == "rtsp":
        configured = RtspStreamInfo(
            config.integer("input.width"), config.integer("input.height"), fps
        )
        return probe_rtsp_stream_info(url, config.boolean("input.rtsp.tcp"), configured).fps
    capture = cv2.VideoCapture(url)
    fps = round(capture.get(cv2.CAP_PROP_FPS) or 0) if capture.isOpened() else 0
    capture.release()
    if fps <= 0:
        raise RuntimeError(f"could not read the frame rate of {url}; set input.fps")
    return fps


def rtsp_options(config: Config, fps: int) -> pyneat.RtspDecodedInputOptions:
    options = pyneat.RtspDecodedInputOptions()
    options.url = config.string("input.source")
    options.codec = config.choice("input.codec", RTSP_CODECS)
    options.tcp = config.boolean("input.rtsp.tcp")
    options.latency_ms = config.integer("input.rtsp.latency_ms")
    # H.264 and H.265 caps take only a configured rate: a probed 30 fails to negotiate on a
    # 30000/1001 stream.
    options.source_fps = (
        fps if options.codec == pyneat.RtspCodec.MJPEG else config.integer("input.fps")
    )
    return options


def http_options(config: Config, fps: int) -> pyneat.HttpMjpegDecodedInputOptions:
    options = pyneat.HttpMjpegDecodedInputOptions()
    options.url = config.string("input.source")
    options.ssl_strict = config.boolean("app.ssl_strict")
    options.source_fps = fps
    return options


def usb_camera_options(config: Config) -> pyneat.UsbCameraInputOptions:
    """One of the camera's MJPEG modes, exactly: width, height, and frame rate."""
    options = pyneat.UsbCameraInputOptions()
    options.camera_name = config.string("input.source")
    options.width = config.integer("input.width")
    options.height = config.integer("input.height")
    options.framerate_num = config.integer("input.fps")
    return options


def usb_decode_options(config: Config, decoded_format: pyneat.Format) -> pyneat.SimaDecodeOptions:
    options = pyneat.SimaDecodeOptions()
    options.type = pyneat.SimaDecodeType.MJPEG
    options.out_format = decoded_format
    options.dec_width = config.integer("input.width")
    options.dec_height = config.integer("input.height")
    options.dec_fps = config.integer("input.fps")
    return options


def mipi_camera_options(config: Config) -> pyneat.CameraInputOptions:
    options = pyneat.CameraInputOptions()
    # Left unset, libcamera opens its default camera.
    if config.string("input.source"):
        options.camera_name = config.string("input.source")
    options.width = config.integer("input.width")
    options.height = config.integer("input.height")
    options.framerate_num = config.integer("input.fps")
    return options


def newest_frames() -> pyneat.OutputOptions:
    """Only the newest frames wait, so a slow consumer skips frames instead of falling behind."""
    options = pyneat.OutputOptions.latest()
    options.max_buffers = 2
    return options


def source_run_options() -> pyneat.RunOptions:
    options = pyneat.RunOptions()
    options.preset = pyneat.RunPreset.Realtime
    options.queue_depth = 2
    options.output_memory = pyneat.OutputMemory.ZeroCopy
    return options


def superpoint_options(width: int, height: int) -> pyneat.ModelOptions:
    """SuperPoint Open on the frame's luma, stretched to the model input, with its best 512
    keypoints and their descriptors decoded."""
    options = pyneat.ModelOptions()
    options.preprocess.kind = pyneat.InputKind.Image
    options.preprocess.input_max_width = width
    options.preprocess.input_max_height = height
    options.preprocess.resize.mode = pyneat.ResizeMode.Stretch
    options.preprocess.resize.enable = pyneat.AutoFlag.On
    options.preprocess.color_convert.input_format = pyneat.PreprocessColorFormat.GRAY8
    # The default mean 0 and stddev 1, marked explicit, turn normalization on: pixels / 255.
    options.preprocess.normalize.has_explicit_stats = True
    options.decode_type = pyneat.BoxDecodeType.SuperPoint
    # The decode LightGlue (SiMa) was tuned for.
    options.superpoint.profile = pyneat.SuperPointProfile.MagicLeapDemoV1
    options.score_threshold = lightglue.SCORE_THRESHOLD
    options.top_k = lightglue.KEYPOINTS
    return options


def lightglue_options() -> pyneat.ModelOptions:
    """LightGlue takes keypoint features, not images."""
    options = pyneat.ModelOptions()
    options.preprocess.kind = pyneat.InputKind.Tensor
    options.preprocess.resize.enable = pyneat.AutoFlag.Off
    options.preprocess.color_convert.enable = pyneat.AutoFlag.Off
    options.preprocess.normalize.enable = pyneat.AutoFlag.Off
    return options


def pipelined_run_options() -> pyneat.RunOptions:
    """Two frames in each model, so that its stages overlap, and none dropped."""
    options = pyneat.RunOptions()
    options.queue_depth = 2
    options.overflow_policy = pyneat.OverflowPolicy.Block
    return options


def composed_input_options(width: int, height: int, fps: int) -> pyneat.InputOptions:
    options = pyneat.InputOptions()
    options.payload_type = pyneat.PayloadType.Image
    options.format = pyneat.Format.NV12
    options.width = width
    options.height = height
    options.fps_n = fps
    return options


def video_options(config: Config, width: int, height: int, fps: int) -> pyneat.VideoSenderOptions:
    """The composed frames go to Insight as H.264."""
    encode = pyneat.SimaEncodeOptions()
    encode.fps = fps
    encode.bitrate_kbps = config.integer("output.insight.bitrate_kbps")
    encode.level = lightglue.encoder_level(width, height, fps, encode.bitrate_kbps)
    options = pyneat.VideoSenderOptions.from_raw(encode)
    options.host = config.string("output.insight.host")
    options.video_port_base = config.integer("output.insight.video_port_base")
    return options


def model_input_size(superpoint: pyneat.Model) -> tuple[int, int]:
    """The frame SuperPoint's keypoints are in (sima-neat/core#1328), `(width, height)`."""
    contract = superpoint.resolved_preprocess_plan().mla_contract
    if (contract.width, contract.height) != lightglue.MODEL_INPUT_SIZE:
        width, height = lightglue.MODEL_INPUT_SIZE
        raise RuntimeError(
            f"SuperPoint input is {contract.width}x{contract.height}; "
            f"LightGlue needs {width}x{height}"
        )
    return lightglue.MODEL_INPUT_SIZE


def frame_nv12(tensor: pyneat.Tensor) -> np.ndarray:
    """A decoded NV12 or NV16 frame as one NV12 array."""
    nv16 = tensor.image_format() == pyneat.PixelFormat.NV16
    if not nv16 and not tensor.is_nv12():
        raise RuntimeError(f"unsupported decoded frame format {tensor.image_format()}")
    planes = {plane.role: plane for plane in tensor.planes}
    y, uv = planes[pyneat.PlaneRole.Y], planes[pyneat.PlaneRole.UV]
    # Core candidate: pyneat has no NV12 plane view, so the payload is copied to the host.
    return nv12_compose.nv12_from_planes(
        tensor.copy_payload_bytes(),
        tensor.width(),
        tensor.height(),
        y.byte_offset,
        y.strides_bytes[0],
        uv.byte_offset,
        uv.strides_bytes[0],
        nv16,
    )


def pull_frame(source_run: pyneat.Run) -> np.ndarray:
    """The newest decoded frame, in NV12."""
    sample = source_run.pull("frame", SOURCE_TIMEOUT_MS)
    if sample is None:
        detail = source_run.last_error() or f"none for {SOURCE_TIMEOUT_MS} ms"
        raise RuntimeError(f"no frame arrived from input.source: {detail}")
    return frame_nv12(
        sample.tensor if sample.kind == pyneat.SampleKind.Tensor else sample.tensors[0]
    )


def luma_tensor(nv12: np.ndarray) -> pyneat.Tensor:
    """The frame's Y plane, the gray image SuperPoint reads."""
    return pyneat.Tensor.from_numpy(
        nv12_compose.luma_plane(nv12),
        copy=True,
        image_format=pyneat.PixelFormat.GRAY8,
    )


def decode_features(outputs: list[pyneat.Tensor]) -> lightglue.Features | None:
    """The frame's 512 best keypoints, or None when SuperPoint found fewer."""
    decoded = pyneat.decode_superpoint(list(outputs))[0]
    keypoints = decoded.keypoints.to_numpy(copy=True)
    if len(keypoints) > lightglue.KEYPOINTS:
        raise RuntimeError(f"SuperPoint returned more than {lightglue.KEYPOINTS} keypoints")
    if len(keypoints) < lightglue.KEYPOINTS:
        return None
    return lightglue.Features(keypoints, decoded.descriptors.to_numpy(copy=True))


def lightglue_inputs(features: lightglue.Features) -> list[pyneat.Tensor]:
    """One image's half of LightGlue's inputs: its keypoints' encoding and descriptors."""
    return [
        pyneat.Tensor.from_numpy(
            np.ascontiguousarray(array, np.float32).reshape(1, 1, lightglue.KEYPOINTS, -1),
            copy=True,
        )
        for array in (lightglue.lightglue_encoding(features.keypoints), features.descriptors)
    ]


def image_plane(
    role: pyneat.PlaneRole, offset: int, rows: int, width: int, pitch: int
) -> pyneat.Plane:
    plane = pyneat.Plane()
    plane.role = role
    plane.byte_offset = offset
    plane.shape = [rows, width]
    plane.strides_bytes = [pitch, 1]
    return plane


def encoder_tensor(nv12: np.ndarray) -> pyneat.Tensor:
    """An NV12 array as a DSP tensor in the encoder's layout."""
    height, width = nv12_compose.nv12_height(nv12), nv12.shape[1]
    aligned, pitch, rows = nv12_compose.pad_nv12_for_encoder(nv12)
    tensor = pyneat.Tensor.from_numpy(
        aligned, image_format=pyneat.PixelFormat.NV12, memory=pyneat.TensorMemory.CPU
    )
    # Core 0.6.2's from_numpy describes no NV12 planes, and no release knows of the padding.
    tensor.planes = [
        image_plane(pyneat.PlaneRole.Y, 0, height, width, pitch),
        image_plane(pyneat.PlaneRole.UV, pitch * rows, height // 2, width, pitch),
    ]
    tensor.shape = [height, width]
    tensor.strides_bytes = [pitch, 1]
    return tensor.cvu()


def put_unless_failed(items: queue.Queue, item: object, failed: threading.Event) -> bool:
    while not failed.is_set():
        try:
            items.put(item, timeout=0.1)
            return True
        except queue.Full:
            continue
    return False


def get_unless_failed(items: queue.Queue, failed: threading.Event) -> object | None:
    while not failed.is_set():
        try:
            return items.get(timeout=0.1)
        except queue.Empty:
            continue
    return None


def capture_reference(
    source_run: pyneat.Run, superpoint_runner: pyneat.ModelRunner, stop: threading.Event
) -> Frame | None:
    """The first frame with 512 keypoints, or None when the run stops first."""
    while not stop.is_set():
        nv12 = pull_frame(source_run)
        features = decode_features(
            superpoint_runner.run([luma_tensor(nv12)], timeout_ms=MODEL_TIMEOUT_MS)
        )
        if features is not None:
            return Frame(nv12, features)
    return None


def capture_frames(
    source_run: pyneat.Run,
    superpoint_runner: pyneat.ModelRunner,
    frames: int,
    stop: threading.Event,
    links: StageLinks,
) -> None:
    """Stage 1: each newest frame's luma into SuperPoint and its pixels to stage 2, until `frames`
    (0: no limit) or a stop signal."""
    count = 0
    try:
        while not stop.is_set() and (frames == 0 or count < frames):
            nv12 = pull_frame(source_run)
            if not superpoint_runner.push([luma_tensor(nv12)]):
                raise RuntimeError("SuperPoint rejected a frame")
            if not put_unless_failed(links.captured, nv12, links.failed):
                break
            count += 1
        put_unless_failed(links.captured, None, links.failed)
    finally:
        superpoint_runner.close_input()


def match_frames(
    superpoint_runner: pyneat.ModelRunner,
    lightglue_runner: pyneat.ModelRunner,
    reference_inputs: list[pyneat.Tensor],
    links: StageLinks,
) -> None:
    """Stage 2: each frame's SuperPoint features into LightGlue, beside the reference's."""
    try:
        while (nv12 := get_unless_failed(links.captured, links.failed)) is not None:
            sample = superpoint_runner.pull(MODEL_TIMEOUT_MS)
            # Core 0.6.2 returns an empty sample where newer releases return None.
            if sample is None or not sample.tensors:
                if links.failed.is_set():
                    break
                raise RuntimeError(f"SuperPoint returned no output for {MODEL_TIMEOUT_MS} ms")
            features = decode_features(sample.tensors)
            if features is not None and not lightglue_runner.push(
                reference_inputs + lightglue_inputs(features)
            ):
                raise RuntimeError("LightGlue rejected a frame")
            if not put_unless_failed(links.matched, Frame(nv12, features), links.failed):
                break
        put_unless_failed(links.matched, None, links.failed)
    finally:
        lightglue_runner.close_input()


def publish_frames(
    config: Config,
    lightglue_runner: pyneat.ModelRunner,
    insight_run: pyneat.Run,
    reference: Frame,
    point_scale: np.ndarray,
    stats: nv12_compose.MatchStats,
    links: StageLinks,
) -> None:
    """Stage 3: each frame's matches drawn beside the reference on worker threads, and sent to
    Insight in order."""
    threshold = config.number("app.match_threshold")
    save_dir, save_every = config.string("output.dir"), config.integer("output.save_every")
    width = reference.nv12.shape[1]

    def render(
        frame: Frame, scores: np.ndarray | None, fps: float, sample_inliers: bool
    ) -> nv12_compose.Rendered:
        if scores is None:
            lines, steps = np.empty((0, 4), int), np.empty(0, int)
            status = f"LightGlue: fewer than {lightglue.KEYPOINTS} keypoints, not matched"
            canvas = nv12_compose.compose_frame(reference.nv12, frame.nv12, lines, steps, status)
            return nv12_compose.Rendered(canvas, None, None)
        lines, line_scores = lightglue.match_lines(
            lightglue.lightglue_matches(scores, threshold),
            reference.features,
            frame.features,
            point_scale,
            width,
        )
        steps = nv12_compose.color_steps(line_scores, threshold)
        status = f"LightGlue: {len(lines)} matches, {fps:.1f} fps"
        canvas = nv12_compose.compose_frame(reference.nv12, frame.nv12, lines, steps, status)
        inliers = lightglue.inlier_ratio(lines) if sample_inliers else None
        return nv12_compose.Rendered(canvas, len(lines), inliers)

    def send(rendered: nv12_compose.Rendered) -> None:
        if not insight_run.push([encoder_tensor(rendered.canvas)]):
            raise RuntimeError("Insight video push failed")
        stats.record(rendered)
        if save_dir and save_every > 0 and stats.frames % save_every == 0:
            path = Path(save_dir) / f"frame_{stats.frames:06d}.jpg"
            if not cv2.imwrite(str(path), cv2.cvtColor(rendered.canvas, cv2.COLOR_YUV2BGR_NV12)):
                raise RuntimeError(f"could not save {path}")

    rendering: collections.deque = collections.deque()
    received = 0
    with ThreadPoolExecutor(RENDER_WORKERS, thread_name_prefix="render") as pool:
        while (frame := get_unless_failed(links.matched, links.failed)) is not None:
            scores = None
            if frame.features is not None:
                sample = lightglue_runner.pull(MODEL_TIMEOUT_MS)
                if sample is None or not sample.tensors:
                    if links.failed.is_set():
                        break
                    raise RuntimeError(f"LightGlue returned no output for {MODEL_TIMEOUT_MS} ms")
                # Copied, so that the runner reuses its output while the workers draw.
                scores = sample.tensors[0].to_numpy(copy=True)
            sample_inliers = received % nv12_compose.INLIER_SAMPLE_INTERVAL == 0
            rendering.append(pool.submit(render, frame, scores, stats.recent_fps(), sample_inliers))
            received += 1
            if len(rendering) == RENDER_WORKERS:
                send(rendering.popleft().result())
        while rendering:
            send(rendering.popleft().result())


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = Config.load(args.config)
    superpoint_path, lightglue_path = model_paths(config, args.config.absolute().parent)
    input_type = config.choice("input.type", INPUT_TYPES)
    fps = stream_fps(config, input_type)
    if config.string("output.dir"):
        Path(config.string("output.dir")).mkdir(parents=True, exist_ok=True)
    # Frames run in parallel on the example's own threads, so each OpenCV call uses one.
    cv2.setNumThreads(1)
    stop = stop_on_signals()

    source = pyneat.Graph("source")
    if input_type == "rtsp":
        source.add(pyneat.groups.rtsp_decoded_input(rtsp_options(config, fps)))
    elif input_type == "http":
        source.add(pyneat.groups.http_mjpeg_decoded_input(http_options(config, fps)))
    elif input_type == "usb":
        camera_options = usb_camera_options(config)
        camera = pyneat.usb_camera_info(camera_options)
        source.add(pyneat.nodes.usb_camera_input(camera_options, camera))
        source.add(pyneat.nodes.sima_decode(usb_decode_options(config, camera.decoded_format)))
    else:
        source.add(pyneat.nodes.camera_input(mipi_camera_options(config)))
    source.add(pyneat.nodes.output("frame", newest_frames()))

    # Closed in reverse order.
    runs = []
    try:
        source_run = source.build(source_run_options())
        runs.append(source_run)
        first = pull_frame(source_run)
        height, width = nv12_compose.nv12_height(first), first.shape[1]

        superpoint = pyneat.Model(str(superpoint_path), superpoint_options(width, height))
        model_width, model_height = model_input_size(superpoint)
        point_scale = np.array([width / model_width, height / model_height], np.float32)
        superpoint_runner = superpoint.build(
            [luma_tensor(first)], run_options=pipelined_run_options()
        )
        runs.append(superpoint_runner)
        reference = capture_reference(source_run, superpoint_runner, stop)
        if reference is None:
            return 0

        # The reference's inputs are made once and sent with every live frame's.
        reference_inputs = lightglue_inputs(reference.features)
        matcher = pyneat.Model(str(lightglue_path), lightglue_options())
        lightglue_runner = matcher.build(reference_inputs * 2, run_options=pipelined_run_options())
        runs.append(lightglue_runner)

        insight = pyneat.Graph("insight")
        insight.add(pyneat.nodes.input(composed_input_options(2 * width, height, fps)))
        insight.add(pyneat.groups.video_sender(video_options(config, 2 * width, height, fps)))
        seed = np.zeros((first.shape[0], 2 * width), np.uint8)
        insight_run = insight.build([encoder_tensor(seed)])
        runs.append(insight_run)

        host = config.string("output.insight.host")
        video_port = config.integer("output.insight.video_port_base")
        print(
            f"source={input_type} stream={width}x{height}@{fps} matcher=LightGlue "
            f"insight={host}:{video_port}",
            flush=True,
        )

        stats = nv12_compose.MatchStats()
        links = StageLinks()
        errors: list[BaseException] = []

        def run_stage(stage, *stage_args) -> None:
            """Run one stage; its error stops the others and is raised after they end."""
            try:
                stage(*stage_args)
            except BaseException as error:  # noqa: BLE001
                errors.append(error)
                links.failed.set()
                superpoint_runner.close_input()
                lightglue_runner.close_input()

        # Read before the worker threads start: a config error raised after it would leave them
        # waiting on queues that no stage closes.
        frames = config.integer("inference.frames")
        match = (match_frames, superpoint_runner, lightglue_runner, reference_inputs, links)
        publish = (publish_frames, config, lightglue_runner, insight_run, reference, point_scale)
        threads = [
            threading.Thread(target=run_stage, args=match),
            threading.Thread(target=run_stage, args=(*publish, stats, links)),
        ]
        for thread in threads:
            thread.start()
        run_stage(capture_frames, source_run, superpoint_runner, frames, stop, links)
        for thread in threads:
            thread.join()
        if errors:
            raise errors[0]
    finally:
        for run in reversed(runs):
            run.close()

    print(f"{stats.summary()} video_sender={host}:{video_port}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:  # noqa: BLE001 - report the cause in one line, not a traceback
        print(f"[ERR] {error}", file=sys.stderr)
        sys.exit(1)
