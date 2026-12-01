"""Run one detection, segmentation, pose, classification, or depth model on a MIPI camera.

Insight receives the camera's video and, for every detection, segmentation, or pose result, its
boxes, outlines, or skeletons. Classification and depth results are printed.
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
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

from sima_examples import detection_egress, pose_egress, segmentation_egress
from sima_examples.config import Config
from sima_examples.labels import load_labels
from sima_examples.stop_signals import stop_on_signals
from utils import results

DETECTION = "object-detection"
SEGMENTATION = "segmentation"
POSE = "pose-estimation"
CLASSIFICATION = "classification"
DEPTH = "depth"
# Each ID's box decode, None for a model whose output the host reads, and its result type.
MODEL_IDS = {
    "yolo26": (pyneat.BoxDecodeType.YoloV26, DETECTION),
    "yolo26-seg": (pyneat.BoxDecodeType.YoloV26Seg, SEGMENTATION),
    "yolo26-pose": (pyneat.BoxDecodeType.YoloV26Pose, POSE),
    "ssd-mobilenet-v2": (pyneat.BoxDecodeType.Ssd, DETECTION),
    "resnet-50": (None, CLASSIFICATION),
    "midas-small": (None, DEPTH),
}
# SSD-MobileNet V2 scores the 91 COCO class IDs, whichever label file the config names.
SSD_CLASSES = 91
DATA_KEYS = {SEGMENTATION: "segments", POSE: "poses"}
# Printed, not sent: Insight has no depth message, and this example sends no classification
# message but prints the top class.
RESULT_LINES = {CLASSIFICATION: results.classification_line, DEPTH: results.depth_line}
PRINT_INTERVAL_S = 1.0
# How long the app waits for a result, from the start and between results, before it stops with
# an error; the first result also waits for Core to build the pipeline on the first frame.
RESULT_DEADLINE_S = 30.0
PULL_TIMEOUT_MS = 100


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser.parse_args(argv)


def model_options(
    config: Config,
    decode_type: pyneat.BoxDecodeType | None,
    result_type: str,
    camera: pyneat.CameraInputOptions,
    max_detections: int,
) -> pyneat.ModelOptions:
    """The camera's NV12 frames in, prepared as each model was trained; for a detector, boxes out
    of Core's box decode."""
    options = pyneat.ModelOptions()
    options.preprocess.kind = pyneat.InputKind.Image
    options.preprocess.enable = pyneat.AutoFlag.On
    options.preprocess.color_convert.input_format = pyneat.PreprocessColorFormat.NV12
    # Lets camera modes above Core's 1920x1080 default in.
    options.preprocess.input_max_width = camera.width
    options.preprocess.input_max_height = camera.height
    if result_type == CLASSIFICATION:
        # ResNet-50's ImageNet evaluation: shorter side to 256, then the centered model input.
        options.preprocess.resize.mode = pyneat.ResizeMode.Crop
        options.preprocess.resize.shorter_side = 256
        # Antialiased, like the Pillow resize the model was evaluated with.
        options.preprocess.resize.interpolation = pyneat.ResizeInterpolation.BilinearAntialiased
        options.preprocess.preset = pyneat.NormalizePreset.ImageNet
        return options
    if result_type == DEPTH:
        # MiDaS takes the whole frame resized to its square input, with ImageNet's statistics.
        options.preprocess.resize.enable = pyneat.AutoFlag.On
        options.preprocess.resize.mode = pyneat.ResizeMode.Stretch
        options.preprocess.preset = pyneat.NormalizePreset.ImageNet
        return options
    if decode_type == pyneat.BoxDecodeType.Ssd:
        # The SSD decoder needs a Stretch resize; Core's default is Letterbox.
        options.preprocess.resize.enable = pyneat.AutoFlag.On
        options.preprocess.resize.mode = pyneat.ResizeMode.Stretch
        # TensorFlow's SSD-MobileNet V2 was trained on pixels scaled to -1 to 1: mean 0.5 and
        # stddev 0.5 per channel, on pixels scaled to 0-1.
        options.preprocess.normalize.mean = [0.5, 0.5, 0.5]
        options.preprocess.normalize.stddev = [0.5, 0.5, 0.5]
        options.preprocess.normalize.has_explicit_stats = True
        options.preprocess.color_convert.output_format = pyneat.PreprocessColorFormat.RGB
        options.num_classes = SSD_CLASSES
    else:
        options.preprocess.preset = pyneat.NormalizePreset.COCO_YOLO
    # The pose head scores one class, person, while the package declares the 80 COCO classes.
    if decode_type == pyneat.BoxDecodeType.YoloV26Pose:
        options.num_classes = 1
    options.decode_type = decode_type
    options.score_threshold = config.number("inference.min_score")
    options.nms_iou_threshold = config.number("inference.nms_iou")
    options.top_k = max_detections
    return options


def camera_options(config: Config) -> pyneat.CameraInputOptions:
    """One of the camera's modes: width, height, and frame rate."""
    options = pyneat.CameraInputOptions()
    options.width = config.integer("input.width")
    options.height = config.integer("input.height")
    options.framerate_num = config.integer("input.fps")
    return options


def model_graph(model: pyneat.Model, camera_buffer: str) -> pyneat.Graph:
    """Camera frames -> model -> "results" output."""
    # The model's first stage finds the camera's frames by the camera's buffer name.
    route = pyneat.ModelRouteOptions()
    route.upstream_name = camera_buffer
    route.buffer_name = camera_buffer
    graph = model.graph(route)
    graph.add(pyneat.nodes.output("results"))
    return graph


def model_link() -> pyneat.GraphLinkOptions:
    """Pass the model the newest frame, so a slow model cannot hold back the camera."""
    link = pyneat.GraphLinkOptions()
    link.policy = pyneat.GraphLinkPolicy.RealtimeLatestByStream
    return link


def video_options(
    config: Config, camera: pyneat.CameraInputOptions
) -> pyneat.VideoSenderOptions:
    """Encode the camera's frames as H.264 for Insight, at the camera's frame rate."""
    encode = pyneat.SimaEncodeOptions()
    encode.fps = camera.framerate_num
    options = pyneat.VideoSenderOptions.from_raw(encode)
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


def result_entries(
    tensors: list[pyneat.Tensor],
    result_type: str,
    labels: list[str],
    camera: pyneat.CameraInputOptions,
    max_detections: int,
) -> list[dict]:
    """The `segments` or `poses` entries of one result. A frame with nothing found decodes to
    tensors with zero rows."""
    frame = (camera.width, camera.height)
    entries = []
    if result_type == SEGMENTATION:
        for item in pyneat.decode_segmentation(
            tensors, clamp_to=frame, top_k=max_detections, strict=True
        ):
            entries += segmentation_egress.decoded_segments(
                item, labels, camera.width, camera.height
            )
        return entries
    for item in pyneat.decode_pose(tensors, clamp_to=frame, top_k=max_detections, strict=True):
        entries += pose_egress.decoded_poses(item)
    return entries


def send_result(
    metadata_sender: pyneat.MetadataSender,
    sample: pyneat.Sample,
    result_type: str,
    labels: list[str],
    camera: pyneat.CameraInputOptions,
    max_detections: int,
) -> int:
    """Send one result to Insight; return the entries the metadata budget left out."""
    tensors = sample_tensors(sample)
    # A nonblocking send drops the message while the socket buffer is full; the drops are
    # counted in the sender's stats and reported when the run ends. Any other failure raises.
    if result_type == DETECTION:
        boxes = pyneat.detections.decode_bbox_tensor(
            tensors[0], camera.width, camera.height, max_detections, strict=True
        ).boxes
        metadata_sender.send_raw_json(
            detection_egress.serialize(
                boxes,
                labels,
                camera.width,
                camera.height,
                detection_egress.frame_metadata(sample, 0),
            )
        )
        return 0
    data, left_out = segmentation_egress.data_json(
        DATA_KEYS[result_type],
        result_entries(tensors, result_type, labels, camera, max_detections),
    )
    metadata_sender.send_metadata(
        result_type,
        data,
        sample.pts_ns // 1_000_000 if sample.pts_ns >= 0 else -1,
        str(sample.frame_id) if sample.frame_id >= 0 else "",
    )
    return left_out


def send_results(
    run: pyneat.Run,
    metadata_sender: pyneat.MetadataSender,
    result_type: str,
    labels: list[str],
    camera: pyneat.CameraInputOptions,
    max_detections: int,
    frames: int,
    stop: threading.Event,
) -> tuple[int, int]:
    """Send every result to Insight, or print one at most every PRINT_INTERVAL_S, until `frames`
    (0: no limit) or a stop signal. Returns the results and the entries the budget left out."""
    processed = 0
    left_out = 0
    next_print_s = 0.0
    deadline_s = time.monotonic() + RESULT_DEADLINE_S
    while not stop.is_set() and (frames == 0 or processed < frames):
        sample = run.pull("results", PULL_TIMEOUT_MS)
        if sample is None:
            # Core candidate: Python pull() has no PullStatus, so None is a timeout or a closed
            # output. With one output, can_pull() tells them apart on a Core with core#1431.
            if run.last_error() or not run.running() or not run.can_pull():
                detail = run.last_error()
                raise RuntimeError(
                    "results output closed unexpectedly" + (f": {detail}" if detail else "")
                )
            if time.monotonic() > deadline_s:
                raise RuntimeError(f"no result from the camera for {RESULT_DEADLINE_S:g} s")
            continue
        deadline_s = time.monotonic() + RESULT_DEADLINE_S
        if result_type in RESULT_LINES:
            if time.monotonic() >= next_print_s:
                print(RESULT_LINES[result_type](sample_tensors(sample)[0].to_numpy()), flush=True)
                next_print_s = time.monotonic() + PRINT_INTERVAL_S
        else:
            left_out += send_result(
                metadata_sender, sample, result_type, labels, camera, max_detections
            )
        processed += 1
    return processed, left_out


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = Config.load(args.config)
    model_id = config.string("model.id")
    decode_type, result_type = config.choice("model.id", MODEL_IDS)
    camera = camera_options(config)
    # The detectors' class IDs index the labels directly; the other results carry no label.
    labels = (
        load_labels(Path(config.string("model.labels")))
        if result_type in (DETECTION, SEGMENTATION)
        else []
    )
    # Used by both the model and the decode of its results; classification and depth decode none.
    max_detections = config.integer("inference.max_detections") if decode_type is not None else 0
    model_path = args.config.resolve().parent / config.string("model.path")
    model = pyneat.Model(
        str(model_path), model_options(config, decode_type, result_type, camera, max_detections)
    )

    source = pyneat.Graph("camera")
    source.add(pyneat.nodes.camera_input(camera))
    graph = pyneat.Graph()
    graph.connect(source, model_graph(model, camera.buffer_name), model_link())
    # A plain link sends Insight every frame the camera delivers, so each result has its frame.
    graph.connect(source, pyneat.groups.video_sender(video_options(config, camera)))
    metadata_sender = pyneat.MetadataSender(metadata_options(config))
    print(
        f"mipi-multi-model {model_id}: MIPI camera "
        f"({camera.width}x{camera.height}@{camera.framerate_num}) "
        f"-> Insight {config.string('output.insight.host')} "
        f"video={config.integer('output.insight.video_port_base')} "
        f"metadata={config.integer('output.insight.metadata_port_base')}"
    )

    stop = stop_on_signals()
    run = graph.build(run_options())
    try:
        processed, left_out = send_results(
            run,
            metadata_sender,
            result_type,
            labels,
            camera,
            max_detections,
            config.integer("inference.frames"),
            stop,
        )
    finally:
        run.close()

    # Core candidate (apps#673): stdout may not be flushed at exit, so each line is.
    if result_type in RESULT_LINES:
        print(f"mipi-multi-model {model_id}: processed {processed} results", flush=True)
    else:
        print(f"mipi-multi-model {model_id}: sent {processed} results to Insight", flush=True)
    if left_out:
        print(f"{left_out} {DATA_KEYS[result_type]} over the metadata budget", flush=True)
    if metadata_sender.stats().send_failures:
        print(f"{metadata_sender.stats().send_failures} metadata messages dropped", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:  # noqa: BLE001 - report the cause in one line, not a traceback
        print(f"[ERR] {error}", file=sys.stderr)
        sys.exit(1)
