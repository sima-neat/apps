"""Name the people in one RTSP stream with SCRFD and ArcFace, shown in Insight.

The photos in app.gallery_dir become the gallery at start, and each face gets a name or unknown.
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path

import cv2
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

from sima_examples import detection_egress
from sima_examples.config import Config
from sima_examples.rtsp_probe import RtspStreamInfo, probe_rtsp_stream_info
from sima_examples.stop_signals import stop_on_signals
from utils import recognition, scrfd

RTSP_CODECS = {"h264": pyneat.RtspCodec.H264, "h265": pyneat.RtspCodec.H265}
DECODE_TYPES = {"h264": pyneat.SimaDecodeType.H264, "h265": pyneat.SimaDecodeType.H265}
PULL_TIMEOUT_MS = 100
# How long one SCRFD or ArcFace run on the host may take before the application stops.
MODEL_TIMEOUT_MS = 5000
# Each face costs one ArcFace run, so the frame time grows with the faces in view.
MAX_FACES = 20


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser.parse_args(argv)


def tensor_input_options(size: int) -> pyneat.ModelOptions:
    """A model fed `size` x `size` x 3 float32 tensors the host prepared."""
    options = pyneat.ModelOptions()
    options.preprocess.kind = pyneat.InputKind.Tensor
    options.preprocess.input_max_width = size
    options.preprocess.input_max_height = size
    options.preprocess.input_max_depth = 3
    return options


def detector_options(stream: RtspStreamInfo) -> pyneat.ModelOptions:
    """SCRFD on the decoded frames: the EV74 letterboxes each NV12 frame to RGB in [0, 1]."""
    options = pyneat.ModelOptions()
    options.preprocess.kind = pyneat.InputKind.Image
    options.preprocess.enable = pyneat.AutoFlag.On
    options.preprocess.color_convert.input_format = pyneat.PreprocessColorFormat.NV12
    options.preprocess.input_max_width = stream.width
    options.preprocess.input_max_height = stream.height
    options.preprocess.resize.enable = pyneat.AutoFlag.On
    # Pin the centered letterbox with black bars and the [0, 1] scaling that SCRFD was trained
    # with, and that scrfd.decode and scrfd.photo_input reproduce on the host.
    options.preprocess.resize.pad_value = 0
    options.preprocess.normalize.enable = pyneat.AutoFlag.On
    options.advanced_execution.postprocess_target = "EV74"
    return options


def rtsp_options(config: Config, stream: RtspStreamInfo) -> pyneat.RtspEncodedInputOptions:
    options = pyneat.RtspEncodedInputOptions()
    options.url = config.string("input.source")
    options.codec = config.choice("input.codec", RTSP_CODECS)
    options.tcp = config.boolean("input.rtsp.tcp")
    options.latency_ms = config.integer("input.rtsp.latency_ms")
    # input.fps declares the rate of a stream that does not announce one. A probed rate stays out:
    # it is whole, and 30 for an H.265 stream at 30000/1001 fails the build.
    if config.integer("input.fps") > 0:
        options.source_fps = config.integer("input.fps")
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


def detector_graph(detector: pyneat.Model) -> pyneat.Graph:
    """The "detector" branch -> SCRFD -> "detections" output."""
    frames = pyneat.Graph()
    frames.add(pyneat.nodes.input("detector"))
    detections = pyneat.Graph()
    detections.add(pyneat.nodes.output("detections"))
    model_graph = detector.graph()
    graph = pyneat.Graph("detector")
    graph.connect(frames, model_graph)
    graph.connect(model_graph, detections)
    return graph


def frame_graph() -> pyneat.Graph:
    """The "frame" branch -> "frame" output: the decoded frame the faces are cropped from."""
    graph = pyneat.Graph("frame")
    graph.add(pyneat.nodes.output("frame"))
    return graph


def video_options(config: Config) -> pyneat.VideoSenderOptions:
    """Send the stream to Insight as received."""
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


def arrays(tensors) -> list[np.ndarray]:
    """Each model output as float32 values. A bfloat16 value is the upper half of a float32."""
    # Core candidate: no Tensor read as float32, and to_numpy cannot export bfloat16 to NumPy.
    return [
        (np.frombuffer(tensor.copy_dense_bytes_tight(), np.uint16).astype(np.uint32) << 16).view(
            np.float32
        )
        if tensor.dtype == pyneat.TensorDType.BFloat16
        else np.asarray(tensor.to_numpy(copy=False), dtype=np.float32)
        for tensor in tensors
    ]


def run_model(model: pyneat.Model, name: str, image: np.ndarray) -> list[np.ndarray]:
    """The outputs of one host-side run of `model` on `image`."""
    try:
        return arrays(model.run([image], timeout_ms=MODEL_TIMEOUT_MS))
    except Exception as error:  # noqa: BLE001 - name the model that failed or timed out
        raise RuntimeError(f"{name}: {error}") from error


def field_tensors(sample: pyneat.Sample, label: str) -> list[pyneat.Tensor]:
    """The tensors of the field `label` of a joined sample."""
    # Core candidate: pyneat has no tensors_from_sample, so a field's tensors are read by hand.
    field = next((field for field in sample.fields if field.stream_label == label), None)
    if field is None:
        raise RuntimeError(f"the joined sample has no {label} field")
    return [field.tensor] if field.kind == pyneat.SampleKind.Tensor else list(field.tensors)


def frame_bgr(frame: pyneat.Tensor) -> np.ndarray:
    """A decoded NV12 frame as a BGR image, read plane by plane past the decoder's row padding."""
    # Core candidate: pyneat has no NV12 plane view, and copy_payload_bytes copies the frame twice.
    if not frame.is_nv12():
        raise RuntimeError("the decoded frame is not NV12")
    payload = np.frombuffer(frame.copy_payload_bytes(), dtype=np.uint8)
    planes = {plane.role: plane for plane in frame.planes}
    width, height = frame.width(), frame.height()
    luma, chroma = planes[pyneat.PlaneRole.Y], planes[pyneat.PlaneRole.UV]
    y = np.ndarray(
        (height, width),
        np.uint8,
        payload,
        luma.byte_offset,
        (luma.strides_bytes[0], 1),
    )
    uv = np.ndarray(
        (height // 2, width // 2, 2),
        np.uint8,
        payload,
        chroma.byte_offset,
        (chroma.strides_bytes[0], 2, 1),
    )
    return cv2.cvtColorTwoPlane(y, uv, cv2.COLOR_YUV2BGR_NV12)


def embed_face(arcface: pyneat.Model, bgr: np.ndarray, face: scrfd.Face) -> np.ndarray:
    """The unit-length ArcFace embedding of one face of `bgr`."""
    output = run_model(arcface, "ArcFace", recognition.aligned_face(bgr, face.landmarks))
    return recognition.unit(output[0].reshape(-1))


def build_gallery(
    config: Config, detector_path: Path, arcface: pyneat.Model
) -> recognition.Gallery:
    """Embed the best face of each photo in app.gallery_dir."""
    # The photos have many sizes, so the host letterboxes them, and this SCRFD takes tensors.
    detector = pyneat.Model(str(detector_path), tensor_input_options(scrfd.INPUT_SIZE))
    min_score = config.number("inference.min_score")

    def embed_photo(bgr: np.ndarray) -> np.ndarray | None:
        pixels, fit = scrfd.photo_input(bgr)
        faces = scrfd.decode(run_model(detector, "SCRFD", pixels), fit, min_score, 1)
        return embed_face(arcface, bgr, faces[0]) if faces else None

    return recognition.load_gallery(Path(config.string("app.gallery_dir")), embed_photo)


def send_faces(
    run: pyneat.Run,
    arcface: pyneat.Model,
    gallery: recognition.Gallery,
    metadata_sender: pyneat.MetadataSender,
    stream: RtspStreamInfo,
    config: Config,
    stop: threading.Event,
) -> int:
    """Send every frame's faces and names to Insight until inference.frames (0: no limit) or a
    stop signal; return the frame count."""
    fit = scrfd.letterbox(stream.width, stream.height)
    min_score = config.number("inference.min_score")
    threshold = config.number("app.match_threshold")
    margin = config.number("app.match_margin")
    frames = config.integer("inference.frames")
    processed = 0
    while not stop.is_set() and (frames == 0 or processed < frames):
        sample = run.pull("faces", PULL_TIMEOUT_MS)
        if sample is None:
            # Core candidate: Python pull() has no PullStatus, so None is a timeout or a closed
            # output. With one output, can_pull() tells them apart on a Core with core#1431.
            if run.last_error() or not run.running() or not run.can_pull():
                detail = run.last_error()
                raise RuntimeError(
                    "faces output closed unexpectedly" + (f": {detail}" if detail else "")
                )
            continue
        faces = scrfd.decode(arrays(field_tensors(sample, "detections")), fit, min_score, MAX_FACES)
        if faces:
            bgr = frame_bgr(field_tensors(sample, "frame")[0])
            for face in faces:
                face.class_id = recognition.match(
                    embed_face(arcface, bgr, face), gallery, threshold, margin
                )
        payload = detection_egress.serialize(
            faces,
            gallery.names,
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
    stream = probe_rtsp_stream_info(
        config.string("input.source"),
        config.boolean("input.rtsp.tcp"),
        RtspStreamInfo(
            config.integer("input.width"),
            config.integer("input.height"),
            config.integer("input.fps"),
        ),
    )
    config_dir = args.config.absolute().parent
    detector_path = config_dir / config.string("model.path")
    arcface = pyneat.Model(
        str(config_dir / config.string("app.embedding_model_path")),
        tensor_input_options(recognition.ARCFACE_SIZE),
    )
    started = time.monotonic()
    gallery = build_gallery(config, detector_path, arcface)
    print(
        f"gallery={','.join(gallery.names)} people={len(gallery.names)} "
        f"seconds={time.monotonic() - started:.1f}"
    )
    detector = pyneat.Model(str(detector_path), detector_options(stream))

    rtsp = pyneat.groups.rtsp_encoded_input(rtsp_options(config, stream))
    decoder = decoder_graph(config, stream)
    decoded = pyneat.graphs.branch("decoded", ["detector", "frame"])
    detections = detector_graph(detector)
    frames = frame_graph()
    # Pairs each frame with its detections, so every face is cropped from the frame it was in.
    faces = pyneat.graphs.combine(["frame", "detections"], "faces", pyneat.CombinePolicy.ByFrame)
    graph = pyneat.Graph()
    graph.connect(rtsp, decoder)
    # A plain link lets Core tee the encoded stream to the decoder and the video sender.
    graph.connect(rtsp, pyneat.groups.video_sender(video_options(config)))
    graph.connect(decoder, decoded)
    graph.connect(decoded, detections)
    graph.connect(decoded, frames)
    graph.connect(detections, faces)
    graph.connect(frames, faces)

    metadata_sender = pyneat.MetadataSender(metadata_options(config))
    stop = stop_on_signals()
    run = graph.build(run_options())
    print(
        f"source={config.string('input.source')} codec={config.string('input.codec')} "
        f"stream={stream.width}x{stream.height}@{stream.fps} "
        f"insight={config.string('output.insight.host')} "
        f"video={config.integer('output.insight.video_port_base')} "
        f"metadata={config.integer('output.insight.metadata_port_base')}"
    )
    started = time.monotonic()
    try:
        processed = send_faces(run, arcface, gallery, metadata_sender, stream, config, stop)
    finally:
        run.close()

    seconds = time.monotonic() - started
    # Core gap: lines printed just before exit can be lost on a pipe. flush=True narrows the race.
    print(f"processed={processed} fps={processed / seconds:.1f}", flush=True)
    if metadata_sender.stats().send_failures:
        print(f"{metadata_sender.stats().send_failures} metadata messages dropped", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:  # noqa: BLE001 - report the cause in one line, not a traceback
        print(f"[ERR] {error}", file=sys.stderr)
        sys.exit(1)
