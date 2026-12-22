"""Publish the frames of one RTSP stream as ROS 2 images.

Neat receives and decodes the stream. This node stands in for a robot's own camera driver.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import pyneat
import rclpy
from rclpy.signals import SignalHandlerOptions
from rclpy.utilities import remove_ros_args
from sensor_msgs.msg import Image

# The helpers the examples share live in <apps root>/support/python.
for apps_root in Path(__file__).resolve().parents:
    if (apps_root / "support" / "python" / "sima_examples").is_dir():
        sys.path.insert(0, str(apps_root / "support" / "python"))
        break
else:
    raise SystemExit("support/python not found above this example; reinstall the Apps package")

from sima_examples.config import Config
from sima_examples.nv12 import nv12_to_bgr
from sima_examples.ros_messages import write_image
from sima_examples.rtsp_probe import RtspStreamInfo, probe_rtsp_stream_info
from sima_examples.stop_signals import stop_on_signals

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "common" / "config.yaml"
RTSP_CODECS = {"h264": pyneat.RtspCodec.H264, "h265": pyneat.RtspCodec.H265}
DECODE_TYPES = {"h264": pyneat.SimaDecodeType.H264, "h265": pyneat.SimaDecodeType.H265}
PULL_TIMEOUT_MS = 100
# A new image replaces one that still waits, so a slow subscriber does not hold up the camera.
# ROS's default reliable QoS serves reliable and best effort subscribers.
IMAGE_DEPTH = 1


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser.parse_args(argv)


def rtsp_options(config: Config, stream: RtspStreamInfo) -> pyneat.RtspEncodedInputOptions:
    options = pyneat.RtspEncodedInputOptions()
    options.url = config.string("input.source")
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
    """Hardware decode to NV12 frames. The "frames" output keeps only the newest."""
    decode = pyneat.SimaDecodeOptions()
    decode.type = config.choice("input.codec", DECODE_TYPES)
    decode.dec_width = stream.width
    decode.dec_height = stream.height
    graph = pyneat.Graph("decoder")
    graph.add(pyneat.nodes.sima_decode(decode))
    graph.add(pyneat.nodes.output("frames", pyneat.OutputOptions.latest()))
    return graph


def run_options() -> pyneat.RunOptions:
    options = pyneat.RunOptions()
    options.preset = pyneat.RunPreset.Realtime
    options.output_memory = pyneat.OutputMemory.ZeroCopy
    return options


def check_output_open(run: pyneat.Run) -> None:
    """Raise when a pull returned nothing because the output closed, not because it timed out."""
    # Core candidate: Python pull() has no PullStatus, so None is a timeout or a closed output.
    if run.last_error() or not run.running() or not run.can_pull():
        detail = run.last_error()
        raise RuntimeError("the camera stream ended" + (f": {detail}" if detail else ""))


def main() -> int:
    stop = stop_on_signals()
    # OpenCV would spread each short job over every CPU core, which costs more than it saves.
    cv2.setNumThreads(1)
    args = parse_args(remove_ros_args(sys.argv)[1:])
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
    graph = pyneat.Graph()
    rtsp = pyneat.groups.rtsp_encoded_input(rtsp_options(config, stream))
    graph.connect(rtsp, decoder_graph(config, stream))

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    # The node never spins, so it offers no parameter services that would never answer.
    node = rclpy.create_node("camera", start_parameter_services=False)
    publisher = node.create_publisher(Image, "image", IMAGE_DEPTH)

    run = graph.build(run_options())
    print(f"camera ready: {stream.width}x{stream.height}@{stream.fps}", flush=True)
    published = 0
    try:
        while not stop.is_set():
            sample = run.pull("frames", PULL_TIMEOUT_MS)
            if sample is None:
                check_output_open(run)
                continue
            # The conversion and the copy cost CPU time, so only a frame someone reads pays it.
            if publisher.get_subscription_count() > 0:
                image = Image()
                image.header.stamp = node.get_clock().now().to_msg()
                image.header.frame_id = "camera"
                is_tensor = sample.kind == pyneat.SampleKind.Tensor
                frame = sample.tensor if is_tensor else sample.tensors[0]
                write_image(image, nv12_to_bgr(frame), "bgr8")
                publisher.publish(image)
                published += 1
                del frame
            # A zero-copy sample holds its decoded frame, so release it before the next pull.
            del sample
    finally:
        run.close()
        node.destroy_node()
        rclpy.shutdown()

    print(f"camera stopped: {published} images published", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:  # noqa: BLE001 - report the cause in one line, not a traceback
        print(f"[ERR] {error}", file=sys.stderr)
        sys.exit(1)
