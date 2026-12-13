"""Unit tests for the single-stream object detector: the checks the application leaves to its
config, which tests/cpp/test_unit.cpp runs in C++ too, and the RTSP and USB options,
checked in Python only.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from tests.utils.config_cases import load_example_main, shipped_config

EXAMPLE_DIR = Path(__file__).resolve().parents[2]
COMMON_DIR = EXAMPLE_DIR / "src" / "common"

main_module = load_example_main(EXAMPLE_DIR, "single_stream_object_detector_main")

pytestmark = pytest.mark.unit


def test_shipped_config_names_a_supported_input_model_and_labels():
    """The checks the application leaves to its config: the values it reads are usable."""
    config = shipped_config(COMMON_DIR / "config.yaml")
    assert config.string("input.type") in main_module.INPUT_CODECS
    assert config.string("input.codec") in main_module.RTSP_CODECS
    assert config.string("input.codec") in main_module.DECODE_TYPES
    model_path = COMMON_DIR / config.string("model.path")
    assert model_path.name == "yolo26m_w16a16_mpk.tar.gz"
    # The packaged path reaches prebuilt-apps/models from the config file.
    assert model_path.resolve().is_relative_to(EXAMPLE_DIR.parents[2] / "models")
    # YOLO26's class IDs index the 80 COCO labels.
    labels = (EXAMPLE_DIR.parents[2] / config.string("model.labels")).read_text().splitlines()
    assert len(labels) == 80
    for key in ("input.width", "input.height", "input.fps", "input.rtsp.latency_ms",
                "inference.frames"):
        assert config.integer(key) >= 0, key
    assert config.integer("inference.max_detections") > 0
    assert 0 <= config.number("inference.min_score") <= 1
    assert 0 <= config.number("inference.nms_iou") <= 1
    for key in ("output.insight.video_port_base", "output.insight.metadata_port_base"):
        assert 1 <= config.integer(key) <= 65535, key
    # Core sends to 127.0.0.1 when the host is empty.
    assert config.string("output.insight.host")
    assert config.boolean("input.rtsp.tcp")


@pytest.mark.parametrize(
    ("codec", "configured_fps", "expected_fps"),
    [("mjpeg", 0, 30), ("h264", 0, 0), ("h265", 0, 0), ("h265", 25, 25)],
)
def test_only_mjpeg_uses_the_probed_rate_as_a_fallback(tmp_path, codec, configured_fps, expected_fps):
    """MJPEG can omit its rate. A probed 30 can mean 30000/1001 for H.264 and H.265."""
    config = yaml.safe_load((COMMON_DIR / "config.yaml").read_text(encoding="utf-8"))
    config["input"].update(codec=codec, fps=configured_fps)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    stream = main_module.RtspStreamInfo(1280, 720, configured_fps or 30)
    assert main_module.rtsp_options(shipped_config(path), stream).source_fps == expected_fps


def _usb_config(tmp_path: Path, usb_format: str) -> Path:
    """The shipped config switched to a USB camera, as the comment under input.type says."""
    config = yaml.safe_load((COMMON_DIR / "config.yaml").read_text(encoding="utf-8"))
    for key in ("codec", "rtsp"):
        config["input"].pop(key)
    config["input"] |= {
        "type": "usb",
        "source": "usb-camera-0",
        "width": 640,
        "height": 480,
        "fps": 30,
        "usb": {"format": usb_format},
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return path


@pytest.mark.parametrize("usb_format", ["mjpeg", "yuyv"])
def test_the_usb_format_selects_the_capture_the_model_input_and_the_sender(tmp_path, usb_format):
    """No camera in CI, so the options each USB stage is opened with are what is checked."""
    config = shipped_config(_usb_config(tmp_path, usb_format))
    pyneat = main_module.pyneat
    stream = main_module.RtspStreamInfo(640, 480, 30)
    yuyv = usb_format == "yuyv"

    camera = main_module.usb_camera_options(config, stream)
    assert camera.camera_name == "usb-camera-0"
    assert camera.format == (pyneat.UsbCameraFormat.YUYV if yuyv else pyneat.UsbCameraFormat.MJPEG)
    assert (camera.width, camera.height, camera.framerate_num) == (640, 480, 30)

    frame_format = pyneat.Format.YUYV if yuyv else pyneat.Format.NV16
    model = main_module.model_options(config, stream, frame_format, 50)
    assert model.preprocess.color_convert.input_format == (
        pyneat.PreprocessColorFormat.YUYV if yuyv else pyneat.PreprocessColorFormat.NV16
    )

    # YUYV frames are encoded; the camera's JPEG is forwarded.
    video = main_module.video_options(config, "usb", usb_format, stream)
    assert video.is_raw_input() == yuyv
