"""Unit tests for the detection-to-VLM example: the checks the application leaves to its config."""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.utils.config_cases import load_example_main

EXAMPLE_DIR = Path(__file__).resolve().parents[2]
COMMON_DIR = EXAMPLE_DIR / "src" / "common"

main_module = load_example_main(EXAMPLE_DIR, "detection_to_vlm_assistant_main")

pytestmark = pytest.mark.unit

STREAM = main_module.RtspStreamInfo(1920, 1080, 30)


def _shipped_config():
    return main_module.Config.load(COMMON_DIR / "config.yaml")


def test_shipped_config_names_a_supported_input_model_and_labels():
    """The checks the application leaves to its config: the values it reads are usable."""
    config = main_module.Config.load(COMMON_DIR / "config.yaml")
    assert config.string("input.type") in main_module.INPUT_TYPES
    # A camera is opened in the mode the config names, so every value has to be set.
    for key in ("input.width", "input.height", "input.fps"):
        assert config.integer(key) > 0, key
    # A MIPI camera needs no source; a USB camera's ID goes here.
    assert isinstance(config.string("input.source"), str)

    model_path = COMMON_DIR / config.string("model.path")
    assert model_path.name == "yolo26m_w16a16_mpk.tar.gz"
    # The packaged path reaches prebuilt-apps/models from the config file.
    assert model_path.resolve().is_relative_to(EXAMPLE_DIR.parents[2] / "models")
    # YOLO26's class IDs index the 80 COCO labels.
    labels = (EXAMPLE_DIR.parents[2] / config.string("model.labels")).read_text().splitlines()
    assert len(labels) == 80

    assert config.integer("inference.frames") >= 0
    assert config.integer("inference.max_detections") > 0
    assert 0 <= config.number("inference.min_score") <= 1
    assert 0 <= config.number("inference.nms_iou") <= 1
    for key in ("output.insight.video_port_base", "output.insight.metadata_port_base"):
        assert 1 <= config.integer(key) <= 65535, key
    assert config.string("output.insight.host")


def test_unsupported_input_type_is_rejected_by_name():
    """main() names the key and the supported values, rather than failing later in the graph."""
    with pytest.raises(ValueError, match=r"input.type: unknown value"):
        main_module.main(["--config", str(_config_with_input_type("rtsp"))])


def _config_with_input_type(input_type: str, source: str | None = None) -> Path:
    import tempfile

    # The Insight host is set so the run gets past require_set.
    text = (COMMON_DIR / "config.yaml").read_text().replace(
        "  type: mipi", f"  type: {input_type}", 1
    ).replace("<insight-host-ip>", "127.0.0.1")
    if source is not None:
        text = re.sub(r"^  source: .*$", f"  source: {source}", text, count=1, flags=re.M)
    path = Path(tempfile.mkdtemp()) / "config.yaml"
    path.write_text(text)
    return path


def test_the_mipi_path_feeds_the_model_and_the_sender_from_the_camera():
    """No camera in CI, so the options each MIPI stage is opened with are what is checked."""
    config = _shipped_config()

    camera = main_module.mipi_camera_options(STREAM)
    assert (camera.width, camera.height, camera.framerate_num) == (1920, 1080, 30)
    # The camera's own buffer name, not one the config invents.
    assert camera.buffer_name

    route = main_module.mipi_model_route(camera.buffer_name)
    assert route.upstream_name == camera.buffer_name

    # The sender encodes the camera's raw frames at the camera's rate.
    video = main_module.video_options(config, "mipi", STREAM)
    assert video.host == config.string("output.insight.host")
    assert video.video_port_base == config.integer("output.insight.video_port_base")


def test_the_usb_path_opens_the_named_camera_and_sends_to_the_same_insight():
    """No camera in CI, so the options each USB stage is opened with are what is checked."""
    config = _shipped_config()

    usb = main_module.Config.load(_config_with_input_type("usb", source="usb-camera-0"))
    camera = main_module.usb_camera_options(usb, STREAM)
    assert camera.camera_name == "usb-camera-0"
    assert (camera.width, camera.height, camera.framerate_num) == (1920, 1080, 30)

    video = main_module.video_options(config, "usb", STREAM)
    assert video.host == config.string("output.insight.host")
    assert video.video_port_base == config.integer("output.insight.video_port_base")


def test_the_model_preprocess_follows_the_cameras_frame_format():
    """NV12 from a MIPI camera, NV16 from a 4:2:2 USB camera."""
    config = _shipped_config()
    pyneat = main_module.pyneat
    max_detections = config.integer("inference.max_detections")

    nv12 = main_module.model_options(config, STREAM, pyneat.Format.NV12, max_detections)
    assert nv12.preprocess.color_convert.input_format == pyneat.PreprocessColorFormat.NV12
    assert nv12.decode_type == pyneat.BoxDecodeType.YoloV26
    assert nv12.top_k == max_detections
    assert (nv12.preprocess.input_max_width, nv12.preprocess.input_max_height) == (1920, 1080)

    nv16 = main_module.model_options(config, STREAM, pyneat.Format.NV16, max_detections)
    assert nv16.preprocess.color_convert.input_format == pyneat.PreprocessColorFormat.NV16


def test_the_model_link_takes_the_newest_frame():
    """A slow model drops frames rather than holding back the camera."""
    pyneat = main_module.pyneat
    assert main_module.model_link().policy == pyneat.GraphLinkPolicy.RealtimeLatestByStream


def test_a_sample_without_a_bbox_tensor_names_what_arrived():
    with pytest.raises(RuntimeError, match="expected a BBOX tensor"):
        main_module.decode_boxes(SimpleNamespace(kind="audio", tensors=[]), STREAM, 50)


class _RunThatTimesOutThenCloses:
    """A run whose only output times out once, then closes cleanly: pull returns None both
    times, and only can_pull() tells them apart."""

    def __init__(self):
        self.pulls = 0

    def pull(self, name, _timeout_ms):
        assert name == "detections"
        self.pulls += 1
        if self.pulls > 2:
            raise AssertionError("kept polling after the detections output closed")
        return None

    def last_error(self):
        return ""

    def running(self):
        return True

    def can_pull(self):
        return self.pulls < 2


def test_send_tracks_waits_on_a_timeout_and_stops_when_the_detections_output_closes():
    """A clean end of stream leaves running() true and last_error() empty, so can_pull() is
    what ends the loop."""
    run = _RunThatTimesOutThenCloses()
    with pytest.raises(RuntimeError, match="detections output closed unexpectedly$"):
        main_module.send_tracks(
            run,
            main_module.tracker.MultiClassTracker([]),
            None,
            [],
            STREAM,
            50,
            0,
            threading.Event(),
        )
    assert run.pulls == 2


def test_a_usb_mode_rtp_jpeg_cannot_carry_is_rejected_by_name():
    """A real camera mode outside RTP/JPEG's sides fails here, not inside graph.build()."""
    main_module.require_rtp_jpeg_dimensions(STREAM)
    # Both are C920 modes that v4l2 reports and RTP/JPEG cannot carry.
    with pytest.raises(ValueError, match="input.height=90"):
        main_module.require_rtp_jpeg_dimensions(main_module.RtspStreamInfo(160, 90, 30))
    with pytest.raises(ValueError, match="input.height=180"):
        main_module.require_rtp_jpeg_dimensions(main_module.RtspStreamInfo(320, 180, 30))
    with pytest.raises(ValueError, match="input.width=2048"):
        main_module.require_rtp_jpeg_dimensions(main_module.RtspStreamInfo(2048, 1080, 30))


def test_shipped_config_names_tracked_classes_the_model_can_detect():
    """Every tracked class resolves to a label of the model, with usable settings."""
    config = _shipped_config()
    labels = (EXAMPLE_DIR.parents[2] / config.string("model.labels")).read_text().splitlines()
    settings = main_module.class_settings(config, labels)
    assert [labels[entry.class_id] for entry in settings] == ["person", "car"]
    for entry in settings:
        # Ordered and in range. The detector's floor has to let the low-score stage see the
        # detections it recovers tracks with, or that stage is dead code.
        assert (
            0
            <= config.number("inference.min_score")
            <= entry.low_score_threshold
            <= entry.high_score_threshold
            <= entry.new_track_threshold
            <= 1
        ), labels[entry.class_id]
        assert 0 < entry.match_iou_threshold <= 1, labels[entry.class_id]
        assert 0 < entry.low_match_iou_threshold <= 1, labels[entry.class_id]
        assert entry.max_missing_frames > 0, labels[entry.class_id]
        assert entry.min_confirmed_hits >= 1, labels[entry.class_id]
        # position_noise seeds the covariance. At 0 every term of a coordinate stays 0, so
        # the Kalman gain divides by zero on the first update of a matched track.
        assert entry.position_noise > 0, labels[entry.class_id]
        assert entry.velocity_noise > 0, labels[entry.class_id]


def _box(x1, y1, x2, y2, score=0.9, class_id=0):
    return SimpleNamespace(x1=x1, y1=y1, x2=x2, y2=y2, score=score, class_id=class_id)


def test_a_track_keeps_its_id_across_frames_and_waits_for_its_confirmed_hits():
    """One ID per object, published only once the class's min_confirmed_hits is reached."""
    config = _shipped_config()
    labels = (EXAMPLE_DIR.parents[2] / config.string("model.labels")).read_text().splitlines()
    settings = main_module.class_settings(config, labels)
    person = next(entry for entry in settings if labels[entry.class_id] == "person")
    multi_tracker = main_module.tracker.MultiClassTracker(settings)

    # The first sighting of an object is not published: a one-frame false positive would
    # otherwise reach Insight, and later a VLM request.
    assert multi_tracker.update([_box(100, 100, 200, 300)], 0) == []
    ids = set()
    for frame in range(1, person.min_confirmed_hits + 4):
        tracks = multi_tracker.update([_box(100 + frame, 100, 200 + frame, 300)], frame)
        assert len(tracks) == 1
        ids.add(tracks[0].track_id)
    assert len(ids) == 1, "the same object kept one track ID"


def test_the_published_message_carries_the_track_id_and_its_label():
    """The tracking message Insight colours per track, as detection_egress builds it."""
    config = _shipped_config()
    labels = (EXAMPLE_DIR.parents[2] / config.string("model.labels")).read_text().splitlines()
    settings = main_module.class_settings(config, labels)
    multi_tracker = main_module.tracker.MultiClassTracker(settings)
    for frame in range(4):
        tracks = multi_tracker.update([_box(100, 100, 200, 300)], frame)

    payload = json.loads(
        main_module.detection_egress.serialize_tracks(
            tracks,
            labels,
            STREAM.width,
            STREAM.height,
            main_module.detection_egress.FrameMetadata(stream_index=0, stream_id="s0", pts_ns=0),
        )
    )
    assert payload["type"] == "tracking"
    entry = payload["data"]["tracks"][0]
    assert entry["id"] == str(tracks[0].track_id)
    assert entry["label"] == "person"
    assert entry["bbox"] == [100.0, 100.0, 100.0, 200.0]
