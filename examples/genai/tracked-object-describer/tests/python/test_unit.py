"""Unit tests for the tracked-object-describer example: the checks the application leaves to its config."""

from __future__ import annotations

import functools
import json
import re
import threading
import time
import weakref
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tests.utils.config_cases import load_example_main, shipped_config

EXAMPLE_DIR = Path(__file__).resolve().parents[2]
COMMON_DIR = EXAMPLE_DIR / "src" / "common"

main_module = load_example_main(EXAMPLE_DIR, "tracked_object_describer_main")
describer_module = main_module.describer

pytestmark = pytest.mark.unit

STREAM = main_module.RtspStreamInfo(1920, 1080, 30)


def _shipped_config():
    return shipped_config(COMMON_DIR / "config.yaml")


def test_shipped_config_names_a_supported_input_model_and_labels():
    """The checks the application leaves to its config: the values it reads are usable."""
    config = shipped_config(COMMON_DIR / "config.yaml")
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

    text = (COMMON_DIR / "config.yaml").read_text().replace(
        "  type: mipi", f"  type: {input_type}", 1
    )
    if source is not None:
        text = re.sub(r"^  source: .*$", f"  source: {source}", text, count=1, flags=re.M)
    path = Path(tempfile.mkdtemp()) / "config.yaml"
    path.write_text(text)
    return path


def test_the_mipi_path_opens_the_configured_mode_and_sends_to_insight():
    """No camera in CI, so the options each MIPI stage is opened with are what is checked."""
    config = _shipped_config()

    camera = main_module.mipi_camera_options(STREAM)
    assert (camera.width, camera.height, camera.framerate_num) == (1920, 1080, 30)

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


def test_a_joined_sample_without_the_field_names_the_one_it_wanted():
    """The frame and the detections arrive as named fields of one joined sample."""
    sample = SimpleNamespace(fields=[SimpleNamespace(stream_label="frame")])
    with pytest.raises(RuntimeError, match="no detections field"):
        main_module.field_tensors(sample, "detections")


class _RunThatTimesOutThenCloses:
    """A run whose only output times out once, then closes cleanly: pull returns None both
    times, and only can_pull() tells them apart."""

    def __init__(self):
        self.pulls = 0

    def pull(self, name, _timeout_ms):
        assert name == main_module.OUTPUT_NAME
        self.pulls += 1
        if self.pulls > 2:
            raise AssertionError(f"kept polling after the {name} output closed")
        return None

    def last_error(self):
        return ""

    def running(self):
        return True

    def can_pull(self):
        return self.pulls < 2


def test_send_tracks_waits_on_a_timeout_and_stops_when_the_joined_output_closes():
    """A clean end of stream leaves running() true and last_error() empty, so can_pull() is
    what ends the loop."""
    run = _RunThatTimesOutThenCloses()
    with pytest.raises(RuntimeError, match="tracked output closed unexpectedly$"):
        main_module.send_tracks(
            run,
            main_module.tracker.MultiClassTracker([]),
            None,
            None,
            [],
            STREAM,
            50,
            0,
            threading.Event(),
        )
    assert run.pulls == 2


def test_send_tracks_releases_each_sample_before_it_waits_for_the_next(monkeypatch):
    """A zero-copy sample holds its camera frame, and a frame held across the next pull slows
    the camera."""
    pulled = []

    class _Sample:
        def __init__(self):
            tensor = SimpleNamespace(
                stream_label="detections", kind=main_module.pyneat.SampleKind.Tensor, tensor=None
            )
            self.fields = [tensor]

    class _Run:
        def pull(self, _name, _timeout_ms):
            assert all(sample() is None for sample in pulled), "the previous sample is still held"
            sample = _Sample()
            pulled.append(weakref.ref(sample))
            return sample

    monkeypatch.setattr(main_module, "decode_boxes", lambda *_args: [])
    monkeypatch.setattr(main_module.detection_egress, "frame_metadata", lambda *_args: {})
    monkeypatch.setattr(main_module.detection_egress, "serialize_tracks", lambda *_args: "{}")
    sender = SimpleNamespace(send_raw_json=lambda _payload: None)
    processed = main_module.send_tracks(
        _Run(),
        main_module.tracker.MultiClassTracker([]),
        None,
        sender,
        [],
        STREAM,
        50,
        3,
        threading.Event(),
    )
    assert processed == 3 and len(pulled) == 3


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


def test_shipped_config_names_a_usable_vlm():
    """The VLM settings the application leaves to its config, including the pacing the shared
    MLA needs: more than one description in flight costs detection frame rate (#805)."""
    config = _shipped_config()
    assert isinstance(config.boolean("app.describe"), bool)
    assert config.string("genai.model_dir")
    options = main_module.describer_options(config)
    assert options.max_pending_descriptions >= 1
    assert options.description_interval_seconds >= 0
    settings = main_module.generation_settings(config)
    assert settings.max_new_tokens > 0
    assert settings.system_prompt.strip() and settings.user_prompt.strip()


def test_a_vlm_directory_that_does_not_exist_is_rejected_by_name(tmp_path):
    """The model loads from genai.model_dir as written, so a wrong path names the key rather
    than failing inside the model loader."""
    text = re.sub(
        r"^  model_dir: .*$",
        f"  model_dir: {tmp_path / 'missing'}",
        (COMMON_DIR / "config.yaml").read_text(),
        count=1,
        flags=re.M,
    )
    (tmp_path / "config.yaml").write_text(text)
    with pytest.raises(ValueError, match="genai.model_dir is not a directory"):
        main_module.vision_language_model(main_module.Config.load(tmp_path / "config.yaml"))


class _Vlm:
    """Stands in for the VLM: answers each request from `answers` in order, raising an answer
    that is an exception, and keeps every request it was given."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.requests = []

    def run(self, request):
        self.requests.append(request)
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return SimpleNamespace(text=answer)


SETTINGS = main_module.GenerationSettings(system_prompt="s", user_prompt="u", max_new_tokens=8)


def _describer(vlm=None, **overrides):
    """A describer whose worker calls the entrypoint's `describe_crop` on a stand-in model."""
    options = dict(max_pending_descriptions=4, description_interval_seconds=0.0)
    options.update(overrides)
    vlm = vlm if vlm is not None else _Vlm()
    describe = functools.partial(main_module.describe_crop, vlm, SETTINGS)
    return describer_module.TrackDescriber(describe, describer_module.DescriberOptions(**options))


def _wait_until_idle(describer):
    """Waits for the running worker to finish what was queued, and fails if it never does."""
    deadline = time.monotonic() + 5.0
    while describer._outstanding:  # noqa: SLF001
        assert time.monotonic() < deadline, "the worker did not finish the request"
        time.sleep(0.01)


def _finish_request(describer):
    """Stands in for the worker, which is not running in these tests, finishing a request."""
    describer._queue.get_nowait()  # noqa: SLF001
    describer._outstanding -= 1  # noqa: SLF001


def test_each_track_is_asked_for_once():
    """A description costs MLA time, so a track that already has one is never asked again."""
    describer = _describer()
    crop = object()

    assert describer.wants(7)
    describer.request(7, crop)
    assert not describer.wants(7), "the same track was offered to the server twice"
    describer.request(7, crop)
    assert describer._queue.qsize() == 1  # noqa: SLF001 - the worker is not running here


def test_a_full_queue_leaves_the_track_to_a_later_frame():
    """The bound keeps generation off the MLA, and a dropped request is not a lost track."""
    describer = _describer(max_pending_descriptions=1)
    describer.request(1, object())
    describer.request(2, object())

    assert describer._queue.qsize() == 1  # noqa: SLF001 - the worker is not running here
    assert not describer.wants(2), "the bound admitted a second request while it was full"

    _finish_request(describer)
    assert describer.wants(2), "a track dropped by the bound is asked for again"


def test_the_oldest_description_is_forgotten_first(monkeypatch):
    """The cache bounds a run that never ends, and the forgotten track may be asked again."""
    monkeypatch.setattr(describer_module, "CACHE_ENTRIES", 2)
    describer = _describer()
    for track_id in (1, 2, 3):
        describer._remember(track_id, f"description {track_id}")  # noqa: SLF001
    assert sorted(describer.descriptions()) == [2, 3]
    assert describer.wants(1)


def test_the_described_count_is_not_capped_by_the_cache(monkeypatch):
    """`described=` counts every generation of the run, and its cache is bounded."""
    monkeypatch.setattr(describer_module, "CACHE_ENTRIES", 2)
    describer = _describer()
    for track_id in (1, 2, 3, 4):
        describer._remember(track_id, f"description {track_id}")  # noqa: SLF001

    assert len(describer.descriptions()) == 2, "CACHE_ENTRIES stopped bounding the cache"
    assert describer.described == 4, "the count followed the cache instead of the generations"


def test_a_box_with_too_little_in_the_frame_is_not_cropped():
    """A crop of a few pixels tells the model nothing, so no request is made for it."""
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    assert main_module.frame_rgb.crop(frame, SimpleNamespace(x1=0, y1=0, x2=2, y2=2)) is None


def test_a_crop_keeps_a_margin_around_the_box_and_stops_at_the_frame():
    """The margin shows the object's edges, and a box at the frame's edge loses only what
    lies outside the frame."""
    frame = np.arange(480 * 640 * 3, dtype=np.uint32).reshape(480, 640, 3).astype(np.uint8)
    inside = main_module.frame_rgb.crop(frame, SimpleNamespace(x1=100, y1=100, x2=200, y2=300))
    # 8% of 100 wide and of 200 tall: 8 and 16 pixels on each side.
    assert np.array_equal(inside, frame[84:316, 92:208])
    at_the_edge = main_module.frame_rgb.crop(frame, SimpleNamespace(x1=0, y1=400, x2=100, y2=480))
    assert np.array_equal(at_the_edge, frame[393:480, 0:108])


def _nv16_frame(width, height, stride, y, uv, strides=True):
    """A stand-in NV16 tensor: a Y plane and a full-height interleaved UV plane, each row
    padded to `stride` with bytes that would show as color if read as pixels."""
    pyneat = main_module.pyneat
    data = np.full(2 * stride * height, 0xEE, dtype=np.uint8)
    data[: stride * height].reshape(height, stride)[:, :width] = y
    data[stride * height :].reshape(height, stride)[:, :width] = uv
    plane = lambda role, offset: SimpleNamespace(  # noqa: E731
        role=role, byte_offset=offset, strides_bytes=[stride] if strides else []
    )
    return SimpleNamespace(
        image_format=lambda: pyneat.PixelFormat.NV16,
        copy_payload_bytes=lambda: data.tobytes(),
        width=lambda: width,
        height=lambda: height,
        planes=[plane(pyneat.PlaneRole.Y, 0), plane(pyneat.PlaneRole.UV, stride * height)],
    )


@pytest.mark.parametrize("stride", [16, 24])
def test_an_nv16_frame_converts_row_by_row_without_its_padding(stride):
    """A 4:2:2 USB camera decodes to NV16, where every row has its own chroma. The top half is
    black and the bottom half white, so padding or a misplaced chroma row shows as color."""
    width, height = 16, 8
    y = np.full((height, width), 16, dtype=np.uint8)
    y[height // 2 :] = 235
    uv = np.full((height, width), 128, dtype=np.uint8)
    # A compact frame reports no strides, and its rows are then the frame's width.
    frame = _nv16_frame(width, height, stride, y, uv, strides=stride != width)
    rgb = main_module.frame_rgb.to_rgb(frame)
    assert rgb.shape == (height, width, 3) and rgb.dtype == np.uint8
    assert np.all(rgb[: height // 2] == 0)
    assert np.all(rgb[height // 2 :] == 255)


def test_work_in_flight_counts_against_the_limit():
    """A crop the worker has taken off the queue still holds the MLA, so counting only the
    queue would allow one more request than app.max_pending_descriptions names."""
    describer = _describer(max_pending_descriptions=1)
    describer.request(1, object())
    # The worker takes it: the queue empties while the request is still running.
    describer._queue.get_nowait()  # noqa: SLF001 - the worker is not running here
    assert not describer.wants(2), "a second track was admitted while one was in flight"
    describer._outstanding -= 1  # noqa: SLF001 - the worker finished it
    assert describer.wants(2)


def test_the_interval_paces_tracks_that_appear_in_one_frame():
    """wants() is asked for every new track before any of them is queued, so the interval is
    rechecked when each is queued or a frame of new tracks would burst past it."""
    describer = _describer(max_pending_descriptions=4, description_interval_seconds=60.0)
    assert describer.wants(1) and describer.wants(2)

    describer.request(1, object())
    describer.request(2, object())
    assert describer._queue.qsize() == 1, "two requests were queued inside one interval"  # noqa: SLF001
    # The second track keeps no reservation, so a later frame can still describe it.
    assert 2 not in describer._requested  # noqa: SLF001


@pytest.mark.parametrize("text", ["", "  "])
def test_an_answer_with_no_text_counts_as_a_failure_and_frees_the_track(text):
    """An answer with no text leaves nothing to draw, so it is reported and the track can be
    asked about again instead of staying reserved, or labeled with nothing."""
    describer = _describer(_Vlm(text))
    describer.start()
    try:
        describer.request(1, np.zeros((16, 16, 3), dtype=np.uint8))
        _wait_until_idle(describer)
    finally:
        describer.close()
    assert describer.failures == 1
    assert describer.last_failure == "the model returned no description"
    assert describer.descriptions() == {}
    assert describer.wants(1)


def test_a_track_that_keeps_failing_is_given_up_after_three_requests():
    """A track the server cannot describe would otherwise be retried for as long as it is in
    view, at the cost of every track behind it."""
    describer = _describer()
    for attempt in range(1, 4):
        assert describer.wants(1), f"the track was given up before request {attempt}"
        describer.request(1, object())
        _finish_request(describer)
        describer._failed(1, "failed")  # noqa: SLF001
    assert describer.failures == 3
    assert not describer.wants(1)
    assert describer.wants(2)


def test_untried_tracks_are_asked_about_before_one_that_failed(monkeypatch):
    """One request is admitted per interval, so a failed track listed first would take every
    turn and the tracks behind it would never reach the server."""
    describer = _describer(description_interval_seconds=60.0)
    describer.request(1, object())
    _finish_request(describer)
    describer._failed(1, "failed")  # noqa: SLF001
    describer._last_request_at = 0.0  # noqa: SLF001 - the interval has passed

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    monkeypatch.setattr(main_module, "field_tensors", lambda _sample, _label: [frame])
    monkeypatch.setattr(main_module.frame_rgb, "to_rgb", lambda tensor: tensor)
    tracks = [
        SimpleNamespace(track_id=track_id, x1=100, y1=100, x2=200, y2=300) for track_id in (1, 2)
    ]
    main_module.describe_new_tracks(describer, None, tracks)
    queued, _crop = describer._queue.get_nowait()  # noqa: SLF001
    assert queued == 2
    assert describer._queue.empty()  # noqa: SLF001


def test_a_given_up_track_is_asked_about_again_once_its_failures_are_forgotten(monkeypatch):
    """The failed tracks remembered are bounded as the descriptions are, so a long run with a
    server that keeps failing holds a fixed amount of state."""
    monkeypatch.setattr(describer_module, "CACHE_ENTRIES", 1)
    describer = _describer()
    for _ in range(3):
        describer.request(1, object())
        _finish_request(describer)
        describer._failed(1, "failed")  # noqa: SLF001
    assert not describer.wants(1)
    describer.request(2, object())
    _finish_request(describer)
    describer._failed(2, "failed")  # noqa: SLF001
    assert describer.wants(1)


def test_the_worker_describes_one_track_after_another_within_a_limit_of_one():
    """The shipped limit is one, so a request the worker never released would end every later
    description. Each request carries both prompts, the token cap, and the crop as its image."""
    vlm = _Vlm(" description 1 ", " description 2 ")
    describer = _describer(vlm, max_pending_descriptions=1)
    describer.start()
    try:
        crops = {1: np.zeros((16, 24, 3), np.uint8), 2: np.zeros((8, 8, 3), np.uint8)}
        for track_id, crop in crops.items():
            describer.request(track_id, crop)
            _wait_until_idle(describer)
    finally:
        describer.close()
    assert describer.descriptions() == {1: "description 1", 2: "description 2"}
    assert describer.described == 2 and describer.failures == 0
    first = vlm.requests[0]
    assert (first.system_prompt, first.prompt, first.max_new_tokens) == ("s", "u", 8)
    assert [(image.height(), image.width()) for image in first.images] == [(16, 24)]


def test_a_failed_generation_is_a_failed_request_and_the_worker_goes_on():
    """A generation pyneat fails must not end the worker thread, or every later track would wait
    for a description that never comes."""
    describer = _describer(_Vlm(RuntimeError("generation failed"), "red coat"))
    describer.start()
    try:
        for track_id in (1, 2):
            describer.request(track_id, np.zeros((16, 16, 3), dtype=np.uint8))
            _wait_until_idle(describer)
    finally:
        describer.close()
    assert describer.failures == 1
    assert describer.last_failure == "generation failed"
    assert describer.descriptions() == {2: "red coat"}


def test_close_waits_for_the_description_in_flight():
    """A thread inside a pyneat call when the process exits aborts it (core#1652), so close()
    returns only once the model has answered the request it was given."""
    started, release = threading.Event(), threading.Event()

    class _SlowVlm:
        def run(self, _request):
            started.set()
            assert release.wait(5.0), "the test never released the model"
            return SimpleNamespace(text="late")

    describer = _describer(_SlowVlm())
    describer.start()
    describer.request(1, np.zeros((16, 16, 3), dtype=np.uint8))
    assert started.wait(5.0), "the worker never took the request"
    closer = threading.Thread(target=describer.close)
    closer.start()
    closer.join(0.5)
    assert closer.is_alive(), "close() returned while the model was still generating"
    release.set()
    closer.join(5.0)
    assert not closer.is_alive(), "close() did not return once the model answered"
    assert describer.descriptions() == {1: "late"}
