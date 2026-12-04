"""End-to-end tests: an RTSP stream reaches Insight as video and named face boxes.
tests/cpp/test_e2e.cpp runs the same checks in C++.

The face case needs the stream tests/README.md describes, made from the two gallery photos and a
photo of other people, so it proves the pipeline, not the recognition of a new photo of a person.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import warnings
from collections import Counter
from pathlib import Path

import pytest
import yaml

from tests.utils.config_cases import load_example_main
from tests.utils.metadata_json_listener import MetadataJsonListener

EXAMPLE_DIR = Path(__file__).resolve().parents[2]
MAIN_PY = EXAMPLE_DIR / "src" / "python" / "main.py"
APPS_ROOT = EXAMPLE_DIR.parents[2]
COCO = APPS_ROOT / "assets" / "datasets" / "coco"
# The gallery: each person's photo, which the face stream also shows.
PEOPLE = {"PersonA": "000000493864.jpg", "PersonB": "000000116439.jpg"}
LABELS = {*PEOPLE, "unknown"}
FACES_URL = "SIMANEAT_TEST_RTSP_FACES_URL"
# The face stream is 20 s long, so 600 results cover every scene at least once, while the server
# loops the file.
FACE_FRAMES = 600
RTSP_FRAMES = 150
# Results per second: 80% of the 25 fps test streams, and 80% of the 30 a DevKit gave on the
# 30 fps face stream.
MIN_RTSP_FPS = 20.0
MIN_FACE_FPS = 24.0
# RTP payload types: H.264 96 and H.265 98.
PAYLOAD_TYPES = {"h264": 96, "h265": 98}


CASES = [
    pytest.param({"fixture": "rtsp_h264_url", "codec": "h264"}, id="rtsp-h264"),
    # The probed size and rate written into input.width, input.height, and input.fps.
    pytest.param(
        {"fixture": "rtsp_h264_url", "codec": "h264", "configured": True},
        id="rtsp-h264-configured",
    ),
    pytest.param({"fixture": "rtsp_h265_url", "codec": "h265"}, id="rtsp-h265"),
]


def pytest_generate_tests(metafunc) -> None:
    """Add the face-stream case only when SIMANEAT_TEST_RTSP_FACES_URL is set.

    CI does not serve the face stream yet, and strict e2e fails on any skip, so without the
    variable the case is not collected. A run that selects e2e tests warns with the variable.
    """
    if "case" not in metafunc.fixturenames:
        return
    cases = list(CASES)
    if os.environ.get(FACES_URL, "").strip():
        cases.append(pytest.param({"faces": True, "codec": "h264"}, id="faces"))
    elif "unit" not in metafunc.config.getoption("markexpr", ""):
        warnings.warn(f"face-stream e2e not collected: set {FACES_URL}", stacklevel=1)
    metafunc.parametrize("case", cases)


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name, "").strip()
    return int(value) if value else default


def _drain_video(sock: socket.socket, stop: threading.Event, payload_types: set[int]) -> None:
    """Keep each video packet's RTP payload type until `stop` is set and the socket is empty."""
    sock.settimeout(0.2)
    while True:
        try:
            payload_types.add(sock.recv(65536)[1] & 0x7F)
        except TimeoutError:
            if stop.is_set():
                return


def _faces(message) -> list[dict]:
    return json.loads(message.payload)["data"]["objects"]


@pytest.mark.e2e
def test_stream_reaches_insight_with_names(
    case,
    request,
    models_dir,
    tmp_output_dir,
    test_timeout_ms,
    e2e_config_writer,
    skip_unless_e2e_ready,
):
    faces = case.get("faces", False)
    url = os.environ[FACES_URL].strip() if faces else request.getfixturevalue(case["fixture"])
    codec = case["codec"]
    frames = FACE_FRAMES if faces else RTSP_FRAMES
    min_fps = MIN_FACE_FPS if faces else MIN_RTSP_FPS
    size = {}
    if case.get("configured"):
        # Imported here, so collecting this file needs no OpenCV.
        sys.path.insert(0, str(APPS_ROOT / "support" / "python"))
        from sima_examples.rtsp_probe import probe_rtsp_stream_info

        # The packaged config receives RTSP over TCP.
        stream = probe_rtsp_stream_info(url, True)
        size = {"width": stream.width, "height": stream.height, "fps": stream.fps}
    models = [
        models_dir / "scrfd_2.5g_bnkps.mla_mpk.tar.gz",
        models_dir / "w600k_r50.surgery_mpk.tar.gz",
    ]
    for model in models:
        skip_unless_e2e_ready(model.exists(), f"missing model: {model}")
    gallery_dir = tmp_output_dir / "gallery"
    for name, photo in PEOPLE.items():
        (gallery_dir / name).mkdir(parents=True)
        shutil.copy(COCO / photo, gallery_dir / name / photo)
    config_dir = tmp_output_dir.parent
    # The app runs from the Apps root, so only a path joined to the config file finds a model.
    detector, embedding = (
        os.path.relpath(model.resolve(), config_dir.resolve()) for model in models
    )
    # A relative gallery_dir starts at the working directory, the Apps root here.
    gallery = os.path.relpath(gallery_dir.resolve(), APPS_ROOT.resolve())
    metadata_port = _env_int("SIMANEAT_APPS_TEST_INSIGHT_METADATA_PORT", 9100)
    video_port = _env_int("SIMANEAT_APPS_TEST_INSIGHT_VIDEO_PORT", 9000)
    config_path = e2e_config_writer(
        {
            "model": [
                {"id": "detector", "path": detector},
                {"id": "embedding", "path": embedding},
            ],
            "input": {"source": url, "codec": codec, **size},
            "inference": {"frames": frames},
            # This test is the Insight receiver, so the example sends to loopback.
            "output": {
                "insight": {
                    "host": "127.0.0.1",
                    "video_port_base": video_port,
                    "metadata_port_base": metadata_port,
                }
            },
            "app": {"gallery_dir": gallery},
        }
    )

    messages, arrivals, errors, payload_types = [], [], [], set()
    stop = threading.Event()
    process = None
    stdout = stderr = ""
    with (
        MetadataJsonListener("127.0.0.1", metadata_port, num_ports=1) as listener,
        socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as video,
    ):
        video.bind(("127.0.0.1", video_port))
        drain = threading.Thread(target=_drain_video, args=(video, stop, payload_types))
        drain.start()
        try:
            process = subprocess.Popen(
                [sys.executable, str(MAIN_PY), "--config", str(config_path)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                cwd=str(APPS_ROOT),
            )
            deadline = time.monotonic() + test_timeout_ms / 1000
            # Read during the run, so no message waits long enough to overflow the socket buffer.
            while process.poll() is None and time.monotonic() < deadline:
                result = listener.wait_for_messages(0.2)
                if result.error and not result.timed_out:
                    errors.append(result.error)
                messages.extend(result.messages)
                arrivals.extend([time.monotonic()] * len(result.messages))
        finally:
            if process is not None:
                if process.poll() is None:
                    process.kill()
                    stderr = f"killed after {test_timeout_ms} ms\n"
                out, err = process.communicate()
                stdout, stderr = out, stderr + err
                rest = listener.drain_pending()
                messages.extend(rest.messages)
                if rest.error:
                    errors.append(rest.error)
            stop.set()
            drain.join()

    # pytest shows this output only when the test fails.
    print(f"application exit code {process.returncode}\nstdout:\n{stdout}\nstderr:\n{stderr}")
    assert process.returncode == 0, f"exit code {process.returncode}"
    assert not errors, errors
    # The only proof that the gallery folder rules ran: one person per folder.
    gallery = re.search(r"^gallery=(\S+) people=2 ", stdout, re.MULTILINE)
    assert gallery and set(gallery.group(1).split(",")) == set(PEOPLE), "gallery line"
    if size:
        assert f"stream={size['width']}x{size['height']}@{size['fps']} " in stdout, "start line"
    assert f"processed={frames} " in stdout, f"the run did not report processed={frames}"
    assert payload_types == {PAYLOAD_TYPES[codec]}, f"video RTP payload types {payload_types}"
    # UDP on loopback may drop a message under load, so allow a few to go missing.
    assert len(messages) >= frames * 95 // 100, f"{len(messages)} of {frames} messages arrived"
    # The rate the receiver sees, after the first tenth of the run warms up.
    times = arrivals[len(arrivals) // 10 :]
    assert len(times) > 10, f"{len(times)} messages arrived during the run"
    fps = (len(times) - 1) / (times[-1] - times[0])
    print(f"{case}: {fps:.1f} results/s")
    assert fps >= min_fps, f"{fps:.1f} results/s"
    labels = {face["label"] for message in messages for face in _faces(message)}
    # Every sent face passed the configured inference.min_score.
    min_score = yaml.safe_load(config_path.read_text())["inference"]["min_score"]
    scores = [face["confidence"] for message in messages for face in _faces(message)]
    assert all(score >= min_score for score in scores), min(scores, default=None)
    # A person shows at most once per frame, so a name on two faces is a wrong match.
    for message in messages:
        named = Counter(face["label"] for face in _faces(message) if face["label"] in PEOPLE)
        assert max(named.values(), default=0) <= 1, f"frame {message.frame_id}: {named}"
    if not faces:
        return
    # The face stream shows all three.
    assert labels == LABELS, labels
    # PersonA stands left of PersonB whenever both are in view, so swapped names fail here.
    both = [
        {face["label"]: face["bbox"][0] for face in _faces(message) if face["label"] in PEOPLE}
        for message in messages
    ]
    both = [edges for edges in both if len(edges) == 2]
    assert both, "no message named both people"
    assert all(edges["PersonA"] < edges["PersonB"] for edges in both), both


@pytest.mark.e2e
def test_the_model_preprocesses_frames_as_scrfd_decode_expects(models_dir, skip_unless_e2e_ready):
    """Each frame gets black bars on the centered letterbox scrfd.decode reproduces, and pixels
    / 255 (#893)."""
    model = models_dir / "scrfd_2.5g_bnkps.mla_mpk.tar.gz"
    skip_unless_e2e_ready(model.exists(), f"missing model: {model}")
    import pyneat

    main = load_example_main(EXAMPLE_DIR, "face_recognizer_main")
    options = main.detector_options(main.RtspStreamInfo(1280, 720, 30))
    resolved = pyneat.Model(str(model), options).resolved_preprocess_plan()
    plan = resolved.effective
    # The resize runs, at the model's input size.
    assert plan.resize.enable == pyneat.AutoFlag.On
    assert (plan.resize.width, plan.resize.height) == (
        resolved.mla_contract.width,
        resolved.mla_contract.height,
    )
    # scrfd.decode and scrfd.photo_input reproduce this letterbox on the host.
    assert plan.resize.mode == pyneat.ResizeMode.Letterbox
    assert plan.resize.placement == pyneat.LetterboxPlacement.Center
    assert plan.resize.pad_value == 0
    assert plan.resize.interpolation == pyneat.ResizeInterpolation.Bilinear
    assert plan.normalize.enable == pyneat.AutoFlag.On
    assert list(plan.normalize.mean) == pytest.approx([0, 0, 0])
    assert list(plan.normalize.stddev) == pytest.approx([1, 1, 1])
