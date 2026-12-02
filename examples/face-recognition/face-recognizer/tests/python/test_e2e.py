"""End-to-end test: a face stream reaches Insight as video and named face boxes.
tests/cpp/test_e2e.cpp runs the same checks in C++.

The stream comes from the two gallery photos and a photo of other people, as tests/README.md
describes, so the test proves the pipeline, not the recognition of a new photo of a person.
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
from pathlib import Path

import pytest

from tests.utils.metadata_json_listener import MetadataJsonListener

EXAMPLE_DIR = Path(__file__).resolve().parents[2]
MAIN_PY = EXAMPLE_DIR / "src" / "python" / "main.py"
APPS_ROOT = EXAMPLE_DIR.parents[2]
COCO = APPS_ROOT / "assets" / "datasets" / "coco"
# The gallery: each person's photo, which the face stream also shows.
PEOPLE = {"PersonA": "000000493864.jpg", "PersonB": "000000116439.jpg"}
FACES_URL = "SIMANEAT_TEST_RTSP_FACES_URL"
# The face stream is 20 s long, so 30 s of results at 30 fps cover every scene once.
FRAMES = 900
# Results per second, provisional until the DevKit run: a third of the 30 fps source.
MIN_FPS = 10.0
H264_PAYLOAD_TYPE = 96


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


@pytest.mark.e2e
def test_face_stream_reaches_insight_with_names(
    models_dir, tmp_output_dir, test_timeout_ms, e2e_config_writer, skip_unless_e2e_ready
):
    url = os.environ.get(FACES_URL, "").strip()
    skip_unless_e2e_ready(bool(url), f"set {FACES_URL} to the face stream that tests/README.md describes")
    models = [models_dir / "scrfd_2.5g_bnkps.mla_mpk.tar.gz", models_dir / "w600k_r50.surgery_mpk.tar.gz"]
    for model in models:
        skip_unless_e2e_ready(model.exists(), f"missing model: {model}")
    gallery_dir = tmp_output_dir / "gallery"
    for name, photo in PEOPLE.items():
        (gallery_dir / name).mkdir(parents=True)
        shutil.copy(COCO / photo, gallery_dir / name / photo)
    metadata_port = _env_int("SIMANEAT_APPS_TEST_INSIGHT_METADATA_PORT", 9100)
    video_port = _env_int("SIMANEAT_APPS_TEST_INSIGHT_VIDEO_PORT", 9000)
    config_path = e2e_config_writer(
        {
            "model": {"path": str(models[0])},
            "input": {"source": url, "codec": "h264"},
            "inference": {"frames": FRAMES},
            # This test is the Insight receiver, so the example sends to loopback.
            "output": {
                "insight": {
                    "host": "127.0.0.1",
                    "video_port_base": video_port,
                    "metadata_port_base": metadata_port,
                }
            },
            "app": {"embedding_model_path": str(models[1]), "gallery_dir": str(gallery_dir)},
        }
    )

    messages, errors, payload_types = [], [], set()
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
    assert "gallery=PersonA,PersonB people=2 " in stdout
    match = re.search(rf"^processed={FRAMES} fps=([0-9.]+)$", stdout, re.MULTILINE)
    assert match, f"the run did not report processed={FRAMES}"
    assert float(match.group(1)) >= MIN_FPS, f"{match.group(1)} results/s"
    assert payload_types == {H264_PAYLOAD_TYPE}, f"video RTP payload types {payload_types}"
    # UDP on loopback may drop a message under load, so allow a few to go missing.
    assert len(messages) >= FRAMES * 95 // 100, f"{len(messages)} of {FRAMES} messages arrived"
    labels = [
        face["label"]
        for message in messages
        for face in json.loads(message.payload)["data"]["objects"]
    ]
    # Every face is a gallery person or unknown, and the stream shows all three.
    assert set(labels) == {"PersonA", "PersonB", "unknown"}, set(labels)
