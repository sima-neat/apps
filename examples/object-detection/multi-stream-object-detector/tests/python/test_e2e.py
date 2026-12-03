"""End-to-end tests: RTSP streams reach Insight as video and detection metadata, each on its own
channel. tests/cpp/test_e2e.cpp runs the same checks in C++."""

from __future__ import annotations

import json
import os
import re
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
LABELS = set((APPS_ROOT / "support" / "labels" / "coco80.txt").read_text().splitlines())
FRAMES = 150
# Above the shipped 0.30, so the boxes show that the example applies inference.min_score.
MIN_SCORE = 0.4
# The box and rate checks run on the suite's model only. The w16a16 variants run slower.
DEFAULT_MODEL = "yolo26m_w8a8_mpk.tar.gz"
# Each stream's results per second with the suite's model: 80% of a 25 fps source.
MIN_STREAM_FPS = 20.0
# inference.max_detections in the configured case.
MAX_DETECTIONS = 3
# RTP payload types: H.264 96 and H.265 98.
PAYLOAD_TYPES = {"h264": 96, "h265": 98}

# Each case: codec, streams, whether video goes to Insight, and whether the config sets the input
# values and inference.max_detections. Every case needs two URLs, as the C++ test does.
CASES = [
    pytest.param("h264", 2, True, False, id="h264"),
    pytest.param("h265", 2, True, False, id="h265"),
    # Four streams, as the shipped config has, open the two URLs twice each.
    pytest.param("h264", 4, True, False, id="h264-four-streams"),
    pytest.param("h264", 2, False, False, id="h264-metadata-only"),
    # Core candidate: with one source, Core names the sample after the decoder instead
    # of the link's stream_id, so the index is 0 here.
    pytest.param("h264", 1, True, False, id="h264-one-stream"),
    # Nonzero input.width, input.height, and input.fps skip the app's probe and set source_fps
    # and the CapsRaw rate. Both streams open the first URL, so one probe gives their values. CI's
    # H.264 source runs at 25 fps, a whole number, so the declared rate is the stream's own.
    pytest.param("h264", 2, True, True, id="h264-configured"),
]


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


def _object_problem(obj: dict) -> str:
    if set(obj) != {"id", "label", "confidence", "bbox"}:
        return "unexpected keys"
    if obj["label"] not in LABELS:
        return "label is not a COCO class"
    if not MIN_SCORE <= obj["confidence"] <= 1.0:
        return "confidence outside [min_score, 1]"
    return ""


@pytest.mark.e2e
@pytest.mark.parametrize(("codec", "streams", "video_enabled", "configured"), CASES)
def test_streams_reach_their_insight_channels(
    request,
    codec,
    streams,
    video_enabled,
    configured,
    e2e_model_path,
    tmp_output_dir,
    test_timeout_ms,
    e2e_config_writer,
    skip_unless_e2e_ready,
):
    urls = request.getfixturevalue(f"rtsp_{codec}_urls")
    skip_unless_e2e_ready(len(urls) >= 2, f"SIMANEAT_TEST_RTSP_{codec.upper()}_URLS needs 2 URLs")
    sources = [urls[0 if configured else index % 2] for index in range(streams)]
    metadata_port = _env_int("SIMANEAT_APPS_TEST_INSIGHT_METADATA_PORT", 9100)
    video_port = _env_int("SIMANEAT_APPS_TEST_INSIGHT_VIDEO_PORT", 9000)
    model_path = Path(e2e_model_path)
    config_dir = tmp_output_dir.parent
    relative_model = os.path.relpath(model_path.resolve(), config_dir.resolve())
    # The app runs from the Apps root, so only a path joined to the config file finds the model.
    assert not (APPS_ROOT / relative_model).exists(), relative_model
    configured_input = {}
    configured_inference = {}
    stream_size = r"\d+x\d+@\d+"
    if configured:
        # Imported here, so collecting this file needs no OpenCV.
        sys.path.insert(0, str(APPS_ROOT / "support" / "python"))
        from sima_examples.rtsp_probe import probe_rtsp_stream_info

        # The packaged config receives RTSP over TCP.
        probed = probe_rtsp_stream_info(sources[0], True)
        configured_input = {"width": probed.width, "height": probed.height, "fps": probed.fps}
        configured_inference = {"max_detections": MAX_DETECTIONS}
        stream_size = f"{probed.width}x{probed.height}@{probed.fps}"
    config_path = e2e_config_writer(
        {
            "model": {"path": relative_model},
            "input": {"source": sources, "codec": codec, **configured_input},
            "inference": {"frames": FRAMES, "min_score": MIN_SCORE, **configured_inference},
            # This test is the Insight receiver, so the example sends to loopback.
            "output": {
                "video_enabled": video_enabled,
                "insight": {
                    "host": "127.0.0.1",
                    "video_port_base": video_port,
                    "metadata_port_base": metadata_port,
                }
            },
        }
    )
    assert config_path.parent == config_dir

    messages = []
    errors = []
    arrivals = {index: [] for index in range(streams)}
    payload_types = [set() for _ in range(streams)]
    stop = threading.Event()
    video_sockets = []
    drains = []
    process = None
    stdout = stderr = ""
    with MetadataJsonListener("127.0.0.1", metadata_port, num_ports=streams) as listener:
        try:
            for index in range(streams):
                video_sockets.append(socket.socket(socket.AF_INET, socket.SOCK_DGRAM))
                video_sockets[-1].bind(("127.0.0.1", video_port + index))
                drains.append(
                    threading.Thread(
                        target=_drain_video,
                        args=(video_sockets[-1], stop, payload_types[index]),
                        daemon=True,
                    )
                )
                drains[-1].start()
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
                for message in result.messages:
                    messages.append(message)
                    arrivals[message.port - metadata_port].append(time.monotonic())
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
            for drain in drains:
                drain.join()
            for sock in video_sockets:
                sock.close()

    # pytest shows this output only when the test fails.
    print(f"application exit code {process.returncode}\nstdout:\n{stdout}\nstderr:\n{stderr}")
    assert process.returncode == 0, f"exit code {process.returncode}"
    assert not errors, errors
    default_model = model_path.name == DEFAULT_MODEL
    boxes = 0
    most_boxes = 0
    for index in range(streams):
        assert re.search(
            rf"^\[stream {index}\] rtsp={re.escape(sources[index])} stream={stream_size} "
            rf"insight=127\.0\.0\.1 video={video_port + index if video_enabled else 'disabled'} "
            rf"metadata={metadata_port + index}$",
            stdout,
            re.MULTILINE,
        ), f"stream {index} did not print its source and ports"
        assert f"[stream {index}] processed={FRAMES}" in stdout, (
            f"stream {index} did not report processed={FRAMES}"
        )
        assert payload_types[index] == ({PAYLOAD_TYPES[codec]} if video_enabled else set()), (
            f"stream {index} video: RTP payload types {payload_types[index]}"
        )
        stream_messages = [m for m in messages if m.port == metadata_port + index]
        # UDP on loopback may drop a message under load, so allow a few to go missing.
        assert len(stream_messages) >= FRAMES * 95 // 100, (
            f"stream {index}: {len(stream_messages)} of {FRAMES} messages arrived"
        )
        # Insight pairs each result with its frame. A repeated or older frame ID on one channel
        # means a result of another stream or a stale frame reached it.
        frame_ids = [int(m.frame_id) if m.frame_id.isdigit() else -1 for m in stream_messages]
        assert all(b > a for a, b in zip([-1, *frame_ids], frame_ids)), (
            f"stream {index}: frame IDs must increase: {[m.frame_id for m in stream_messages]}"
        )
        for message in stream_messages:
            assert message.metadata_type == "object-detection"
            payload = json.loads(message.payload)
            # Core tags each frame with its link's stream_id, so a result sent to another
            # stream's channel shows here. With one source, Core names the decoder instead.
            if streams > 1:
                assert payload["stream_id"] == f"stream{index}", (
                    f"stream {index} channel got stream_id {payload['stream_id']}"
                )
            objects = payload["data"]["objects"]
            most_boxes = max(most_boxes, len(objects))
            if configured:
                assert len(objects) <= MAX_DETECTIONS, (
                    f"stream {index} frame {message.frame_id}: {len(objects)} boxes"
                )
            for obj in objects:
                problem = _object_problem(obj)
                assert not problem, f"stream {index} frame {message.frame_id}: {problem} {obj}"
                boxes += 1
        times = arrivals[index][len(arrivals[index]) // 10:]
        assert len(times) > 10, f"stream {index}: {len(times)} messages arrived during the run"
        fps = (len(times) - 1) / (times[-1] - times[0])
        print(f"{codec} stream {index}: {len(stream_messages)} messages, {fps:.1f} results/s")
        if default_model:
            assert fps >= MIN_STREAM_FPS, f"stream {index}: {fps:.1f} results/s"
    print(f"{codec}: {boxes} boxes checked, at most {most_boxes} in one frame")
    if default_model:
        assert boxes > 0, "no boxes arrived"
