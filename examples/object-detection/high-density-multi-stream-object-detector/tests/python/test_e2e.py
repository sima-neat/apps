"""Run 20 real RTSP pipelines and verify Insight metadata and received throughput."""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import cv2
import pytest

from tests.utils.metadata_json_listener import MetadataJsonListener

sys.path.insert(0, str(Path(__file__).resolve().parent))
from received_metadata_tracker import ReceivedMetadataTracker
from som_floor import mem_total_kb, som_memory_gib, throughput_floors

EXAMPLE_DIR = Path(__file__).resolve().parents[2]
APPS_ROOT = EXAMPLE_DIR.parents[2]
LABELS = set((APPS_ROOT / "support" / "labels" / "coco80.txt").read_text().splitlines())
STREAMS = 20


def read_som():
    """Return MemTotal in kB and the SOM memory size in GiB. Fail when /proc/meminfo has neither."""
    try:
        total_kb = mem_total_kb(Path("/proc/meminfo").read_text())
    except OSError as error:
        pytest.fail(f"cannot read /proc/meminfo to choose the SOM's floor: {error}")
    if total_kb is None:
        pytest.fail("/proc/meminfo has no MemTotal line to choose the SOM's floor")
    return total_kb, som_memory_gib(total_kb)


def select_source(urls, codec):
    errors = []
    for url in dict.fromkeys(urls):
        cap = cv2.VideoCapture(
            url, cv2.CAP_ANY,
            [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 20000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 20000],
        )
        try:
            if not cap.isOpened():
                errors.append(f"Cannot open source: {url}")
                continue
            width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
            height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
            fps = cap.get(cv2.CAP_PROP_FPS)
        finally:
            cap.release()
        if (
            width == 1280
            and height == 720
            and (abs(fps - 30) < 0.001 or abs(fps - 30000 / 1001) < 0.001)
        ):
            print(
                f"source codec={codec} width=1280 height=720 fps={fps} unique_publishers=1"
            )
            return url
        errors.append(f"width={width} height={height} fps={fps}")
    pytest.fail(f"No 720p30 {codec} source: {errors}")


def validate_metadata_message(message, base_port):
    payload = json.loads(message.payload)
    index = message.port - base_port
    assert 0 <= index < STREAMS, "metadata arrived on an unexpected port"
    assert payload["type"] == "object-detection"
    assert isinstance(payload["data"]["objects"], list)
    assert payload["stream_index"] == index
    assert payload["stream_id"] == f"stream{index}"
    assert payload["frame_id"] and payload["pts_ns"] >= 0
    for item in payload["data"]["objects"]:
        assert item["label"] in LABELS, f"label not in coco80.txt: {item['label']}"
        assert 0.3 <= item["confidence"] <= 1.0, "confidence below inference.min_score"
    return index, payload


@pytest.mark.e2e
@pytest.mark.parametrize("codec", ["h264", "h265"])
def test_metadata_throughput(
    codec, request, e2e_model_path, e2e_config_writer, test_timeout_ms
):
    total_kb, som_gib = read_som()
    url = select_source(request.getfixturevalue(f"rtsp_{codec}_urls"), codec)
    port = int(os.environ.get("SIMANEAT_APPS_TEST_INSIGHT_METADATA_PORT", "9100"))
    config = e2e_config_writer(
        {
            "input": {"source": [url] * STREAMS, "codec": codec},
            "output": {
                "video_enabled": True,
                "insight": {
                    "host": "127.0.0.1",
                    "metadata_port_base": port,
                    "video_port_base": int(
                        os.environ.get("SIMANEAT_APPS_TEST_INSIGHT_VIDEO_PORT", "9000")
                    ),
                },
            },
        }
    )
    start = time.monotonic()
    warmup_per_stream = int(
        os.environ.get("SIMANEAT_APPS_HIGH_DENSITY_WARMUP_PER_STREAM", "100")
    )
    window_s = int(os.environ.get("SIMANEAT_APPS_HIGH_DENSITY_WINDOW_S", "9"))
    tracker = ReceivedMetadataTracker(
        STREAMS,
        warmup_per_stream,
        window_s,
        int(
            os.environ.get(
                "SIMANEAT_APPS_HIGH_DENSITY_INITIAL_PROGRESS_TIMEOUT_MS", "90000"
            )
        )
        / 1000,
        int(
            os.environ.get(
                "SIMANEAT_APPS_HIGH_DENSITY_STREAM_PROGRESS_TIMEOUT_MS", "30000"
            )
        )
        / 1000,
        start,
    )
    receiver_failure = ""
    forced_kill = False
    with MetadataJsonListener("127.0.0.1", port, num_ports=STREAMS) as listener:
        process = subprocess.Popen(
            [
                sys.executable,
                str(EXAMPLE_DIR / "src/python/main.py"),
                "--config",
                str(config),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        deadline = start + test_timeout_ms / 1000
        try:
            while not tracker.complete:
                metadata = listener.wait_for_messages(0.2)
                if metadata.error and not metadata.timed_out:
                    receiver_failure = f"metadata listener failed: {metadata.error}"
                    break
                for message in metadata.messages:
                    index, payload = validate_metadata_message(message, port)
                    tracker.observe(
                        index,
                        payload["frame_id"],
                        message.object_count > 0,
                        time.monotonic(),
                    )
                    if tracker.warmup_complete and not tracker.measurement_started:
                        # Timing includes the flush, so concurrent arrivals can only lower FPS.
                        tracker.start_measurement(time.monotonic())
                        drained = listener.drain_pending()
                        assert not drained.error, drained.error
                        for queued_message in drained.messages:
                            validate_metadata_message(queued_message, port)
                        break
                    if tracker.complete:
                        break

                now = time.monotonic()
                stalled = tracker.stalled_streams(now)
                if stalled:
                    phase = "ongoing" if tracker.measurement_started else "initial"
                    receiver_failure = (
                        f"{phase} metadata progress timeout; missing streams={stalled}; "
                        f"warmup={tracker.warmup_frames}; "
                        f"measured={tracker.measured_frames}"
                    )
                    break
                if process.poll() is not None:
                    receiver_failure = (
                        "application exited before the measurement window ended"
                    )
                    break
                if now >= deadline:
                    receiver_failure = (
                        f"total test timeout; warmup={tracker.warmup_frames}; "
                        f"measured={tracker.measured_frames}"
                    )
                    break
        finally:
            if process.poll() is None:
                process.send_signal(signal.SIGINT)
            try:
                stdout, stderr = process.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                forced_kill = True
                process.kill()
                stdout, stderr = process.communicate()

    assert not forced_kill, f"application required forced kill after SIGINT\n{stdout}{stderr}"
    assert process.returncode == 0, stdout + stderr
    assert not receiver_failure, f"{receiver_failure}\n{stdout}{stderr}"
    assert tracker.complete
    assert all(tracker.useful_detection), "missing useful detections on one or more streams"
    assert tracker.elapsed_s > 0
    aggregate_fps = tracker.total_measured / tracker.elapsed_s
    stream_fps = [count / tracker.elapsed_s for count in tracker.measured_frames]
    aggregate_floor, stream_floor = throughput_floors(som_gib, STREAMS)
    summary = {
        "mem_total_kb": total_kb,
        "som_gib": som_gib,
        "warmup_per_stream": warmup_per_stream,
        "warmup_s": tracker.warmup_s,
        "window_s": window_s,
        "elapsed_s": tracker.elapsed_s,
        "frames": tracker.total_measured,
        "aggregate_fps": aggregate_fps,
        "minimum_aggregate_fps": aggregate_floor,
        "per_stream_fps": stream_fps,
        "minimum_per_stream_fps": stream_floor,
        "frames_per_second": tracker.frames_per_second,
    }
    print(f"{codec}: {json.dumps(summary)}")
    assert aggregate_fps > aggregate_floor
    assert min(stream_fps) > stream_floor
