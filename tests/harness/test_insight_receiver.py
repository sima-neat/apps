"""Self-tests for the shared Insight receiver.

The receiver stands between an example and every assertion a multi-stream suite makes
about it. These tests drive it with a scripted publisher that behaves as an example
does on the wire, so a receiver that drops a stream's messages, misses the video of a
stream, lets a hung run block the suite, or waves through a malformed track fails here
and not as a wrong verdict on the real examples.
"""

from __future__ import annotations

import json
import socket
import sys
import textwrap
from pathlib import Path

import pytest

from tests.utils.insight_receiver import (
    assert_every_stream_tracked,
    messages_per_stream,
    run_as_insight,
    sent_tracks,
)
from tests.utils.metadata_json_listener import MetadataJsonMessage

# Marked `unit` so tests/test.sh --unit runs this file: it needs no hardware and no model.
pytestmark = pytest.mark.unit

STREAMS = 2
FRAMES = 3
CLASSES = {"person", "car"}

# A publisher that sends what an example sends, then prints the line the suites check.
# Mode `hang` keeps it alive afterwards, and `malformed` sends a message the listener rejects.
_PUBLISHER = textwrap.dedent(
    """
    import json
    import socket
    import sys
    import time

    streams, video_port, metadata_port, frames = (int(v) for v in sys.argv[1:5])
    mode = sys.argv[5] if len(sys.argv) > 5 else ""
    out = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    for index in range(streams):
        out.sendto(bytes([0x80]) + bytes(15), ("127.0.0.1", video_port + index))
        for frame in range(frames):
            message = {
                "type": "tracking",
                "timestamp": frame,
                "frame_id": str(frame),
                "stream_index": index,
                "data": {"tracks": [
                    {"id": "7", "label": "person", "confidence": 0.9, "bbox": [1, 2, 3, 4]}
                ]},
            }
            if mode == "malformed":
                del message["timestamp"]
            out.sendto(json.dumps(message).encode(), ("127.0.0.1", metadata_port + index))
        print(f"stream {index}: frames={frames}", flush=True)
    if mode == "hang":
        time.sleep(600)
    """
)


def _free_ports(count: int) -> int:
    """A base port with `count` free consecutive UDP ports above it on loopback."""
    for base in range(20000, 60000, count):
        sockets = []
        try:
            for offset in range(count):
                sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                sock.bind(("127.0.0.1", base + offset))
                sockets.append(sock)
            return base
        except OSError:
            continue
        finally:
            for sock in sockets:
                sock.close()
    raise RuntimeError("no free port range on loopback")


@pytest.fixture
def publisher(tmp_path: Path):
    script = tmp_path / "publisher.py"
    script.write_text(_PUBLISHER, encoding="utf-8")
    video_port = _free_ports(STREAMS * 2)
    metadata_port = video_port + STREAMS

    def _run(mode: str = "", timeout_s: float = 20.0):
        command = [
            sys.executable, str(script), str(STREAMS), str(video_port), str(metadata_port),
            str(FRAMES), mode,
        ]
        return run_as_insight(
            command,
            streams=STREAMS,
            video_port=video_port,
            metadata_port=metadata_port,
            timeout_s=timeout_s,
            metadata_type="tracking",
            data_array_key="tracks",
            log_dir=tmp_path / "logs",
        ), metadata_port

    return _run


def test_receives_every_streams_video_messages_and_output(publisher, tmp_path):
    run, metadata_port = publisher()

    assert_every_stream_tracked(
        run, streams=STREAMS, frames=FRAMES, metadata_port=metadata_port, classes=CLASSES
    )
    assert sent_tracks(run.messages, metadata_port, CLASSES) == {i: FRAMES for i in range(STREAMS)}
    # The logs other suites get from the harness, kept by the receiver for a run it drives.
    assert (tmp_path / "logs" / "stdout.log").read_text() == run.stdout
    assert (tmp_path / "logs" / "stderr.log").read_text() == run.stderr
    assert "publisher.py" in (tmp_path / "logs" / "command.txt").read_text()


def test_kills_a_run_that_outlives_its_deadline_and_keeps_what_it_sent(publisher):
    run, metadata_port = publisher("hang", timeout_s=2.0)

    assert run.returncode != 0
    assert messages_per_stream(run.messages, metadata_port) == {i: FRAMES for i in range(STREAMS)}
    with pytest.raises(AssertionError, match="stdout:"):
        assert_every_stream_tracked(
            run, streams=STREAMS, frames=FRAMES, metadata_port=metadata_port, classes=CLASSES
        )


def test_the_shared_check_wants_every_frame_of_every_stream(publisher):
    run, metadata_port = publisher()

    with pytest.raises(AssertionError):
        assert_every_stream_tracked(
            run, streams=STREAMS, frames=FRAMES + 1, metadata_port=metadata_port, classes=CLASSES
        )
    with pytest.raises(AssertionError):
        assert_every_stream_tracked(
            run, streams=STREAMS + 1, frames=FRAMES, metadata_port=metadata_port, classes=CLASSES
        )


def test_a_malformed_message_fails_the_run(publisher):
    with pytest.raises(AssertionError, match="invalid metadata"):
        publisher("malformed")


def _message(port: int, stream_index: int, **track) -> MetadataJsonMessage:
    payload = {
        "type": "tracking",
        "timestamp": 0,
        "frame_id": "0",
        "stream_index": stream_index,
        "data": {
            "tracks": [
                {"id": "3", "label": "car", "confidence": 0.5, "bbox": [0, 0, 10, 10], **track}
            ]
        },
    }
    return MetadataJsonMessage(port, "tracking", json.dumps(payload), "0", 0, 1)


def test_sent_tracks_counts_valid_tracks_per_stream():
    messages = [_message(9100, 0), _message(9100, 0), _message(9101, 1, label="person")]

    assert sent_tracks(messages, 9100, CLASSES) == {0: 2, 1: 1}


@pytest.mark.parametrize(
    ("messages", "problem"),
    [
        ([_message(9101, 0)], "sent on another stream's port"),
        ([_message(9100, 0, label="bicycle")], "a label the example does not track"),
        ([_message(9100, 0, id="0")], "an ID that is not a positive number"),
        ([_message(9100, 0, id="3", label="car"), _message(9100, 0, id="3", label="person")],
         "an ID that changes label"),
        ([_message(9100, 0, confidence=1.5)], "a confidence above 1"),
        ([_message(9100, 0, bbox=[5, 5, 0, 10])], "an empty box"),
    ],
    ids=lambda value: value if isinstance(value, str) else None,
)
def test_sent_tracks_rejects_a_track_that_is_wrong(messages, problem):
    with pytest.raises(AssertionError):
        sent_tracks(messages, 9100, CLASSES)
