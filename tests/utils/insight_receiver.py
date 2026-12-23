"""Receive what a multi-stream example sends to Insight while it runs.

A multi-stream suite is the Insight of its run: it binds the video and metadata ports
the example publishes to on loopback, reads while the example runs so no socket buffer
drops a message, and checks every track against the stream it came from. The tracker
suite and the container suite run the same example in two ways, so the receiver lives
here and each suite stays about its own way of running it.
"""

from __future__ import annotations

import json
import shlex
import socket
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Collection, Sequence

from tests.utils.metadata_json_listener import MetadataJsonListener, MetadataJsonMessage

# An RTP packet starts with its version, 2, in the top two bits and has a 12-byte header.
_RTP_VERSION = 2
_RTP_HEADER_SIZE = 12
_MAX_DATAGRAM = 65536


@dataclass(frozen=True)
class InsightRun:
    """What Insight saw of one run: how the process ended, what it printed, the metadata
    messages it sent, and the streams whose video arrived."""

    returncode: int
    stdout: str
    stderr: str
    messages: list[MetadataJsonMessage]
    video_streams: set[int]


def run_as_insight(
    command: Sequence[str],
    *,
    streams: int,
    video_port: int,
    metadata_port: int,
    timeout_s: float,
    metadata_type: str,
    data_array_key: str,
    cwd: Path | str | None = None,
    log_dir: Path | None = None,
) -> InsightRun:
    """Run `command` until it exits or `timeout_s` passes, receiving on loopback as Insight.

    Stream `i` publishes video to `video_port + i` and metadata to `metadata_port + i`. A
    command still running at the deadline is killed, which its return code shows. A
    metadata message that is not valid for `metadata_type` fails the run. With `log_dir`,
    the command and what it printed are kept there as command.txt, stdout.log and
    stderr.log, as the harness keeps them for every other e2e run.
    """
    videos: list[socket.socket] = []
    messages: list[MetadataJsonMessage] = []
    errors: list[str] = []
    with MetadataJsonListener(
        "127.0.0.1",
        metadata_port,
        num_ports=streams,
        metadata_type=metadata_type,
        data_array_key=data_array_key,
        # Each wait reads every stream's port, not only the first one with a message.
        require_all_ports=True,
    ) as listener:
        try:
            # Bind before the example starts, so its first packets have somewhere to go.
            for index in range(streams):
                video = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                video.bind(("127.0.0.1", video_port + index))
                video.setblocking(False)
                videos.append(video)
            process = subprocess.Popen(
                list(command),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                cwd=None if cwd is None else str(cwd),
            )
            deadline = time.monotonic() + timeout_s
            while process.poll() is None and time.monotonic() < deadline:
                received = listener.wait_for_messages(0.2)
                messages += received.messages
                if received.error and not received.timed_out:
                    errors.append(received.error)
            if process.poll() is None:
                process.kill()
            stdout, stderr = process.communicate()
            rest = listener.drain_pending()
            messages += rest.messages
            if rest.error:
                errors.append(rest.error)
            video_streams = set()
            for index, video in enumerate(videos):
                try:
                    packet = video.recv(_MAX_DATAGRAM)
                except BlockingIOError:
                    continue
                if len(packet) > _RTP_HEADER_SIZE and packet[0] >> 6 == _RTP_VERSION:
                    video_streams.add(index)
        finally:
            for video in videos:
                video.close()
    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        (log_dir / "command.txt").write_text(shlex.join(str(part) for part in command) + "\n")
        (log_dir / "stdout.log").write_text(stdout)
        (log_dir / "stderr.log").write_text(stderr)
    assert not errors, f"invalid metadata: {errors}\nstderr:\n{stderr}"
    return InsightRun(process.returncode, stdout, stderr, messages, video_streams)


def messages_per_stream(
    messages: Sequence[MetadataJsonMessage], metadata_port: int
) -> dict[int, int]:
    """How many metadata messages each stream sent, by the port it sent them to."""
    counts: dict[int, int] = {}
    for message in messages:
        index = message.port - metadata_port
        counts[index] = counts.get(index, 0) + 1
    return counts


def sent_tracks(
    messages: Sequence[MetadataJsonMessage], metadata_port: int, classes: Collection[str]
) -> dict[int, int]:
    """The tracks each stream sent, after checking every message against its stream.

    `classes` are the labels the example tracks, from its config. A track outside them,
    an ID that is not a positive number, an ID that changes label within its stream, a
    confidence outside 0 to 1, or an empty box fails the check.
    """
    tracks: dict[int, int] = {}
    ids: dict[int, dict[str, str]] = {}
    for message in messages:
        payload = json.loads(message.payload)
        index = message.port - metadata_port
        assert payload["stream_index"] == index, (message.port, payload["stream_index"])
        for track in payload["data"]["tracks"]:
            assert track["label"] in classes, track
            assert str(track["id"]).isdigit() and int(track["id"]) > 0, track
            # A track keeps its class: an ID never changes label within a stream.
            assert ids.setdefault(index, {}).setdefault(track["id"], track["label"]) == track[
                "label"
            ], track
            assert 0 <= track["confidence"] <= 1, track
            # The serializer clips a box to the frame, so only an empty box is wrong here.
            assert track["bbox"][2] > 0 and track["bbox"][3] > 0, track
        tracks[index] = tracks.get(index, 0) + len(payload["data"]["tracks"])
    return tracks


def assert_every_stream_tracked(
    run: InsightRun, *, streams: int, frames: int, metadata_port: int, classes: Collection[str]
) -> None:
    """Check a run that tracked `frames` frames on each of `streams` streams: it exited
    cleanly, every stream's video reached its channel, every stream sent one message per
    frame, and some frame carried a track. The tracker suite and the container suite share
    this check, so a difference between the native run and the container fails it."""
    assert run.returncode == 0, f"stdout:\n{run.stdout}\nstderr:\n{run.stderr}"
    for index in range(streams):
        assert f"stream {index}: frames={frames}" in run.stdout, run.stdout
    assert run.video_streams == set(range(streams)), "a stream's video did not reach its channel"
    # Every tracked frame sends a message, even without tracks, so each stream sends `frames`.
    per_stream = messages_per_stream(run.messages, metadata_port)
    assert per_stream == {index: frames for index in range(streams)}, per_stream
    tracks = sent_tracks(run.messages, metadata_port, classes)
    # The test streams show people, so the example tracks some.
    assert sum(tracks.values()) > 0, "no frame carried a track"
