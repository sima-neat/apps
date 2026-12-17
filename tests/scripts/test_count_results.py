"""Tests for skills/sima-run-example/scripts/count_results.py."""

from __future__ import annotations

import json
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "skills/sima-run-example/scripts"
sys.path.insert(0, str(SCRIPTS))

from count_results import Receiver, summarize


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _chunks(text: bytes, number: int, size: int) -> list[bytes]:
    parts = [text[i : i + size] for i in range(0, len(text), size)]
    head = b"N\x01" + number.to_bytes(8, "big")
    return [head + bytes([i, len(parts)]) + part for i, part in enumerate(parts)]


def _summary(datagrams: list[bytes]) -> tuple[float, list[str]]:
    video, metadata = _free_port(), _free_port()
    receiver = Receiver(video, metadata, 1)
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
            for datagram in datagrams:
                sender.sendto(datagram, ("127.0.0.1", metadata))
        receiver.receive(1)
    finally:
        receiver.close()
    return summarize(receiver.messages[0])


def test_counts_objects_and_empty_messages() -> None:
    filled = {"type": "object-detection", "data": {"objects": [{"label": "car"}, {"label": "bus"}]}}
    empty = {"type": "object-detection", "data": {"objects": []}}
    share, lines = _summary([json.dumps(message).encode() for message in (filled, empty)])
    assert share == 0.5
    assert lines[0] == "type=object-detection messages=2 with_results=1 average=1.00"
    assert "'car': 1" in lines[1]


def test_joins_split_pose_messages_and_reads_payload() -> None:
    poses = [{"id": "pose_1", "keypoints": [{"name": "nose", "x": 1}] * 40}]
    flat = json.dumps({"type": "pose-estimation", "data": {"poses": poses}}).encode()
    nested = json.dumps(
        {"type": "aux", "data": {"id": "world", "payload": {"poses": poses}}}
    ).encode()
    share, lines = _summary(_chunks(flat, 1, 500) + _chunks(nested, 2, 500))
    assert share == 1
    assert "type=pose-estimation messages=1 with_results=1 average=1.00" in lines
    assert "type=aux messages=1 with_results=1 average=1.00" in lines


def test_a_pose_without_keypoints_is_no_result() -> None:
    empty = {"type": "pose-estimation", "data": {"poses": [{"keypoints": []}]}}
    filled = {"type": "pose-estimation", "data": {"poses": [{"keypoints": [{"x": 1, "y": 2}]}]}}
    share, _ = _summary([json.dumps(message).encode() for message in (empty, filled)])
    assert share == 0.5


@pytest.mark.parametrize(("objects", "code"), [([{"label": "car"}], 0), ([], 1)])
def test_count_results_waits_for_the_example(objects: list[dict], code: int) -> None:
    video, metadata = _free_port(), _free_port()
    script = str(SCRIPTS / "count_results.py")
    command = [sys.executable, script, f"--video-port={video}", f"--metadata-port={metadata}"]
    process = subprocess.Popen([*command, "--seconds=1"], stdout=subprocess.PIPE, text=True)
    message = json.dumps({"type": "object-detection", "data": {"objects": objects}}).encode()
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
        while process.poll() is None:
            sender.sendto(message, ("127.0.0.1", metadata))
            time.sleep(0.05)
    output = process.communicate()[0]
    assert process.returncode == code, output
    assert f"channel 0: {'100%' if code == 0 else '0%'} of messages hold results" in output


def test_reports_a_channel_without_metadata() -> None:
    assert _summary([]) == (0.0, ["no metadata"])
