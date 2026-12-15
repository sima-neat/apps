"""Tests for skills/sima-run-example/scripts/count_results.py with the message forms examples send."""

import json
import socket
import subprocess
import sys
from pathlib import Path

APPS_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = APPS_ROOT / "skills/sima-run-example/scripts/count_results.py"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _chunks(text: bytes, number: int, size: int) -> list[bytes]:
    parts = [text[i : i + size] for i in range(0, len(text), size)]
    head = b"N\x01" + number.to_bytes(8, "big")
    return [head + bytes([i, len(parts)]) + part for i, part in enumerate(parts)]


def _count(datagrams: list[bytes]) -> str:
    video, metadata = _free_port(), _free_port()
    command = [sys.executable, str(SCRIPT), "--video-port", str(video)]
    command += ["--metadata-port", str(metadata), "--seconds", "3"]
    with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as process:
        assert process.stdout is not None
        assert process.stdout.readline().startswith("listening")
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
            for datagram in datagrams:
                sender.sendto(datagram, ("127.0.0.1", metadata))
        output, _ = process.communicate(timeout=20)
    assert process.returncode == 0
    return output


def test_counts_objects_and_empty_messages() -> None:
    filled = {"type": "object-detection", "data": {"objects": [{"label": "car"}, {"label": "bus"}]}}
    empty = {"type": "object-detection", "data": {"objects": []}}
    output = _count([json.dumps(message).encode() for message in (filled, empty)])
    assert "type=object-detection messages=2 with_results=1 average=1.00" in output
    assert "'car': 1" in output


def test_joins_split_pose_messages_and_reads_payload() -> None:
    poses = [{"id": "pose_1", "keypoints": [{"name": "nose", "x": 1}] * 40}]
    flat = json.dumps({"type": "pose-estimation", "data": {"poses": poses}}).encode()
    nested = json.dumps(
        {"type": "aux", "data": {"id": "world", "payload": {"poses": poses}}}
    ).encode()
    output = _count(_chunks(flat, 1, 500) + _chunks(nested, 2, 500))
    assert "type=pose-estimation messages=1 with_results=1 average=1.00" in output
    assert "type=aux messages=1 with_results=1 average=1.00" in output


def test_reports_a_channel_without_metadata() -> None:
    assert "channel 0: no metadata" in _count([])
