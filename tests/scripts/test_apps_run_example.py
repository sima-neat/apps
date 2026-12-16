"""Tests for agents/skills/apps-run-example/scripts, on a small bundle with a fake example."""

from __future__ import annotations

import argparse
import json
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml

APPS_ROOT = Path(__file__).resolve().parents[2]
SKILL_SCRIPTS = Path("agents/skills/apps-run-example/scripts")
COUNT_SCRIPTS = Path("skills/sima-run-example/scripts")
sys.path[:0] = [str(APPS_ROOT / SKILL_SCRIPTS), str(APPS_ROOT / COUNT_SCRIPTS)]

import verify
from count_results import Receiver, summarize

STREAM_CONFIG = """\
model:
  path: ../../../../../models/detector/w8a8/detector_mpk.tar.gz  # comment
input:
  source:
    - rtsp://<rtsp-source-ip>:<port>/<stream-name>
    - rtsp://<rtsp-source-ip>:<port>/<stream-name>
  fps: 0
inference:
  min_score: 0.5
output:
  insight:
    host: <insight-host-ip>
    video_port_base: 9000
    metadata_port_base: 9100
"""
IMAGE_CONFIG = """\
model:
  path: ../../../../../models/detector_mpk.tar.gz
input:
  source: assets/datasets/coco
output:
  dir: sandbox/images
"""
# Sends one message per stream and frame, with results unless min_score is above 0.9.
STREAM_MAIN = """\
import json, signal, socket, sys, time, yaml
signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
config = yaml.safe_load(open(sys.argv[2]))
found = [{"label": "car"}] if config["inference"]["min_score"] <= 0.9 else []
insight = config["output"]["insight"]
sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
print("ready")
while True:
    for stream in range(len(config["input"]["source"])):
        message = {"type": "object-detection", "data": {"objects": found}}
        port = insight["metadata_port_base"] + stream
        sender.sendto(json.dumps(message).encode(), (insight["host"], port))
    time.sleep(0.02)
"""
IMAGE_MAIN = """\
import sys, yaml
from pathlib import Path
config = yaml.safe_load(open(sys.argv[2]))
out = Path(config["output"]["dir"])
out.mkdir(parents=True, exist_ok=True)
for image in sorted(Path(config["input"]["source"]).iterdir()):
    (out / (image.stem + "_out.png")).write_bytes(b"image")
"""


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A checkout with the skill's scripts and a staged bundle of two examples."""
    ignore = shutil.ignore_patterns("__pycache__")
    for scripts in (SKILL_SCRIPTS, COUNT_SCRIPTS):
        shutil.copytree(APPS_ROOT / scripts, tmp_path / scripts, ignore=ignore)
    for name, config, main in (
        ("streams", STREAM_CONFIG, STREAM_MAIN),
        ("images", IMAGE_CONFIG, IMAGE_MAIN),
    ):
        source = tmp_path / "prebuilt-apps/examples/detection" / name / "src"
        (source / "common").mkdir(parents=True)
        (source / "python").mkdir()
        (source / "common/config.yaml").write_text(config, encoding="utf-8")
        (source / "python/main.py").write_text(main, encoding="utf-8")
    images = tmp_path / "prebuilt-apps/assets/datasets/coco"
    images.mkdir(parents=True)
    for name in ("a.jpg", "b.jpg"):
        (images / name).write_bytes(b"image")
    return tmp_path


def _script(repo: Path, name: str, *args: str) -> subprocess.CompletedProcess[str]:
    command = [sys.executable, str(repo / SKILL_SCRIPTS / name), *args]
    return subprocess.run(command, capture_output=True, text=True, timeout=60, check=False)


def _configure_streams(repo: Path, *extra: str) -> subprocess.CompletedProcess[str]:
    settings = ["input.source=rtsp://127.0.0.1:8554/src1", "output.insight.host=127.0.0.1", *extra]
    return _script(repo, "configure.py", "streams", *(f"--set={item}" for item in settings))


def _run_config(repo: Path, example: str) -> Path:
    return repo / f"prebuilt-apps/examples/detection/{example}/src/common/config.run.yaml"


def test_configure_fills_each_stream_and_keeps_the_packaged_config(repo: Path) -> None:
    result = _configure_streams(repo, "inference.min_score=1")
    assert result.returncode == 0, result.stderr
    config = yaml.safe_load(_run_config(repo, "streams").read_text(encoding="utf-8"))
    assert config["input"]["source"] == ["rtsp://127.0.0.1:8554/src1"] * 2
    assert config["inference"]["min_score"] == 1.0
    packaged = _run_config(repo, "streams").with_name("config.yaml")
    assert packaged.read_text(encoding="utf-8") == STREAM_CONFIG


@pytest.mark.parametrize(
    ("setting", "error"),
    [
        ("input.fsp=30", "has no key input.fsp"),
        ("input.fps=fast", "input.fps takes a value like 0"),
        ("output.insight=x", "holds other keys"),
        ("input.source=[1, 2]", "takes one string, or a list"),
    ],
)
def test_configure_rejects_a_wrong_key_or_type(repo: Path, setting: str, error: str) -> None:
    result = _configure_streams(repo, setting)
    assert result.returncode == 2
    assert error in result.stderr


def test_configure_switches_to_another_input_type(repo: Path) -> None:
    (repo / "examples").mkdir(exist_ok=True)
    shutil.copy(APPS_ROOT / "examples/config-keys.yaml", repo / "examples/config-keys.yaml")
    command = ("configure.py", "streams", "--delete=input.fps", "--set=output.insight.host=h")
    command += ("--set=input.source=camera-1", "--add=app.ssl_strict=true")
    result = _script(repo, *command, "--add=input.usb.format=mjpeg")
    assert result.returncode == 0, result.stderr
    config = yaml.safe_load(_run_config(repo, "streams").read_text(encoding="utf-8"))
    assert config["input"] == {"source": ["camera-1"] * 2, "usb": {"format": "mjpeg"}}
    assert config["app"] == {"ssl_strict": True}

    for option, error in (
        ("--add=input.usb.fromat=mjpeg", "has no key input.usb.fromat"),
        ("--add=inference.min_score=1", "Change it with --set"),
        ("--delete=input.rtsp", "has no key input.rtsp"),
    ):
        result = _script(repo, *command, option)
        assert result.returncode != 0 and error in result.stderr


def test_configure_names_each_placeholder_and_removes_the_old_run_config(repo: Path) -> None:
    assert _configure_streams(repo).returncode == 0
    result = _script(repo, "configure.py", "streams", "--set", "input.fps=30")
    assert result.returncode == 2
    assert "input.source = " in result.stderr and "output.insight.host = " in result.stderr
    assert not _run_config(repo, "streams").exists()


def test_download_puts_the_model_at_its_path(repo: Path) -> None:
    for script in ("tests/utils/test_scope.py", "scripts/download_models.sh", "deps/manifest.json"):
        (repo / script).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(APPS_ROOT / script, repo / script)
    tests = repo / "examples/detection/streams/tests"
    (tests / "python").mkdir(parents=True)
    (tests / "python/test_e2e.py").touch()
    (tests.parent / "README.md").touch()
    registry = {"source": "model-registry", "ref": "main", "spec": "latest", "variant": "w8a8"}
    models = {
        name: {**registry, "name": name, "file": f"{name}_mpk.tar.gz"}
        for name in ("detector", "unused")
    }
    (tests / "test-scope.yaml").write_text(yaml.safe_dump({"models": models}), encoding="utf-8")
    sima_cli = repo / "sima-cli"
    sima_cli.write_text(
        '#!/usr/bin/env bash\n# sima-cli models download --id <id> --variant <v> ... --output <dir>\n'
        'echo "$4" >> "$(dirname "$0")/calls"\n'
        'while [[ "$1" != --output ]]; do shift; done\n'
        'mkdir -p "$2/detector/w8a8" && echo model > "$2/detector/w8a8/detector_mpk.tar.gz"\n',
        encoding="utf-8",
    )
    sima_cli.chmod(0o755)
    assert _configure_streams(repo).returncode == 0

    command = [sys.executable, str(repo / SKILL_SCRIPTS / "download_models.py"), "streams"]
    for expected in ("downloaded ", "present "):
        result = subprocess.run(
            command,
            env={"PATH": "/usr/bin:/bin", "SIMA_CLI_BIN": str(sima_cli)},
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert expected in result.stdout
    models_dir = repo / "prebuilt-apps/models"
    assert (models_dir / "detector/w8a8/detector_mpk.tar.gz").read_text() == "model\n"
    assert [path.name for path in models_dir.iterdir()] == ["detector"]
    assert (repo / "calls").read_text(encoding="utf-8") == "detector\n"


def test_download_stops_before_a_model_that_is_a_whole_folder(repo: Path) -> None:
    tests = repo / "examples/detection/streams/tests"
    tests.mkdir(parents=True)
    models = {"detector": {"file": "detector_mpk.tar.gz", "package": True}}
    (tests / "test-scope.yaml").write_text(yaml.safe_dump({"models": models}), encoding="utf-8")
    assert _configure_streams(repo).returncode == 0

    result = _script(repo, "download_models.py", "streams")
    assert result.returncode != 0
    assert "Prepare the Model" in result.stderr


def test_download_needs_the_text_encoder_next_to_efficientsam3(repo: Path) -> None:
    tests = repo / "examples/detection/streams/tests"
    tests.mkdir(parents=True)
    models = {"efficientsam3": {"file": "efficientsam3_mpk.tar.gz"}}
    (tests / "test-scope.yaml").write_text(yaml.safe_dump({"models": models}), encoding="utf-8")
    path = "model.path=../../../../../models/efficientsam3_mpk.tar.gz"
    assert _configure_streams(repo, path).returncode == 0

    result = _script(repo, "download_models.py", "streams")
    assert result.returncode != 0
    assert "models/efficientsam3_text_encoder_mpk.tar.gz" in result.stderr


def _start(repo: Path, example: str, settle: str = "1") -> subprocess.CompletedProcess[str]:
    options = ("--language", "python", "--python", sys.executable, "--settle", settle)
    return _script(repo, "run.py", "start", example, *options)


def test_run_stops_a_continuous_example_with_its_exit_code(repo: Path) -> None:
    assert _configure_streams(repo).returncode == 0
    started = _start(repo, "streams")
    try:
        assert started.returncode == 0, started.stdout + started.stderr
        assert "ready" in started.stdout and "running, PID" in started.stdout
        second = _start(repo, "streams")
        assert second.returncode == 2 and "already runs" in second.stderr
    finally:
        stopped = _script(repo, "run.py", "stop", "streams")
    assert stopped.returncode == 0 and "exit code 0" in stopped.stdout


def test_run_reports_an_example_that_fails_at_start(repo: Path) -> None:
    main = repo / "prebuilt-apps/examples/detection/images/src/python/main.py"
    main.write_text("raise SystemExit(3)\n", encoding="utf-8")
    assert _script(repo, "configure.py", "images").returncode == 0
    result = _start(repo, "images", "10")
    assert result.returncode == 1 and "exit code 3" in result.stdout


def test_verify_counts_only_the_files_of_the_last_run(repo: Path) -> None:
    assert _script(repo, "configure.py", "images").returncode == 0
    assert _start(repo, "images", "10").returncode == 0
    assert _script(repo, "verify.py", "output", "images").returncode == 0

    # The second run writes nothing, and the files of the first one are still there.
    main = repo / "prebuilt-apps/examples/detection/images/src/python/main.py"
    main.write_text("", encoding="utf-8")
    assert _start(repo, "images", "10").returncode == 0
    result = _script(repo, "verify.py", "output", "images")
    assert result.returncode == 1 and "0 images" in result.stdout


@pytest.mark.parametrize(("min_score", "code"), [("0.5", 0), ("0.95", 1)])
def test_verify_results_fails_when_the_example_finds_nothing(
    repo: Path, min_score: str, code: int
) -> None:
    assert _configure_streams(repo, f"inference.min_score={min_score}").returncode == 0
    options = ("--language", "python", "--python", sys.executable, "--seconds", "2")
    result = _script(repo, "verify.py", "results", "streams", *options)
    assert result.returncode == code, result.stdout + result.stderr
    assert "stream 1: " + ("100%" if code == 0 else "0%") in result.stdout
    assert not _run_config(repo, "streams").with_name("config.count.yaml").exists()


def test_verify_results_waits_for_an_example_that_loads_slowly(repo: Path) -> None:
    main = repo / "prebuilt-apps/examples/detection/streams/src/python/main.py"
    main.write_text(STREAM_MAIN.replace('print("ready")', "time.sleep(4)"), encoding="utf-8")
    assert _configure_streams(repo).returncode == 0
    options = ("--language", "python", "--python", sys.executable, "--seconds", "1")
    result = _script(repo, "verify.py", "results", "streams", *options)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(("startup", "passed"), [(60, True), (0, False)])
def test_verify_output_waits_for_an_example_that_loads_slowly(
    monkeypatch: pytest.MonkeyPatch, startup: float, passed: bool
) -> None:
    readings = iter([0, 0, 0, 5])  # The counter rises only between the second two readings.
    monkeypatch.setattr(
        verify, "channel_counters", lambda _: {0: {"metadata": {"messages_received": next(readings)}}}
    )
    monkeypatch.setattr(verify.run, "running", lambda _: True)
    config = {
        "input": {"source": "rtsp://127.0.0.1:8554/src1"},
        "output": {"video_enabled": False, "insight": {"video_port_base": 9000}},
    }
    args = argparse.Namespace(insight="", first_channel=None, seconds=0, startup=startup)
    assert verify.check_insight(config, {"started": time.time()}, args) is passed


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
    script = str(APPS_ROOT / COUNT_SCRIPTS / "count_results.py")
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
