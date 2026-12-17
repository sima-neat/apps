"""Tests for agents/skills/apps-run-example/scripts, on a small bundle with a fake example."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

APPS_ROOT = Path(__file__).resolve().parents[2]
SKILL_SCRIPTS = Path("agents/skills/apps-run-example/scripts")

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
STREAM_MAIN = """\
import signal, sys, time
signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
print("ready")
while True:
    time.sleep(0.02)
"""

@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A checkout with the skill's scripts and a staged bundle of two examples."""
    ignore = shutil.ignore_patterns("__pycache__")
    shutil.copytree(APPS_ROOT / SKILL_SCRIPTS, tmp_path / SKILL_SCRIPTS, ignore=ignore)
    for name, config, main in (
        ("streams", STREAM_CONFIG, STREAM_MAIN),
        ("images", IMAGE_CONFIG, "raise SystemExit(3)\n"),
    ):
        source = tmp_path / "staged-apps/examples/detection" / name / "src"
        (source / "common").mkdir(parents=True)
        (source / "python").mkdir()
        (source / "common/config.yaml").write_text(config, encoding="utf-8")
        (source / "python/main.py").write_text(main, encoding="utf-8")
    return tmp_path


def _script(repo: Path, name: str, *args: str) -> subprocess.CompletedProcess[str]:
    command = [sys.executable, str(repo / SKILL_SCRIPTS / name), *args]
    return subprocess.run(command, capture_output=True, text=True, timeout=60, check=False)


def _configure_streams(repo: Path, *extra: str) -> subprocess.CompletedProcess[str]:
    settings = ["input.source=rtsp://127.0.0.1:8554/src1", "output.insight.host=127.0.0.1", *extra]
    return _script(repo, "configure.py", "streams", *(f"--set={item}" for item in settings))


def _run_config(repo: Path, example: str) -> Path:
    return repo / f"staged-apps/examples/detection/{example}/src/common/config.run.yaml"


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
    tests.mkdir(parents=True)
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
    models_dir = repo / "staged-apps/models"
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
    assert _script(repo, "configure.py", "images").returncode == 0
    result = _start(repo, "images", "10")
    assert result.returncode == 1 and "exit code 3" in result.stdout
