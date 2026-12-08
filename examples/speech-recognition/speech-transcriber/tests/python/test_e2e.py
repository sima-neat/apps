"""End-to-end tests: each model transcribes the shipped WAV file, printing growing text, Whisper
translates it into English and Parakeet refuses to, and the default model reads the microphone
SIMANEAT_TEST_MICROPHONE names until it is stopped.

The packages sit under the models folder as the README unpacks them. tests/test-scope.yaml keeps
these tests off in CI, which stages one file per model and lacks onnxruntime and tokenizers;
run them by hand on a DevKit.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

EXAMPLE_DIR = Path(__file__).resolve().parents[2]
APPS_ROOT = EXAMPLE_DIR.parents[2]
MAIN_PY = EXAMPLE_DIR / "src" / "python" / "main.py"
# Where the README puts each model, under the models folder, with its model.id.
MODELS = {
    "parakeet": (
        "parakeet",
        "parakeet_tdt_0_6b_v3/w8a16/model/parakeet_tdt_0_6b_v3_w8a16_mpk.tar.gz",
    ),
    "nemotron": (
        "nemotron",
        "nemotron_3_5_asr_streaming_0_6b/w8a16/model/"
        "nemotron_3_5_asr_streaming_0_6b_w8a16_mpk.tar.gz",
    ),
    "whisper-small": ("whisper", "whisper-small-a16w8"),
    "whisper-large-v3-turbo": ("whisper", "whisper-large-v3-turbo-a16w8"),
}
# Words every model gets right in the sample.
EXPECTED_WORDS = ("severe weather", "thunderstorms", "philosopher", "copper")

pytestmark = pytest.mark.e2e


@pytest.mark.parametrize("model", sorted(MODELS))
def test_transcribes_the_sample(
    model, models_dir, test_timeout_ms, skip_unless_e2e_ready, e2e_config_writer
):
    model_id, relative_path = MODELS[model]
    model_path = models_dir / relative_path
    skip_unless_e2e_ready(model_path.exists(), f"{model} not found: {model_path}")
    config = e2e_config_writer({"model": {"id": model_id, "path": str(model_path)}})

    transcript = read_transcript(run_main(config, test_timeout_ms), model_id)

    missing = [word for word in EXPECTED_WORDS if word not in transcript]
    assert not missing, f"missing {missing} in: {transcript}"
    # Each step prints only the words it adds, so the opening words appear once.
    assert transcript.count("severe weather is") == 1, transcript


def test_whisper_translates_the_sample(
    models_dir, test_timeout_ms, skip_unless_e2e_ready, e2e_config_writer
):
    model_id, relative_path = MODELS["whisper-small"]
    model_path = models_dir / relative_path
    skip_unless_e2e_ready(model_path.exists(), f"whisper-small not found: {model_path}")
    config = e2e_config_writer(
        {
            "model": {"id": model_id, "path": str(model_path)},
            "inference": {"task": "translate"},
        }
    )

    transcript = read_transcript(run_main(config, test_timeout_ms), model_id)

    # The sample is English, so its translation into English holds the same words.
    missing = [word for word in EXPECTED_WORDS if word not in transcript]
    assert not missing, f"missing {missing} in: {transcript}"


def test_parakeet_refuses_to_translate(models_dir, test_timeout_ms, e2e_config_writer):
    model_id, relative_path = MODELS["parakeet"]
    # Parakeet refuses the task before it reads the package, so the package need not exist.
    config = e2e_config_writer(
        {
            "model": {"id": model_id, "path": str(models_dir / relative_path)},
            "inference": {"task": "translate"},
        }
    )

    result = run_main(config, test_timeout_ms)

    assert result.returncode == 1, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    assert "inference.task: parakeet only transcribes" in result.stderr, result.stderr
    assert "transcribed in" not in result.stdout, result.stdout


def test_transcribes_the_microphone_until_stopped(
    models_dir, skip_unless_e2e_ready, e2e_config_writer
):
    device = os.environ.get("SIMANEAT_TEST_MICROPHONE", "").strip()
    skip_unless_e2e_ready(bool(device), "set SIMANEAT_TEST_MICROPHONE to a device arecord -L lists")
    model_id, relative_path = MODELS["parakeet"]
    model_path = models_dir / relative_path
    skip_unless_e2e_ready(model_path.exists(), f"parakeet not found: {model_path}")
    config = e2e_config_writer(
        {
            "model": {"id": model_id, "path": str(model_path)},
            "input": {"type": "microphone", "source": device},
        }
    )

    process = subprocess.Popen(
        [sys.executable, str(MAIN_PY), "--config", str(config)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=str(APPS_ROOT),
    )
    # Past the encoder's first load, so the run has read the microphone and decoded windows.
    time.sleep(40)
    process.send_signal(signal.SIGINT)
    stdout, stderr = process.communicate(timeout=60)

    # Nobody need speak, so only a clean start and stop are checked.
    assert process.returncode == 0, f"stdout:\n{stdout}\nstderr:\n{stderr}"
    assert stdout.startswith(f"model={model_id} source={device}"), stdout
    assert "stopped after " in stdout, stdout


def run_main(config: Path, test_timeout_ms: int) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(MAIN_PY), "--config", str(config)],
        capture_output=True,
        text=True,
        timeout=test_timeout_ms / 1000,
        cwd=str(APPS_ROOT),
    )


def read_transcript(result: subprocess.CompletedProcess[str], model_id: str) -> str:
    """The lowercase text a successful run of `model_id` streamed."""
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    lines = result.stdout.splitlines()
    assert lines[0].startswith(f"model={model_id} "), result.stdout
    # The runtime may log after the run ends, so the summary need not be the last line.
    done = [index for index, line in enumerate(lines) if line.startswith("transcribed in ")]
    assert done, result.stdout
    # The text streams onto one line, though the runtime may log in the middle of it.
    return " ".join(lines[1 : done[0]]).lower()
