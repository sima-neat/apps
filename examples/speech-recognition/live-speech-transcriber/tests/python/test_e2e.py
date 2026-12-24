"""End-to-end tests: each scoped package transcribes the shipped WAV file, printing growing text,
and the default model reads the microphone SIMANEAT_TEST_MICROPHONE names until it is stopped.

tests/test-scope.yaml names the packages, and scripts/download_models.sh stages each one under the
models folder as the README unzips it, `<name>/w8a16/`. A pull request run uses Parakeet and
Nemotron 80 ms; a run with SIMANEAT_APPS_TEST_MODEL_VARIANTS=1 adds Nemotron 320 ms and the Fluid
Speech Pro packages, and the transcription test runs once per package. Run them through
tests/test.sh, which also installs onnxruntime and tokenizers from the example's requirements.txt.
The packages need sima-cli 2.1.25 or newer, the first release whose download policy accepts them.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from tests.utils.speech_sample import assert_transcript_follows_sample

EXAMPLE_DIR = Path(__file__).resolve().parents[2]
APPS_ROOT = EXAMPLE_DIR.parents[2]
MAIN_PY = EXAMPLE_DIR / "src" / "python" / "main.py"
MICROPHONE = os.environ.get("SIMANEAT_TEST_MICROPHONE", "").strip()
# Nemotron 80 ms runs on pull requests too; the remaining variants run only on nightly.
NEMOTRON_80MS = (
    Path("nemotron_3_5_asr_streaming_0_6b_80ms")
    / "w8a16"
    / "nemotron_3_5_asr_streaming_0_6b_80ms_w8a16_mpk.tar.gz"
)

pytestmark = pytest.mark.e2e


def model_id_for(model_path: Path) -> str:
    """The model.id that runs a package: nemotron for its two packages, parakeet for Parakeet
    and the Fluid Speech Pro fine-tunes."""
    return "nemotron" if model_path.name.startswith("nemotron") else "parakeet"


def test_transcribes_the_sample(e2e_model_path, test_timeout_ms, e2e_config_writer):
    model_id = model_id_for(e2e_model_path)
    config = e2e_config_writer({"model": {"id": model_id, "path": str(e2e_model_path)}})

    transcript = read_transcript(run_main(config, test_timeout_ms), model_id)

    assert_transcript_follows_sample(transcript)
    # Each step prints only the words it adds, so the opening words appear once.
    assert transcript.count("severe weather is") == 1, transcript


def test_nemotron_80ms_transcribes_the_sample(
    models_dir, test_timeout_ms, skip_unless_e2e_ready, e2e_config_writer
):
    model_path = models_dir / NEMOTRON_80MS
    skip_unless_e2e_ready(model_path.is_file(), f"nemotron_80ms not found: {model_path}")
    config = e2e_config_writer({"model": {"id": "nemotron", "path": str(model_path)}})

    transcript = read_transcript(run_main(config, test_timeout_ms), "nemotron")

    assert_transcript_follows_sample(transcript)
    # Each step prints only the words it adds, so the opening words appear once.
    assert transcript.count("severe weather is") == 1, transcript


def test_transcribes_the_microphone_until_stopped(e2e_model_path, e2e_config_writer):
    model_id = model_id_for(e2e_model_path)
    config = e2e_config_writer(
        {
            "model": {"id": model_id, "path": str(e2e_model_path)},
            "input": {"type": "microphone", "source": MICROPHONE},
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
    assert stdout.startswith(f"model={model_id} source={MICROPHONE}"), stdout
    assert "stopped after " in stdout, stdout


# CI has no capture device, and strict e2e fails on any skip, so without the variable the
# microphone test is not collected at all.
test_transcribes_the_microphone_until_stopped.__test__ = bool(MICROPHONE)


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
