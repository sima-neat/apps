"""End-to-end tests: each Whisper model transcribes the shipped WAV file, printing growing text, and
Whisper small translates it into English.

The model folders sit under the models folder as the README downloads them. tests/test-scope.yaml
keeps these tests off in CI, which downloads no Hugging Face model folder; run them by hand on a
DevKit.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

EXAMPLE_DIR = Path(__file__).resolve().parents[2]
APPS_ROOT = EXAMPLE_DIR.parents[2]
MAIN_PY = EXAMPLE_DIR / "src" / "python" / "main.py"
# Where the README puts each model folder, under the models folder.
MODELS = ("whisper-small-a16w8", "whisper-large-v3-turbo-a16w8")
# Words every model gets right in the sample.
EXPECTED_WORDS = ("severe weather", "thunderstorms", "philosopher", "copper")

pytestmark = pytest.mark.e2e


@pytest.mark.parametrize("model", MODELS)
def test_transcribes_the_sample(
    model, models_dir, test_timeout_ms, skip_unless_e2e_ready, e2e_config_writer
):
    model_path = models_dir / model
    skip_unless_e2e_ready(model_path.exists(), f"{model} not found: {model_path}")
    config = e2e_config_writer({"model": {"path": str(model_path)}})

    transcript = read_transcript(run_main(config, test_timeout_ms), model)

    missing = [word for word in EXPECTED_WORDS if word not in transcript]
    assert not missing, f"missing {missing} in: {transcript}"
    # Each step prints only the words it adds, so the opening words appear once.
    assert transcript.count("severe weather is") == 1, transcript


def test_whisper_translates_the_sample(
    models_dir, test_timeout_ms, skip_unless_e2e_ready, e2e_config_writer
):
    model_path = models_dir / "whisper-small-a16w8"
    skip_unless_e2e_ready(model_path.exists(), f"whisper-small-a16w8 not found: {model_path}")
    # With the language set to German, transcribing this English sample writes German, so only
    # translating gives the English words.
    config = e2e_config_writer(
        {
            "model": {"path": str(model_path)},
            "inference": {"language": "de", "task": "translate"},
        }
    )

    transcript = read_transcript(run_main(config, test_timeout_ms), "whisper-small-a16w8")

    missing = [word for word in EXPECTED_WORDS if word not in transcript]
    assert not missing, f"missing {missing} in: {transcript}"


def run_main(config: Path, test_timeout_ms: int) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(MAIN_PY), "--config", str(config)],
        capture_output=True,
        text=True,
        timeout=test_timeout_ms / 1000,
        cwd=str(APPS_ROOT),
    )


def read_transcript(result: subprocess.CompletedProcess[str], model: str) -> str:
    """The lowercase text a successful run of the model folder `model` streamed."""
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    lines = result.stdout.splitlines()
    assert lines[0].startswith(f"model={model} "), result.stdout
    # The runtime may log after the run ends, so the summary need not be the last line.
    done = [index for index, line in enumerate(lines) if line.startswith("transcribed in ")]
    assert done, result.stdout
    # The text streams onto one line, though the runtime may log in the middle of it.
    return " ".join(lines[1 : done[0]]).lower()
