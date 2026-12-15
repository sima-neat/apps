"""End-to-end tests: each scoped Whisper model transcribes the shipped WAV file, printing growing
text, and Whisper small translates it into English.

tests/test-scope.yaml names the models, and scripts/download_models.sh stages each one under the
models folder as the folder the CLI delivers, `<name>/w8a16/`, whose manifest.json is the file
the scope checks for. A pull request run uses Whisper small; a run with
SIMANEAT_APPS_TEST_MODEL_VARIANTS=1 adds large-v3-turbo. Run them through tests/test.sh.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

EXAMPLE_DIR = Path(__file__).resolve().parents[2]
APPS_ROOT = EXAMPLE_DIR.parents[2]
MAIN_PY = EXAMPLE_DIR / "src" / "python" / "main.py"
# Whisper small's folder under the models folder, as the scope stages it; only it translates.
WHISPER_SMALL = Path("whisper_small") / "w8a16"
# Words every model gets right in the sample.
EXPECTED_WORDS = ("severe weather", "thunderstorms", "philosopher", "copper")

pytestmark = pytest.mark.e2e


def model_folder(model_path: Path) -> Path:
    """The folder ASRModel loads: the scope points at the folder's manifest.json."""
    return model_path.parent if model_path.name == "manifest.json" else model_path


def test_transcribes_the_sample(e2e_model_path, test_timeout_ms, e2e_config_writer):
    folder = model_folder(e2e_model_path)
    config = e2e_config_writer({"model": {"path": str(folder)}})

    transcript = read_transcript(run_main(config, test_timeout_ms))

    missing = [word for word in EXPECTED_WORDS if word not in transcript]
    assert not missing, f"missing {missing} in: {transcript}"
    # Each piece prints only the words it adds, so the opening words appear once.
    assert transcript.count("severe weather is") == 1, transcript


def test_whisper_small_translates_the_sample(
    models_dir, test_timeout_ms, skip_unless_e2e_ready, e2e_config_writer
):
    folder = models_dir / WHISPER_SMALL
    skip_unless_e2e_ready(folder.is_dir(), f"whisper_small not found: {folder}")
    # With the language set to German, transcribing this English sample writes German, so only
    # translating gives the English words.
    config = e2e_config_writer(
        {
            "model": {"path": str(folder)},
            "inference": {"language": "de", "task": "translate"},
        }
    )

    transcript = read_transcript(run_main(config, test_timeout_ms))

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


def read_transcript(result: subprocess.CompletedProcess[str]) -> str:
    """The lowercase text a successful run streamed."""
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    lines = result.stdout.splitlines()
    # The first line names the model folder and the source.
    assert lines[0].startswith("model=") and " source=" in lines[0], result.stdout
    # The runtime may log after the run ends, so the summary need not be the last line.
    done = [index for index, line in enumerate(lines) if line.startswith("transcribed in ")]
    assert done, result.stdout
    # The text streams onto one line, though the runtime may log in the middle of it.
    return " ".join(lines[1 : done[0]]).lower()
