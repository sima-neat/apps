"""End-to-end tests: each scoped model transcribes the shipped WAV file, printing growing text,
its language-label file lists the languages of its package, and Whisper small translates the file
into English.

tests/test-scope.yaml names the models, and scripts/download_models.sh stages each one under the
models folder as the CLI delivers it, `<name>/w8a16/`: a Whisper folder, whose manifest.json is the
file the scope checks for, or the Cohere encoder package beside its model/ folder. A pull request
run uses Whisper small; a run with SIMANEAT_APPS_TEST_MODEL_VARIANTS=1 adds large-v3-turbo and
Cohere. Run them through tests/test.sh, which also installs the example's requirements.txt.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from tests.utils.speech_sample import assert_transcript_follows_sample

EXAMPLE_DIR = Path(__file__).resolve().parents[2]
APPS_ROOT = EXAMPLE_DIR.parents[2]
MAIN_PY = EXAMPLE_DIR / "src" / "python" / "main.py"
# Whisper small's folder under the models folder, as the scope stages it. Only it translates.
WHISPER_SMALL = Path("whisper_small") / "w8a16"
LABELS_DIR = APPS_ROOT / "support" / "labels"
# Whisper's language tokens in tokenizer.json, <|en|> to <|su|>: the 99 every Whisper model has.
WHISPER_LANGUAGE_TOKEN_IDS = range(50259, 50358)
# Phrases every model writes once, in the order the sample says them: at least two from each of
# its four recordings, so the words on both sides of each model's cuts are checked.
EXPECTED_WORDS = (
    "generic term",
    "human life",
    "thunderstorms",
    "cyclones",
    "philosopher",
    "four elements",
    "they were earth",
    "chemical elements",
    "copper",
    "primitive tools",
)

pytestmark = pytest.mark.e2e


def model_settings(model_path: Path) -> dict[str, str]:
    """The model keys that run a scoped model: Whisper's folder, which the scope points into at
    its manifest.json, or Cohere's encoder package."""
    if model_path.name == "manifest.json":
        return {"id": "whisper", "path": str(model_path.parent)}
    return {"id": "cohere", "path": str(model_path)}


def test_transcribes_the_sample(e2e_model_path, test_timeout_ms, e2e_config_writer):
    # The example names the language for Cohere, and the sample is English.
    config = e2e_config_writer(
        {"model": model_settings(e2e_model_path), "inference": {"language": "en"}}
    )

    transcript = read_transcript(run_main(config, test_timeout_ms))

    assert_words_once_in_order(transcript)


def test_language_file_lists_the_languages_of_the_package(e2e_model_path):
    package = e2e_model_path.parent
    if model_settings(e2e_model_path)["id"] == "whisper":
        tokenizer = json.loads((package / "devkit" / "tokenizer.json").read_text(encoding="utf-8"))
        tokens = {token["id"]: token["content"] for token in tokenizer["added_tokens"]}
        # Each token is a code between <| and |>. The file ends with auto, which is no token.
        codes = [tokens[token_id][2:-2] for token_id in WHISPER_LANGUAGE_TOKEN_IDS] + ["auto"]
        labels = LABELS_DIR / "whisper_languages.txt"
    else:
        processor = json.loads(
            (package / "model" / "processor_config.json").read_text(encoding="utf-8")
        )
        codes = processor["prompt_slots"]["language"]["values"]
        labels = LABELS_DIR / "cohere_languages.txt"
    assert labels.read_text(encoding="utf-8").splitlines() == codes


def test_whisper_small_translates_the_sample(
    models_dir, test_timeout_ms, skip_unless_e2e_ready, e2e_config_writer
):
    folder = models_dir / WHISPER_SMALL
    skip_unless_e2e_ready(folder.is_dir(), f"whisper_small not found: {folder}")
    # With the language set to German, transcribing this English sample writes German, so only
    # translating gives the English words.
    config = e2e_config_writer(
        {
            "model": {"id": "whisper", "path": str(folder)},
            "inference": {"language": "de", "task": "translate"},
        }
    )

    transcript = read_transcript(run_main(config, test_timeout_ms))

    assert_words_once_in_order(transcript)


def assert_words_once_in_order(transcript: str) -> None:
    """Each expected word appears once, in the order the sample says them. A clip that is left out
    or read twice drops or repeats the words around its cut."""
    assert_transcript_follows_sample(transcript)
    assert transcript.count("severe weather is") == 1, transcript
    counts = {word: transcript.count(word) for word in EXPECTED_WORDS}
    assert set(counts.values()) == {1}, f"{counts} in: {transcript}"
    positions = [transcript.index(word) for word in EXPECTED_WORDS]
    assert positions == sorted(positions), f"{dict(zip(EXPECTED_WORDS, positions))}: {transcript}"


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
    # The first line names the model folder or package and the source.
    assert lines[0].startswith("model=") and " source=" in lines[0], result.stdout
    # The runtime may log after the run ends, so the summary need not be the last line.
    done = [index for index, line in enumerate(lines) if line.startswith("transcribed in ")]
    assert done, result.stdout
    # The text streams onto one line, though the runtime may log in the middle of it.
    return " ".join(lines[1 : done[0]]).lower()
