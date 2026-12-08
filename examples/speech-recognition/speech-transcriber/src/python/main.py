"""Transcribe a 16 kHz mono WAV file or a microphone with Parakeet, Nemotron, or Whisper, or
translate it into English with Whisper, and stream the text as each step decodes it.

Each model's class in utils/ holds its whole Neat flow, because each model splits the audio,
carries state, and decodes in its own way.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import pyneat

# The helpers the examples share live in <apps root>/support/python.
for apps_root in Path(__file__).resolve().parents:
    if (apps_root / "support" / "python" / "sima_examples").is_dir():
        sys.path.insert(0, str(apps_root / "support" / "python"))
        break
else:
    raise SystemExit("support/python not found above this example; reinstall the Apps package")

from sima_examples.config import Config
from sima_examples.labels import load_labels
from sima_examples.stop_signals import stop_on_signals
from utils.audio_source import file_blocks, microphone_blocks
from utils.nemotron import Nemotron_3_5_AsrStreaming_0_6b
from utils.parakeet import ParakeetTdt_0_6b_v3
from utils.whisper import Whisper

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "common" / "config.yaml"
# Each model's language-label file, which its class names.
LABELS_DIR = apps_root / "support" / "labels"
# The audio blocks of each input.type value.
AUDIO_SOURCES = {"file": file_blocks, "microphone": microphone_blocks}
# The class of each model.id value.
TRANSCRIBERS = {
    "parakeet": ParakeetTdt_0_6b_v3,
    "nemotron": Nemotron_3_5_AsrStreaming_0_6b,
    "whisper": Whisper,
}
# The ASR task of each inference.task value.
TASKS = {"transcribe": pyneat.ASRTask.Transcribe, "translate": pyneat.ASRTask.Translate}


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser.parse_args(argv)


def model_languages(Transcriber: type, config: Config) -> list[str]:  # noqa: N803 - a class
    """The labels of the model's language-label file, in its slot order, after checking that
    inference.language is one of them. A model without a file detects the language itself and
    reads no labels."""
    if Transcriber.LANGUAGES is None:
        return []
    languages = load_labels(LABELS_DIR / Transcriber.LANGUAGES)
    language = config.string("inference.language")
    if language == "N/A" or language not in languages:
        raise ValueError(
            f"inference.language: unknown value '{language}' for {config.string('model.id')} "
            f"(expected a label from support/labels/{Transcriber.LANGUAGES})"
        )
    return languages


def main(argv: list[str] | None = None) -> int:
    # Core gap: once a graph runs, Core forwards stdout only line by line. A copy of stdout taken
    # before then shows each streamed word at once.
    sys.stdout = open(os.dup(sys.stdout.fileno()), "w", buffering=1)
    args = parse_args(argv)
    config = Config.load(args.config)
    Transcriber = config.choice("model.id", TRANSCRIBERS)  # noqa: N806 - holds a class
    model_path = args.config.absolute().parent / config.string("model.path")
    read_audio = config.choice("input.type", AUDIO_SOURCES)
    source = config.string("input.source")
    stop = stop_on_signals()
    print(f"model={config.string('model.id')} source={source}")
    start = time.monotonic()

    language = config.string("inference.language")
    languages = model_languages(Transcriber, config)
    task = config.choice("inference.task", TASKS)
    transcriber = Transcriber(model_path, language, languages, task)
    # The blocks end when stop is set, so a model waiting for audio ends too.
    blocks = read_audio(source, stop)
    steps = transcriber.transcribe(blocks)
    printed = ""
    for text in steps:
        # Print only the words this step adds, so the text streams onto one line.
        print(text[len(printed) :], end="", flush=True)
        printed = text
        if stop.is_set():
            break
    steps.close()  # Closes the run.
    blocks.close()  # Stops recording.
    print()
    outcome = "stopped after" if stop.is_set() else "transcribed in"
    print(f"{outcome} {time.monotonic() - start:.1f} s", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:  # noqa: BLE001 - report the cause in one line, not a traceback
        print(f"[ERR] {error}", file=sys.stderr)
        sys.exit(1)
