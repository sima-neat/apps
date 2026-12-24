"""Transcribe a 16 kHz mono WAV file with Whisper or Cohere Transcribe, and stream the text.

Each model's class in utils/ holds its whole Neat flow, because each model splits the audio, runs,
and decodes in its own way.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

# The helpers the examples share live in <apps root>/support/python.
for apps_root in Path(__file__).resolve().parents:
    if (apps_root / "support" / "python" / "sima_examples").is_dir():
        sys.path.insert(0, str(apps_root / "support" / "python"))
        break
else:
    raise SystemExit("support/python not found above this example; reinstall the Apps package")

from sima_examples.config import Config, lookup
from sima_examples.labels import load_labels
from sima_examples.stop_signals import stop_on_signals
from sima_examples.wav import read_wav
from utils.cohere import CohereTranscribe_2_0_Nano
from utils.whisper import Whisper

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "common" / "config.yaml"
# Each model's language-label file, which its class names.
LABELS_DIR = apps_root / "support" / "labels"
# The class of each model.id value.
TRANSCRIBERS = {"whisper": Whisper, "cohere": CohereTranscribe_2_0_Nano}


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser.parse_args(argv)


def model_id(config: Config) -> str:
    """Configs written when Whisper was the only model have no model.id."""
    try:
        return config.string("model.id")
    except ValueError as error:
        if str(error) != f"{config.path} is missing model.id":
            raise
        return "whisper"


def model_language(Transcriber: type, config: Config) -> str:  # noqa: N803 - a class
    """inference.language, after checking that it is a label of the model's language-label file."""
    language = config.string("inference.language")
    if language not in load_labels(LABELS_DIR / Transcriber.LANGUAGES):
        raise ValueError(
            f"inference.language: unknown value '{language}' for {model_id(config)} "
            f"(expected a label from support/labels/{Transcriber.LANGUAGES})"
        )
    return language


def main(argv: list[str] | None = None) -> int:
    # Core gap: once a model runs, Core forwards stdout only line by line. A copy of stdout taken
    # before then shows each streamed word at once.
    sys.stdout = open(os.dup(sys.stdout.fileno()), "w", buffering=1)
    args = parse_args(argv)
    config = Config.load(args.config)
    Transcriber = lookup("model.id", model_id(config), TRANSCRIBERS)  # noqa: N806
    model_path = args.config.absolute().parent / config.string("model.path")
    source = config.string("input.source")
    language = model_language(Transcriber, config)
    task = config.choice("inference.task", Transcriber.TASKS)
    stop = stop_on_signals()
    print(f"model={model_path.name} source={source}")
    start = time.monotonic()

    audio = read_wav(Path(source))
    transcriber = Transcriber(model_path, language, task)
    steps = transcriber.transcribe(audio)
    try:
        printed = ""
        for text in steps:
            # Print only the words this step adds, so the text streams onto one line.
            print(text[len(printed) :], end="", flush=True)
            printed = text
            if stop.is_set():
                break
    finally:
        steps.close()  # Cancels Whisper's request, or closes Cohere's run.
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
