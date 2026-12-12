"""Transcribe a 16 kHz mono WAV file with Whisper, or translate it into English, and print the text
as Whisper streams it."""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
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
from sima_examples.wav import SAMPLE_RATE, read_wav
from utils.whisper import speech_clips

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "common" / "config.yaml"
# The language codes of Whisper's tokenizer, which a request takes as they are.
LANGUAGES = apps_root / "support" / "labels" / "whisper_languages.txt"
# The ASR task of each inference.task value.
TASKS = {"transcribe": pyneat.ASRTask.Transcribe, "translate": pyneat.ASRTask.Translate}


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser.parse_args(argv)


def whisper_language(config: Config) -> str:
    """inference.language, after checking that it is a label of Whisper's language-label file."""
    language = config.string("inference.language")
    if language not in load_labels(LANGUAGES):
        raise ValueError(
            f"inference.language: unknown value '{language}' for whisper "
            f"(expected a label from support/labels/{LANGUAGES.name})"
        )
    return language


def audio_tensor(clip: np.ndarray) -> pyneat.Tensor:
    tensor = pyneat.Tensor.from_numpy(clip)
    # Core gap: a new AudioSpec has a sample rate and channel count of 0.
    spec = pyneat.AudioSpec()
    spec.sample_rate = SAMPLE_RATE
    spec.channels = 1
    spec.interleaved = True
    tensor.semantic.audio = spec
    return tensor


def generation_request(
    clip: np.ndarray, language: str, task: pyneat.ASRTask
) -> pyneat.GenerationRequest:
    request = pyneat.GenerationRequest()
    request.audio = audio_tensor(clip)
    request.language = language
    request.asr_task = task
    return request


def main(argv: list[str] | None = None) -> int:
    # Core gap: once a model runs, Core forwards stdout only line by line. A copy of stdout taken
    # before then shows each streamed word at once.
    sys.stdout = open(os.dup(sys.stdout.fileno()), "w", buffering=1)
    args = parse_args(argv)
    config = Config.load(args.config)
    model_path = args.config.absolute().parent / config.string("model.path")
    source = config.string("input.source")
    language = whisper_language(config)
    task = config.choice("inference.task", TASKS)
    stop = stop_on_signals()
    print(f"model={model_path.name} source={source}")
    start = time.monotonic()

    audio = read_wav(Path(source))
    model = pyneat.genai.ASRModel(str(model_path))
    printed = ""
    for clip in speech_clips(audio):
        earlier, clip_text = printed, ""
        # Leaving this loop drops the stream, which cancels the request.
        for piece in model.stream(generation_request(clip, language, task)):
            clip_text += piece.text
            text = f"{earlier} {clip_text.strip()}".strip()
            # Print only the words this piece adds, so the text streams onto one line.
            print(text[len(printed) :], end="", flush=True)
            printed = text
            if stop.is_set():
                break
        if stop.is_set():
            break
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
