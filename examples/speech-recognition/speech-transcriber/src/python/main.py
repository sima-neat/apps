"""Transcribe a 16 kHz mono WAV file with Parakeet, Nemotron, or Whisper and stream the text as
each step decodes it.

Each model's class in utils/ holds its whole Neat flow, because each model splits the audio,
carries state, and decodes in its own way.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import wave
from pathlib import Path

import numpy as np

# The helpers the examples share live in <apps root>/support/python.
for apps_root in Path(__file__).resolve().parents:
    if (apps_root / "support" / "python" / "sima_examples").is_dir():
        sys.path.insert(0, str(apps_root / "support" / "python"))
        break
else:
    raise SystemExit("support/python not found above this example; reinstall the Apps package")

from sima_examples.config import Config
from sima_examples.stop_signals import stop_on_signals
from utils.nemotron import Nemotron_3_5_AsrStreaming_0_6b
from utils.parakeet import ParakeetTdt_0_6b_v3
from utils.whisper import Whisper

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "common" / "config.yaml"
SAMPLE_RATE = 16000
# The class of each model.id value.
TRANSCRIBERS = {
    "parakeet": ParakeetTdt_0_6b_v3,
    "nemotron": Nemotron_3_5_AsrStreaming_0_6b,
    "whisper": Whisper,
}


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser.parse_args(argv)


def read_wav(path: Path) -> np.ndarray:
    """The samples of a 16 kHz mono 16-bit PCM WAV file, as float32 from -1 to 1."""
    try:
        with wave.open(str(path)) as file:
            layout = (file.getframerate(), file.getnchannels(), file.getsampwidth())
            pcm = np.frombuffer(file.readframes(file.getnframes()), "<i2")
    except wave.Error:  # Not a WAV file, or not PCM.
        layout = None
    if layout != (SAMPLE_RATE, 1, 2):
        raise ValueError(f"input.source: {path} must be a 16 kHz mono 16-bit PCM WAV file")
    return pcm.astype(np.float32) / 32768


def main(argv: list[str] | None = None) -> int:
    # Core gap: once a graph runs, Core forwards stdout only line by line. A copy of stdout taken
    # before then shows each streamed word at once.
    sys.stdout = open(os.dup(sys.stdout.fileno()), "w", buffering=1)
    args = parse_args(argv)
    config = Config.load(args.config)
    Transcriber = config.choice("model.id", TRANSCRIBERS)  # noqa: N806 - holds a class
    model_path = args.config.absolute().parent / config.string("model.path")
    source = Path(config.string("input.source"))
    audio = read_wav(source)
    stop = stop_on_signals()
    print(
        f"model={config.string('model.id')} source={source} audio={len(audio) / SAMPLE_RATE:.1f} s"
    )
    start = time.monotonic()

    transcriber = Transcriber(model_path, config.string("inference.language"))
    steps = transcriber.transcribe(audio)
    printed = ""
    for text in steps:
        # Print only the words this step adds, so the text streams onto one line.
        print(text[len(printed) :], end="", flush=True)
        printed = text
        if stop.is_set():
            break
    steps.close()  # Closes the run.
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
