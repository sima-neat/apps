"""Read the 16 kHz mono 16-bit PCM WAV files the speech examples take.

Python only: no C++ example reads audio.
"""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000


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
