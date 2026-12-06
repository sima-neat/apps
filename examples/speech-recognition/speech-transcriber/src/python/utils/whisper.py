"""Host work for Whisper, which hears at most 30 s of audio per request."""

from __future__ import annotations

import numpy as np

from utils.speech_encoder import SAMPLE_RATE

CLIP_SECONDS = 30


def split_into_clips(audio: np.ndarray, clip_seconds: int = CLIP_SECONDS) -> list[np.ndarray]:
    """`audio` in consecutive clips of at most `clip_seconds`. A word across a clip edge may be
    lost."""
    clip_samples = clip_seconds * SAMPLE_RATE
    return [audio[start : start + clip_samples] for start in range(0, len(audio), clip_samples)]


def language_code(language: str) -> str:
    """The language part of a locale, as Whisper takes it: en-US becomes en, auto stays auto."""
    return language.split("-", 1)[0].lower()
