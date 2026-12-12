"""Whisper's clips: the audio in clips of at most 30 s, each cut at a quiet moment, without the
clips that hold no speech."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
from sima_examples.wav import SAMPLE_RATE

CLIP_SAMPLES = 30 * SAMPLE_RATE
# A clip is cut in its last 5 s, so long audio needs few cuts.
CUT_SEARCH_SAMPLES = 5 * SAMPLE_RATE
# The loudness is measured in steps of 100 ms.
STEP_SAMPLES = SAMPLE_RATE // 10
# The RMS level below which a step counts as quiet.
QUIET_LEVEL = 0.005


def step_levels(audio: np.ndarray) -> np.ndarray:
    """The RMS level of each 100 ms step of the audio, the last step possibly shorter."""
    steps = range(0, len(audio), STEP_SAMPLES)
    return np.array([np.sqrt(np.mean(np.square(audio[i : i + STEP_SAMPLES]))) for i in steps])


def speech_clips(audio: np.ndarray) -> Iterator[np.ndarray]:
    """The audio in clips of at most 30 s, each cut at the end of the quietest 100 ms step of its
    last 5 s, leaving out the clips without speech."""
    # Core gap: ASRModel transcribes only the first 30 s of a request's audio.
    clip_start = 0
    while clip_start < len(audio):
        clip_end = len(audio)
        if clip_end - clip_start > CLIP_SAMPLES:
            search_start = clip_start + CLIP_SAMPLES - CUT_SEARCH_SAMPLES
            levels = step_levels(audio[search_start : clip_start + CLIP_SAMPLES])
            clip_end = search_start + (int(np.argmin(levels)) + 1) * STEP_SAMPLES
        clip = audio[clip_start:clip_end]
        # Whisper writes text such as "you" for silence.
        if step_levels(clip).max() >= QUIET_LEVEL:
            yield clip
        clip_start = clip_end
