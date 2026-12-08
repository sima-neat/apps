"""Whisper's clips: the audio in clips of at most 30 s that end at pauses, without the clips that
hold no speech."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
from sima_examples.wav import SAMPLE_RATE

CLIP_SAMPLES = 30 * SAMPLE_RATE
# A clip ends at the first pause after this much audio, so most clips hold whole sentences.
MIN_CLIP_SAMPLES = 5 * SAMPLE_RATE
PAUSE_SAMPLES = SAMPLE_RATE * 3 // 10
# The loudness is measured in steps of 100 ms.
STEP_SAMPLES = SAMPLE_RATE // 10
# The RMS level below which a step counts as quiet.
QUIET_LEVEL = 0.005


def speech_clips(audio: np.ndarray) -> Iterator[np.ndarray]:
    """The audio in clips that end at the first pause after 5 s, or at 30 s, leaving out the clips
    without speech."""
    # Core gap: ASRModel transcribes only the first 30 s of a request's audio.
    clip_start = 0
    quiet_samples = 0
    heard = False
    for step_start in range(0, len(audio), STEP_SAMPLES):
        step = audio[step_start : step_start + STEP_SAMPLES]
        step_end = step_start + len(step)
        loud = np.sqrt(np.mean(np.square(step))) >= QUIET_LEVEL
        heard = heard or loud
        quiet_samples = 0 if loud else quiet_samples + len(step)
        clip_samples = step_end - clip_start
        paused = clip_samples >= MIN_CLIP_SAMPLES and quiet_samples >= PAUSE_SAMPLES
        if paused or clip_samples >= CLIP_SAMPLES:
            clip_end = min(step_end, clip_start + CLIP_SAMPLES)
            if heard:
                yield audio[clip_start:clip_end]
            clip_start, quiet_samples, heard = clip_end, 0, False
    if heard:
        yield audio[clip_start:]
