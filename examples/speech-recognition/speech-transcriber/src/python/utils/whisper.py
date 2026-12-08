"""Whisper (SiMa.ai's small or large-v3-turbo a16w8 model folder): pyneat.genai.ASRModel
transcribes the audio, or translates it into English, in clips of at most 30 s that end at
pauses."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np
import pyneat

from utils.audio_source import SAMPLE_RATE

CLIP_SAMPLES = 30 * SAMPLE_RATE
# A clip ends at the first pause after this much audio, so most clips hold whole sentences.
MIN_CLIP_SAMPLES = 5 * SAMPLE_RATE
PAUSE_SAMPLES = SAMPLE_RATE * 3 // 10
# The RMS level below which a block counts as quiet.
QUIET_LEVEL = 0.005


class Whisper:
    """Transcribes or translates the audio clip by clip, printing the text as Whisper streams it."""

    def __init__(
        self, model_path: Path, language: str, languages: list[str], task: pyneat.ASRTask
    ) -> None:
        self.language = language_code(language)
        self.task = task
        self.model = pyneat.genai.ASRModel(str(model_path))

    def transcribe(self, blocks: Iterable[np.ndarray]) -> Iterator[str]:
        """Yield the text so far after each piece Whisper streams."""
        earlier_clips = ""
        for clip in speech_clips(blocks):
            request = pyneat.GenerationRequest()
            request.audio = audio_tensor(clip)
            request.language = self.language
            request.asr_task = self.task
            clip_text = ""
            # Closing this generator drops the stream, which cancels the request.
            for piece in self.model.stream(request):
                clip_text += piece.text
                yield f"{earlier_clips} {clip_text.strip()}".strip()
            earlier_clips = f"{earlier_clips} {clip_text.strip()}".strip()


def speech_clips(blocks: Iterable[np.ndarray]) -> Iterator[np.ndarray]:
    """The audio in clips that end at the first pause after 5 s, or at 30 s, leaving out the clips
    without speech."""
    # Core gap: ASRModel transcribes only the first 30 s of a request's audio.
    clip = np.empty(0, np.float32)
    quiet_samples = 0
    heard = False
    for block in blocks:
        clip = np.concatenate([clip, block])
        loud = np.sqrt(np.mean(np.square(block))) >= QUIET_LEVEL
        heard = heard or loud
        quiet_samples = 0 if loud else quiet_samples + len(block)
        paused = len(clip) >= MIN_CLIP_SAMPLES and quiet_samples >= PAUSE_SAMPLES
        if paused or len(clip) >= CLIP_SAMPLES:
            if heard:
                yield clip[:CLIP_SAMPLES]
            clip, quiet_samples, heard = clip[CLIP_SAMPLES:], 0, False
    if heard:
        yield clip


def audio_tensor(clip: np.ndarray) -> pyneat.Tensor:
    tensor = pyneat.Tensor.from_numpy(clip)
    # Core gap: a new AudioSpec has a sample rate and channel count of 0.
    spec = pyneat.AudioSpec()
    spec.sample_rate = SAMPLE_RATE
    spec.channels = 1
    spec.interleaved = True
    tensor.semantic.audio = spec
    return tensor


def language_code(language: str) -> str:
    """The language part of a locale, as Whisper takes it: en-US becomes en, auto stays auto."""
    return language.split("-", 1)[0].lower()
