"""Whisper (SiMa.ai's small or large-v3-turbo a16w8 model folder): pyneat.genai.ASRModel
transcribes the audio in clips of at most 30 s."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pyneat

SAMPLE_RATE = 16000
CLIP_SECONDS = 30


class Whisper:
    """Transcribes a recording clip by clip, printing the text as Whisper streams it."""

    def __init__(self, model_path: Path, language: str) -> None:
        self.language = language_code(language)
        self.model = pyneat.genai.ASRModel(str(model_path))

    def transcribe(self, audio: np.ndarray) -> Iterator[str]:
        """Yield the text so far after each piece Whisper streams and after each clip, so the
        caller can stop between them even when a clip holds no speech."""
        earlier_clips = ""
        # Core gap: ASRModel transcribes only the first 30 s of a request's audio.
        for clip in split_into_clips(audio):
            request = pyneat.GenerationRequest()
            request.audio = audio_tensor(clip)
            request.language = self.language
            clip_text = ""
            # Closing this generator drops the stream, which cancels the request.
            for piece in self.model.stream(request):
                clip_text += piece.text
                yield f"{earlier_clips} {clip_text.strip()}".strip()
            earlier_clips = f"{earlier_clips} {clip_text.strip()}".strip()
            yield earlier_clips


def audio_tensor(clip: np.ndarray) -> pyneat.Tensor:
    tensor = pyneat.Tensor.from_numpy(clip)
    # Core gap: a new AudioSpec has a sample rate and channel count of 0.
    spec = pyneat.AudioSpec()
    spec.sample_rate = SAMPLE_RATE
    spec.channels = 1
    spec.interleaved = True
    tensor.semantic.audio = spec
    return tensor


def split_into_clips(audio: np.ndarray, clip_seconds: int = CLIP_SECONDS) -> list[np.ndarray]:
    """`audio` in consecutive clips of at most `clip_seconds`. A word across a clip edge may be
    lost."""
    clip_samples = clip_seconds * SAMPLE_RATE
    return [audio[start : start + clip_samples] for start in range(0, len(audio), clip_samples)]


def language_code(language: str) -> str:
    """The language part of a locale, as Whisper takes it: en-US becomes en, auto stays auto."""
    return language.split("-", 1)[0].lower()
