"""Whisper: `pyneat.genai.ASRModel` hears at most 30 s per request, so the audio goes to it in clips
of at most 30 s, each cut at a quiet moment, without the clips that hold no speech. Each request
carries the language and the task, and streams the clip's text in pieces."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pyneat
from sima_examples.wav import SAMPLE_RATE

CLIP_SAMPLES = 30 * SAMPLE_RATE
# A clip is cut in its last 5 s, so long audio needs few cuts.
CUT_SEARCH_SAMPLES = 5 * SAMPLE_RATE
# The loudness is measured in steps of 100 ms.
STEP_SAMPLES = SAMPLE_RATE // 10
# The RMS level below which a step counts as quiet.
QUIET_LEVEL = 0.005


class Whisper:
    """Transcribes a recording clip by clip, or translates it into English."""

    # Whisper's language-label file: the codes of its tokenizer, which a request takes as they are.
    LANGUAGES = "whisper_languages.txt"
    # The ASR task of each inference.task value.
    TASKS = {
        "transcribe": pyneat.ASRTask.Transcribe,
        "translate": pyneat.ASRTask.Translate,
    }

    def __init__(self, model_path: Path, language: str, task: pyneat.ASRTask) -> None:
        self.language, self.task = language, task
        self.model = pyneat.genai.ASRModel(str(model_path))

    def transcribe(self, audio: np.ndarray) -> Iterator[str]:
        """Yield the text so far after each piece Whisper writes."""
        text = ""
        for clip in speech_clips(audio):
            earlier, clip_text = text, ""
            # Leaving this loop drops the stream, which cancels the request.
            for piece in self.model.stream(generation_request(clip, self.language, self.task)):
                clip_text += piece.text
                text = f"{earlier} {clip_text.strip()}".strip()
                yield text


def generation_request(
    clip: np.ndarray, language: str, task: pyneat.ASRTask
) -> pyneat.GenerationRequest:
    request = pyneat.GenerationRequest()
    request.audio = audio_tensor(clip)
    request.language = language
    request.asr_task = task
    return request


def audio_tensor(clip: np.ndarray) -> pyneat.Tensor:
    tensor = pyneat.Tensor.from_numpy(clip)
    # Core gap: a new AudioSpec has a sample rate and channel count of 0.
    spec = pyneat.AudioSpec()
    spec.sample_rate = SAMPLE_RATE
    spec.channels = 1
    spec.interleaved = True
    tensor.semantic.audio = spec
    return tensor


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
