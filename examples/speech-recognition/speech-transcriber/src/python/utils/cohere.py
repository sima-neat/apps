"""Cohere Transcribe 2.0 Nano: the encoder MPK on the MLA reads one clip of at most 35 s and returns
the keys and values each decoder layer attends to. A greedy decoder step on the CPU then writes the
clip's text one token at a time, prompted with the spoken language.

Every size comes from runtime_config.json, processor_config.json, and frontend.npz, in the model/
folder beside the encoder MPK.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyneat

ENCODER_TIMEOUT_MS = 60000
# Added to the mel energies before the logarithm, as the upstream feature extractor does.
LOG_GUARD = np.float32(2**-24)
# Added to the standard deviation, as the upstream feature extractor does.
NORMALIZATION_EPSILON = np.float32(1e-5)
# The clip split compares the loudness of 100 ms steps, as the upstream feature extractor does.
STEP_SAMPLES = 1600
# The prompt asks for every word as spoken, fillers and repeats included.
TRANSCRIPT_MODE = "verbatim"
# Languages whose clip texts join without a space, as the upstream processor joins them.
UNSPACED_LANGUAGES = {"ja", "zh"}
# ONNX Runtime threads of one decoder step, which runs once per token.
CPU_THREADS = 4


@dataclass(frozen=True)
class Frontend:
    """The clip and log-mel settings of processor_config.json with the arrays of frontend.npz."""

    clip_samples: int
    cut_search_samples: int
    n_fft: int
    hop_length: int
    win_length: int
    preemphasis: float
    mel_filters: np.ndarray
    window: np.ndarray


class CohereTranscribe_2_0_Nano:  # noqa: N801 - named for the model
    """Transcribes a recording clip by clip, in the language the prompt names."""

    # Cohere's language-label file: the languages its prompt names. The example always names one.
    LANGUAGES = "cohere_languages.txt"
    # The only inference.task value: Cohere does not translate.
    TASKS = {"transcribe": "transcribe"}

    def __init__(self, model_path: Path, language: str, task: str) -> None:
        # `task` is always transcribe: main checks it against TASKS.
        package = model_path.parent / "model"
        self.runtime = json.loads((package / "runtime_config.json").read_text(encoding="utf-8"))
        processor = json.loads((package / "processor_config.json").read_text(encoding="utf-8"))
        self.frontend = read_frontend(package, processor["feature_extractor"])
        self.decoder = GreedyDecoder.from_package(
            package, self.runtime, processor["prompt_template"], language
        )
        self.separator = "" if language in UNSPACED_LANGUAGES else " "
        self.model = pyneat.Model(str(model_path))

    def transcribe(self, audio: np.ndarray) -> Iterator[str]:
        """Yield the text so far after each clip of the audio."""
        runtime = self.runtime
        input_names = [port["name"] for port in runtime["inputs"]]
        output_shape = runtime["outputs"][0]["shape"]
        texts = []
        runner = None
        try:
            for start, end in clip_bounds(audio, self.frontend):
                # A recording shorter than two hops still needs two frames to normalize.
                clip = np.pad(
                    audio[start:end],
                    (0, max(0, 2 * self.frontend.hop_length - (end - start))),
                )
                features = normalized(log_mel(clip, self.frontend))
                # One float32 array per MPK input, in its input order; the MPK casts them to BF16.
                arrays = encoder_inputs(runtime, features)
                inputs = [arrays[name] for name in input_names]
                runner = runner or self.model.build(inputs)
                outputs = runner.run(inputs, ENCODER_TIMEOUT_MS)
                # A copy, so no array keeps the output buffer from a later call.
                cross_states = outputs[0].to_numpy(copy=True).reshape(output_shape)
                valid_rows = math.ceil(len(features) / runtime["subsampling_factor"])
                text = self.decoder.decode(cross_states, valid_rows)
                if text:
                    texts.append(text)
                yield self.separator.join(texts)
        finally:
            if runner is not None:
                runner.close()


def clip_bounds(audio: np.ndarray, frontend: Frontend) -> list[tuple[int, int]]:
    """Where the upstream feature extractor cuts a recording: whole when it fits one clip,
    otherwise each clip ends where the quietest 100 ms step of its last 5 s starts. The clips
    follow one another without a gap or an overlap."""
    bounds, start = [], 0
    while start + frontend.clip_samples < len(audio):
        clip_end = start + frontend.clip_samples
        search_start = clip_end - frontend.cut_search_samples
        steps = range(search_start, clip_end - STEP_SAMPLES, STEP_SAMPLES)
        levels = [np.sqrt(np.mean(np.square(audio[at : at + STEP_SAMPLES]))) for at in steps]
        # argmin keeps the first of equally quiet steps, as the upstream loop does.
        cut = steps[int(np.argmin(levels))]
        bounds.append((start, cut))
        start = cut
    bounds.append((start, len(audio)))
    return bounds


def encoder_inputs(runtime: dict, features: np.ndarray) -> dict[str, np.ndarray]:
    """The features padded to the encoder's length, and the masks and bias that mark the
    padding."""
    shapes = {port["name"]: port["shape"] for port in runtime["inputs"]}
    valid = min(runtime["mel_frames"], len(features))
    padded = np.zeros(shapes["features"], np.float32)
    padded[0, :valid, :, 0] = features[:valid]
    masks = np.zeros(shapes["padding_masks"], np.float32)
    for segment in runtime["padding_mask_segments"]:
        rows = min(math.ceil(valid / segment["stride"]), segment["frames"])
        masks[:, segment["offset"] : segment["offset"] + rows] = 1
    bias = np.zeros(shapes["attention_bias"], np.float32)
    masked_from = math.ceil(valid / runtime["subsampling_factor"])
    bias[:, :, masked_from:] = runtime["masked_attention_bias"]
    return {"features": padded, "padding_masks": masks, "attention_bias": bias}


def read_frontend(package: Path, settings: dict) -> Frontend:
    rate = settings["sampling_rate"]
    with np.load(package / "frontend.npz") as arrays:
        return Frontend(
            clip_samples=round(settings["max_audio_clip_s"] * rate),
            cut_search_samples=round(settings["overlap_chunk_second"] * rate),
            n_fft=settings["n_fft"],
            hop_length=settings["hop_length"],
            win_length=settings["win_length"],
            preemphasis=settings["preemphasis"],
            mel_filters=arrays["mel_filters"],
            window=arrays["window"],
        )


def log_mel(audio: np.ndarray, frontend: Frontend) -> np.ndarray:
    """Log-mel features of one clip, (frames, mel bins), one frame per hop. The clip gets half a
    transform of zeros on each side."""
    # SciPy's transform keeps float32, as the reference implementation's does: NumPy's rounds
    # differently, and the features then no longer equal the reference's. Imported here, so the
    # Whisper route runs without SciPy.
    from scipy.fft import rfft

    audio = np.asarray(audio, dtype=np.float32)
    emphasized = np.concatenate(
        (audio[:1], audio[1:] - np.float32(frontend.preemphasis) * audio[:-1])
    )
    emphasized = np.pad(emphasized, frontend.n_fft // 2)
    frames = np.lib.stride_tricks.sliding_window_view(emphasized, frontend.n_fft)
    window = np.pad(frontend.window, (frontend.n_fft - frontend.win_length) // 2)
    spectrum = rfft(frames[:: frontend.hop_length] * window, axis=-1)
    power = spectrum.real**2 + spectrum.imag**2
    features = np.log(power @ frontend.mel_filters.T + LOG_GUARD).astype(np.float32)
    return features[: len(audio) // frontend.hop_length]


def normalized(features: np.ndarray) -> np.ndarray:
    """Each mel bin scaled to zero mean and unit deviation over the clip's frames."""
    mean = features.mean(axis=0, keepdims=True)
    std = features.std(axis=0, ddof=1, keepdims=True)
    return ((features - mean) / (std + NORMALIZATION_EPSILON)).astype(np.float32)


def prompt_tokens(tokenizer: Any, prompt_template: list[str], language: str) -> list[int]:
    """The decoder prompt for `language`, as processor_config.json's prompt_template gives it."""
    slots = {"language": language, "transcript_mode": TRANSCRIPT_MODE}
    tokens = [tokenizer.token_to_id(piece.format(**slots)) for piece in prompt_template]
    if None in tokens:
        raise ValueError(f"inference.language: the model package has no prompt for '{language}'")
    return tokens


def cross_attention_inputs(
    runtime: dict, cross_states: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The encoder's (1, rows, size) output split into each decoder layer's cross-attention keys,
    (layer, head, head size, row), and values, (layer, head, row, head size)."""
    layers, heads, head_size, rows = runtime["cross_keys_shape"]
    per_layer = cross_states[0].reshape(rows, layers, 2, heads, head_size)
    keys = np.ascontiguousarray(per_layer[:, :, 0].transpose(1, 2, 3, 0))
    values = np.ascontiguousarray(per_layer[:, :, 1].transpose(1, 2, 0, 3))
    return keys, values


class GreedyDecoder:
    """Greedy decoding of one clip. Each decoder step reads one token and the keys and values of
    the tokens before it: first the prompt, then the likeliest token after each step, until the
    end token or the decoder's longest sequence."""

    def __init__(self, step: Any, tokenizer: Any, runtime: dict, prompt: list[int]) -> None:
        self.step = step
        self.tokenizer = tokenizer
        self.runtime = runtime
        self.prompt = prompt

    @classmethod
    def from_package(
        cls, package: Path, runtime: dict, prompt_template: list[str], language: str
    ) -> GreedyDecoder:
        """The decoder with the step and tokenizer of the package folder, prompted for
        `language`."""
        # Imported here, so the Whisper route runs without ONNX Runtime or the tokenizer library.
        import onnxruntime as ort
        from tokenizers import Tokenizer

        options = ort.SessionOptions()
        options.intra_op_num_threads = CPU_THREADS
        options.inter_op_num_threads = 1
        step = ort.InferenceSession(
            str(package / "decoder_cpu_int8.onnx"),
            options,
            providers=["CPUExecutionProvider"],
        )
        tokenizer = Tokenizer.from_file(str(package / "tokenizer.json"))
        return cls(
            step,
            tokenizer,
            runtime,
            prompt_tokens(tokenizer, prompt_template, language),
        )

    def decode(self, cross_states: np.ndarray, valid_rows: int) -> str:
        """The text of one clip, from the encoder's output and its count of rows that hold
        audio."""
        runtime = self.runtime
        masked = np.float32(runtime["masked_attention_bias"])
        keys = np.zeros(runtime["key_cache_shape"], np.float32)
        values = np.zeros(runtime["value_cache_shape"], np.float32)
        max_tokens = keys.shape[3]
        self_bias = np.full([1, 1, max_tokens], masked, np.float32)
        cross_keys, cross_values = cross_attention_inputs(runtime, cross_states)
        cross_bias = np.zeros([1, 1, cross_states.shape[1]], np.float32)
        cross_bias[..., valid_rows:] = masked
        tokens = list(self.prompt)
        # The sequence, prompt included, holds at most max_tokens tokens, as upstream's generate.
        for position in range(max_tokens - 1):
            logits, next_keys, next_values = self.step.run(
                None,
                {
                    "token": np.array([[tokens[position]]], np.int64),
                    "position": np.array([position], np.int64),
                    "past_keys": keys,
                    "past_values": values,
                    "self_bias": self_bias,
                    "cross_keys": cross_keys,
                    "cross_values": cross_values,
                    "cross_bias": cross_bias,
                },
            )
            keys[..., position] = next_keys[..., 0]
            values[:, :, position] = next_values[:, :, 0]
            self_bias[..., position] = 0
            if position + 1 < len(tokens):
                continue  # The step read a prompt token, and the next one is known.
            token = int(logits[0].argmax())
            if token == runtime["eos_token_id"]:
                break
            tokens.append(token)
        return self.tokenizer.decode(tokens[len(self.prompt) :], skip_special_tokens=True).strip()
