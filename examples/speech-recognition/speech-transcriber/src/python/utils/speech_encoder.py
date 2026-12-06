"""What the Nemotron and Parakeet encoder routes share: the encoder's ports, one call's inputs, and
the log-mel frontend.

Every size comes from the package's runtime_config.json, processor_config.json, and frontend.npz,
which sit beside the encoder MPK.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000
# Added to the mel energies before the logarithm, as the upstream feature extractors do.
LOG_GUARD = np.float32(2**-24)


@dataclass(frozen=True)
class EncoderPorts:
    """The encoder's tensors in MPK order, and which output feeds which input on the next call."""

    input_names: list[str]
    input_shapes: dict[str, list[int]]
    output_names: list[str]
    state_input_by_output: dict[str, str]


@dataclass(frozen=True)
class EncoderCall:
    """The float32 inputs of one encoder call, by name, and the rows of `encoded` it adds."""

    inputs: dict[str, np.ndarray]
    new_rows: slice


@dataclass(frozen=True)
class Frontend:
    """The log-mel settings of processor_config.json with the arrays of frontend.npz."""

    n_fft: int
    hop_length: int
    win_length: int
    preemphasis: float
    mel_filters: np.ndarray
    window: np.ndarray


def read_package(package: Path) -> tuple[dict, dict, Frontend]:
    """runtime_config.json, processor_config.json, and the frontend of the package folder."""
    runtime = json.loads((package / "runtime_config.json").read_text(encoding="utf-8"))
    processor = json.loads((package / "processor_config.json").read_text(encoding="utf-8"))
    settings = processor["feature_extractor"]
    with np.load(package / "frontend.npz") as arrays:
        frontend = Frontend(
            n_fft=settings["n_fft"],
            hop_length=settings["hop_length"],
            win_length=settings["win_length"],
            preemphasis=settings["preemphasis"],
            mel_filters=arrays["mel_filters"],
            window=arrays["window"],
        )
    return runtime, processor, frontend


def encoder_ports(runtime: dict) -> EncoderPorts:
    return EncoderPorts(
        input_names=[port["name"] for port in runtime["inputs"]],
        input_shapes={port["name"]: port["shape"] for port in runtime["inputs"]},
        output_names=[port["name"] for port in runtime["outputs"]],
        state_input_by_output=dict(runtime.get("state_feedback", {})),
    )


def log_mel(audio: np.ndarray, frontend: Frontend, *, center: bool) -> np.ndarray:
    """Log-mel features of one audio window, (frames, mel bins), one frame per hop.

    A centered window gets half a transform of zeros on each side and keeps one frame per hop of
    audio. An uncentered window starts half a transform before its first frame.
    """
    audio = np.asarray(audio, dtype=np.float32)
    emphasized = np.concatenate(
        (audio[:1], audio[1:] - np.float32(frontend.preemphasis) * audio[:-1])
    )
    if center:
        emphasized = np.pad(emphasized, frontend.n_fft // 2)
    frames = np.lib.stride_tricks.sliding_window_view(emphasized, frontend.n_fft)
    window = np.pad(frontend.window, (frontend.n_fft - frontend.win_length) // 2)
    power = np.abs(np.fft.rfft(frames[:: frontend.hop_length] * window, axis=-1)) ** 2
    features = np.log(power @ frontend.mel_filters.T + LOG_GUARD).astype(np.float32)
    return features[: len(audio) // frontend.hop_length] if center else features


def bf16_bits(values: np.ndarray) -> np.ndarray:
    """Float32 values rounded to the nearest BF16, as the uint16 bits the encoder reads."""
    bits = np.ascontiguousarray(values, dtype=np.float32).view(np.uint32)
    return ((bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)) >> 16).astype(np.uint16)
