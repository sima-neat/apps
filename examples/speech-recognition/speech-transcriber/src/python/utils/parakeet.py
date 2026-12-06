"""Parakeet TDT's encoder calls: a 14 s window every 2 s, 10 s before the new audio and 2 s after
it. The encoder keeps no state between windows."""

from __future__ import annotations

import math
from collections.abc import Iterator

import numpy as np

from utils.speech_encoder import EncoderCall, Frontend, encoder_ports, log_mel

# Added to the standard deviation, as the upstream feature extractor does.
NORMALIZATION_EPSILON = np.float32(1e-5)


class ParakeetEncoderInputs:
    def __init__(self, runtime: dict, frontend: Frontend) -> None:
        self.runtime, self.frontend = runtime, frontend
        self.ports = encoder_ports(runtime)

    def window_bounds(self, index: int, total_samples: int) -> tuple[int, int, int]:
        """The first sample, the first new sample, and the end of window `index`."""
        runtime, rate = self.runtime, self.runtime["sample_rate"]
        target = index * runtime["chunk_seconds"] * rate
        start = max(0, target - runtime["left_seconds"] * rate)
        end = min(
            total_samples, target + (runtime["chunk_seconds"] + runtime["right_seconds"]) * rate
        )
        return start, target, end

    def encoder_inputs(self, features: np.ndarray) -> dict[str, np.ndarray]:
        """The features padded to the encoder's length, and the masks and bias that mark the
        padding."""
        runtime, shapes = self.runtime, self.ports.input_shapes
        valid = min(runtime["mel_frames"], len(features))
        padded = np.zeros(shapes["features"], np.float32)
        padded[0, :valid, :, 0] = features[:valid]
        masks = np.zeros(shapes["padding_masks"], np.float32)
        for segment in runtime["padding_mask_segments"]:
            rows = min(math.ceil(valid / segment["stride"]), segment["frames"])
            masks[:, segment["offset"] : segment["offset"] + rows] = 1
        bias = np.zeros(shapes["attention_bias"], np.float32)
        bias[:, :, math.ceil(valid / runtime["subsampling_factor"]) :] = runtime[
            "masked_attention_bias"
        ]
        return {"features": padded, "padding_masks": masks, "attention_bias": bias}

    def prepare_calls(self, audio: np.ndarray) -> Iterator[EncoderCall]:
        """One EncoderCall per window of `audio`, 16 kHz mono float32."""
        runtime = self.runtime
        samples_per_row = runtime["hop_length"] * runtime["subsampling_factor"]
        chunk_samples = runtime["chunk_seconds"] * runtime["sample_rate"]
        for index in range(math.ceil(len(audio) / chunk_samples)):
            start, target, end = self.window_bounds(index, len(audio))
            # A short last window still needs two frames to normalize.
            window = np.pad(
                audio[start:end], (0, max(0, 2 * runtime["hop_length"] - (end - start)))
            )
            features = normalized(log_mel(window, self.frontend, center=True))
            first = (target - start) // samples_per_row
            # Rows past the window's last feature frame are padding the encoder leaves undefined.
            valid_rows = math.ceil(len(features) / runtime["subsampling_factor"])
            rows = min(chunk_samples // samples_per_row, valid_rows - first)
            yield EncoderCall(self.encoder_inputs(features), slice(first, first + rows))


def normalized(features: np.ndarray) -> np.ndarray:
    """Each mel bin scaled to zero mean and unit deviation over the window's frames."""
    mean = features.mean(axis=0, keepdims=True)
    std = features.std(axis=0, ddof=1, keepdims=True)
    return ((features - mean) / (std + NORMALIZATION_EPSILON)).astype(np.float32)
