"""Nemotron ASR Streaming's encoder calls: 560 ms chunks of audio, each with the encoder state of
the chunks before it, which main.py feeds back from the encoder's outputs."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from utils.speech_encoder import EncoderCall, Frontend, encoder_ports, log_mel


class NemotronEncoderInputs:
    """The inputs of each encoder call other than the states main.py feeds back."""

    def __init__(self, runtime: dict, processor: dict, frontend: Frontend, language: str) -> None:
        self.runtime, self.frontend = runtime, frontend
        self.ports = encoder_ports(runtime)
        self.language_index = language_index(processor["prompt_dictionary"], language)

    def audio_window(self, index: int) -> tuple[int, int]:
        """The first sample and the sample count that call `index` reads.

        The first call reads up to the last sample its last frame touches. A later call starts half
        a transform before its first frame and reads its frames' hops plus one window.
        """
        runtime, frontend = self.runtime, self.frontend
        if index == 0:
            return 0, (
                runtime["first_mel_frames"] - 1
            ) * frontend.hop_length + frontend.win_length // 2
        first_frame = runtime["first_mel_frames"] + (index - 1) * runtime["mel_frames"]
        start = first_frame * frontend.hop_length - frontend.n_fft // 2
        return start, runtime["mel_frames"] * frontend.hop_length + frontend.win_length

    def prepare_calls(self, audio: np.ndarray) -> Iterator[EncoderCall]:
        """One EncoderCall per chunk of `audio`, 16 kHz mono float32, until the audio ends."""
        runtime = self.runtime
        mask, bias, feature_state = (
            runtime["subsampling_mask"],
            runtime["attention_bias"],
            runtime["feature_state"],
        )
        shapes = self.ports.input_shapes
        state_padding = (
            feature_state["left_padding"],
            feature_state["width"] - feature_state["left_padding"] - runtime["mel_bins"],
        )
        language = np.zeros(shapes[runtime["language"]["input"]], np.float32)
        language.reshape(-1)[self.language_index] = 1
        last_frame = np.zeros(runtime["mel_bins"], np.float32)
        index = 0
        while True:
            first = index == 0
            start, size = self.audio_window(index)
            if start >= len(audio):
                return
            available = min(size, len(audio) - start)
            samples = np.pad(audio[start : start + size], (0, size - available))
            frame_count = runtime["first_mel_frames"] if first else runtime["mel_frames"]
            features = log_mel(samples, self.frontend, center=first)[:frame_count]
            # Every call takes mel_frames frames, so the shorter first chunk starts with zeros.
            features = np.pad(features, ((runtime["mel_frames"] - frame_count, 0), (0, 0)))
            mask_rows = np.ones(shapes[mask["input"]], np.float32)
            if first:
                mask_rows.reshape(-1)[mask["first_chunk_zero_rows"]] = 0
            # The key slots no earlier chunk has filled come first and are masked.
            empty_slots = runtime["history_frames"] - min(
                index * runtime["chunk_frames"], runtime["history_frames"]
            )
            attention = np.zeros((runtime["chunk_frames"], bias["width"]), np.float32)
            attention[:, :empty_slots] = bias["masked_score"]
            # The first subsampling convolution continues from the previous chunk's last frame.
            previous = np.pad(last_frame, state_padding)
            yield EncoderCall(
                inputs={
                    runtime["features_input"]: features.reshape(shapes[runtime["features_input"]]),
                    mask["input"]: mask_rows,
                    bias["input"]: attention.reshape(shapes[bias["input"]]),
                    feature_state["input"]: previous.reshape(shapes[feature_state["input"]]),
                    runtime["language"]["input"]: language,
                },
                new_rows=slice(0, runtime["chunk_frames"]),
            )
            last_frame = features[-1]
            index += 1
            if available < size:
                return


def language_index(prompts: dict[str, int], language: str) -> int:
    """Where `language`, such as en-US or auto, sits in the encoder's one-hot language input."""
    if language not in prompts:
        raise ValueError(
            f"inference.language: unknown value {language!r} for nemotron "
            f"(expected auto or a locale such as en-US; processor_config.json lists them)"
        )
    return prompts[language]
