"""Parakeet TDT 0.6B v3: the encoder MPK on the MLA reads a 14 s window every 2 s, 10 s before
the new audio and 2 s after it, and keeps no state between windows. A greedy token-and-duration
(TDT) decoder turns each window's new rows into text on the CPU.

Every size comes from runtime_config.json, processor_config.json, and frontend.npz, which sit
beside the encoder MPK.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyneat

from utils.audio_source import ReceivedAudio

ENCODER_TIMEOUT_MS = 60000
# Added to the mel energies before the logarithm, as the upstream feature extractor does.
LOG_GUARD = np.float32(2**-24)
# Added to the standard deviation, as the upstream feature extractor does.
NORMALIZATION_EPSILON = np.float32(1e-5)
# ONNX Runtime threads of one predictor or joiner call; both run once per token or row.
CPU_THREADS = 2


@dataclass(frozen=True)
class Frontend:
    """The log-mel settings of processor_config.json with the arrays of frontend.npz."""

    n_fft: int
    hop_length: int
    win_length: int
    preemphasis: float
    mel_filters: np.ndarray
    window: np.ndarray


@dataclass(frozen=True)
class EncoderCall:
    """The float32 inputs of one encoder call, by name, and the rows of `encoded` it adds."""

    inputs: dict[str, np.ndarray]
    new_rows: slice


class ParakeetTdt_0_6b_v3:  # noqa: N801 - named for the model
    """Transcribes a recording window by window. Parakeet detects the language itself."""

    # No language-label file: Parakeet reads no language.
    LANGUAGES = None

    def __init__(
        self, model_path: Path, language: str, languages: list[str], task: pyneat.ASRTask
    ) -> None:
        if task != pyneat.ASRTask.Transcribe:
            raise ValueError("inference.task: parakeet only transcribes; use whisper to translate")
        package = model_path.parent
        self.runtime = json.loads((package / "runtime_config.json").read_text(encoding="utf-8"))
        processor = json.loads((package / "processor_config.json").read_text(encoding="utf-8"))
        self.frontend = read_frontend(package, processor["feature_extractor"])
        self.decoder = TdtGreedyDecoder.from_package(package, self.runtime)
        self.model = pyneat.Model(str(model_path), model_options())

    def transcribe(self, blocks: Iterable[np.ndarray]) -> Iterator[str]:
        """Yield the text so far after each window of the audio `blocks` hold."""
        runtime = self.runtime
        input_names = [port["name"] for port in runtime["inputs"]]
        output_names = [port["name"] for port in runtime["outputs"]]
        graph = pyneat.Graph("parakeet_encoder")
        graph.add(pyneat.nodes.input("features", encoder_input_options()))
        graph.add(self.model.inference())
        graph.add(pyneat.nodes.output("encoded"))

        run = None
        try:
            for call in encoder_calls(runtime, self.frontend, blocks):
                # One tensor list in the MPK's input order; the run returns the outputs in its
                # order.
                tensors = [bf16_tensor(call.inputs[name]) for name in input_names]
                run = run or graph.build(tensors, run_options())
                outputs = dict(zip(output_names, run.run(tensors, ENCODER_TIMEOUT_MS), strict=True))
                # to_numpy reads the encoder's BF16 rows as float32, (1, rows, size).
                encoded = outputs[output_names[0]].to_numpy()
                yield self.decoder.decode_rows(encoded[:, call.new_rows])
        finally:
            if run is not None:
                run.close()


def window_bounds(runtime: dict, index: int, total_samples: int) -> tuple[int, int, int]:
    """The first sample, the first new sample, and the end of window `index`."""
    rate = runtime["sample_rate"]
    target = index * runtime["chunk_seconds"] * rate
    start = max(0, target - runtime["left_seconds"] * rate)
    end = min(total_samples, target + (runtime["chunk_seconds"] + runtime["right_seconds"]) * rate)
    return start, target, end


def encoder_calls(
    runtime: dict, frontend: Frontend, blocks: Iterable[np.ndarray]
) -> Iterator[EncoderCall]:
    """One EncoderCall per window of the audio `blocks` hold, each as soon as its audio and the
    audio after it have arrived."""
    samples_per_row = runtime["hop_length"] * runtime["subsampling_factor"]
    chunk_samples = runtime["chunk_seconds"] * runtime["sample_rate"]
    audio = ReceivedAudio(blocks)
    index = 0
    while True:
        received = audio.read_until(window_bounds(runtime, index, math.inf)[2])
        start, target, end = window_bounds(runtime, index, received)
        if target >= received:
            return
        # A short last window still needs two frames to normalize.
        window = np.pad(
            audio.samples(start, end), (0, max(0, 2 * runtime["hop_length"] - (end - start)))
        )
        features = normalized(log_mel(window, frontend))
        first = (target - start) // samples_per_row
        # Rows past the window's last feature frame are padding the encoder leaves undefined.
        valid_rows = math.ceil(len(features) / runtime["subsampling_factor"])
        rows = min(chunk_samples // samples_per_row, valid_rows - first)
        yield EncoderCall(encoder_inputs(runtime, features), slice(first, first + rows))
        index += 1
        audio.drop_before(window_bounds(runtime, index, received)[0])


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
    with np.load(package / "frontend.npz") as arrays:
        return Frontend(
            n_fft=settings["n_fft"],
            hop_length=settings["hop_length"],
            win_length=settings["win_length"],
            preemphasis=settings["preemphasis"],
            mel_filters=arrays["mel_filters"],
            window=arrays["window"],
        )


def model_options() -> pyneat.ModelOptions:
    """The encoder's MLA stage only: the application converts its BF16 inputs and outputs."""
    terminal = pyneat.InferenceTerminalPolicy()
    terminal.mla_only = True
    options = pyneat.ModelOptions()
    options.inference_terminal = terminal
    return options


def encoder_input_options() -> pyneat.InputOptions:
    options = pyneat.InputOptions()
    options.payload_type = pyneat.PayloadType.Tensor
    options.format = pyneat.Format.BF16
    return options


def run_options() -> pyneat.RunOptions:
    options = pyneat.RunOptions()
    options.output_memory = pyneat.OutputMemory.ZeroCopy
    # Skip the warm-up pass, which would run the first encoder call twice.
    options.startup_preflight = False
    return options


def bf16_tensor(values: np.ndarray) -> pyneat.Tensor:
    # Core gap: Tensor.from_numpy cannot convert float32 to BFloat16.
    tensor = pyneat.Tensor.from_numpy(bf16_bits(values))
    tensor.dtype = pyneat.TensorDType.BFloat16
    return tensor


def bf16_bits(values: np.ndarray) -> np.ndarray:
    """Float32 values rounded to the nearest BF16, as the uint16 bits the encoder reads."""
    bits = np.ascontiguousarray(values, dtype=np.float32).view(np.uint32)
    return ((bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def log_mel(audio: np.ndarray, frontend: Frontend) -> np.ndarray:
    """Log-mel features of one audio window, (frames, mel bins), one frame per hop. The window
    gets half a transform of zeros on each side."""
    audio = np.asarray(audio, dtype=np.float32)
    emphasized = np.concatenate(
        (audio[:1], audio[1:] - np.float32(frontend.preemphasis) * audio[:-1])
    )
    emphasized = np.pad(emphasized, frontend.n_fft // 2)
    frames = np.lib.stride_tricks.sliding_window_view(emphasized, frontend.n_fft)
    window = np.pad(frontend.window, (frontend.n_fft - frontend.win_length) // 2)
    power = np.abs(np.fft.rfft(frames[:: frontend.hop_length] * window, axis=-1)) ** 2
    features = np.log(power @ frontend.mel_filters.T + LOG_GUARD).astype(np.float32)
    return features[: len(audio) // frontend.hop_length]


def normalized(features: np.ndarray) -> np.ndarray:
    """Each mel bin scaled to zero mean and unit deviation over the window's frames."""
    mean = features.mean(axis=0, keepdims=True)
    std = features.std(axis=0, ddof=1, keepdims=True)
    return ((features - mean) / (std + NORMALIZATION_EPSILON)).astype(np.float32)


def cpu_session(path: Path) -> Any:
    # Imported here, so the Whisper route runs without ONNX Runtime.
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = CPU_THREADS
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


class TdtGreedyDecoder:
    """Greedy token-and-duration decoding of one recording. The joiner picks a token and how many
    rows to advance, 0 to 4, and an advance past the last row carries into the next call."""

    def __init__(self, predictor: Any, joiner: Any, tokenizer: Any, runtime: dict) -> None:
        self.predictor, self.joiner, self.tokenizer = predictor, joiner, tokenizer
        self.blank_token_id = runtime["blank_token_id"]
        self.max_symbols_per_step = runtime["max_symbols_per_step"]
        self.hidden = np.zeros(runtime["predictor_state_shape"], np.float32)
        self.cell = self.hidden.copy()
        self.tokens: list[int] = []
        self.skip_rows = 0
        self.predict(self.blank_token_id)

    @classmethod
    def from_package(cls, package: Path, runtime: dict) -> TdtGreedyDecoder:
        """The decoder with the predictor, joiner, and tokenizer of the package folder."""
        from tokenizers import Tokenizer

        return cls(
            cpu_session(package / "predictor_cpu_int8.onnx"),
            cpu_session(package / "joiner_cpu_int8.onnx"),
            Tokenizer.from_file(str(package / "tokenizer.json")),
            runtime,
        )

    def predict(self, token: int) -> None:
        self.prediction, self.hidden, self.cell = self.predictor.run(
            None, {"token": np.array([[token]], np.int64), "hidden": self.hidden, "cell": self.cell}
        )

    def decode_rows(self, encoded: np.ndarray) -> str:
        """Decode (1, rows, size) encoder rows and return the text so far."""
        row = self.skip_rows
        while row < encoded.shape[1]:
            advance = 1
            for _ in range(self.max_symbols_per_step):
                token_logits, duration_logits = self.joiner.run(
                    None,
                    {
                        "encoder_frame": encoded[:, row : row + 1],
                        "predictor_output": self.prediction,
                    },
                )
                token, duration = int(token_logits.argmax()), int(duration_logits.argmax())
                if token != self.blank_token_id:
                    self.tokens.append(token)
                    self.predict(token)
                if duration or token == self.blank_token_id:
                    advance = max(1, duration)
                    break
            row += advance
        self.skip_rows = max(0, row - encoded.shape[1])
        return self.tokenizer.decode(self.tokens, skip_special_tokens=True)
