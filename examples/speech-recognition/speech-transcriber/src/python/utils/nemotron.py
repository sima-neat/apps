"""Nemotron 3.5 ASR Streaming 0.6B: the encoder MPK on the MLA reads 560 ms chunks of audio, each
with the encoder state the chunks before it left, and a greedy RNN-T decoder turns each chunk's
rows into text on the CPU.

Every size comes from runtime_config.json, processor_config.json, and frontend.npz, which sit
beside the encoder MPK.
"""

from __future__ import annotations

import json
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
# ONNX Runtime threads of one predictor or joiner call; both run once per token or row.
CPU_THREADS = 2
# Each zero state starts on its own page of the one allocation the zero states share.
STATE_ALIGNMENT_BYTES = 4096


@dataclass(frozen=True)
class Frontend:
    """The log-mel settings of processor_config.json with the arrays of frontend.npz."""

    n_fft: int
    hop_length: int
    win_length: int
    preemphasis: float
    mel_filters: np.ndarray
    window: np.ndarray


class Nemotron_3_5_AsrStreaming_0_6b:  # noqa: N801 - named for the model
    """Transcribes a recording chunk by chunk, feeding the encoder's state outputs back in."""

    # The label file in support/labels/ whose line N is slot N of the encoder's language input.
    LANGUAGES = "nemotron_languages.txt"

    def __init__(
        self, model_path: Path, language: str, languages: list[str], task: pyneat.ASRTask
    ) -> None:
        if task != pyneat.ASRTask.Transcribe:
            raise ValueError("inference.task: nemotron only transcribes; use whisper to translate")
        package = model_path.parent
        self.runtime = json.loads((package / "runtime_config.json").read_text(encoding="utf-8"))
        processor = json.loads((package / "processor_config.json").read_text(encoding="utf-8"))
        self.frontend = read_frontend(package, processor["feature_extractor"])
        self.language_slot = language_slot(
            languages,
            language,
            self.runtime["language"]["prompts"],
            processor["prompt_dictionary"],
        )
        self.decoder = RnntGreedyDecoder.from_package(package, self.runtime)
        self.model = pyneat.Model(str(model_path), model_options())

    def transcribe(self, blocks: Iterable[np.ndarray]) -> Iterator[str]:
        """Yield the text so far after each chunk of the audio `blocks` hold."""
        runtime = self.runtime
        input_names = [port["name"] for port in runtime["inputs"]]
        input_shapes = {port["name"]: port["shape"] for port in runtime["inputs"]}
        output_names = [port["name"] for port in runtime["outputs"]]
        graph = pyneat.Graph("nemotron_encoder")
        graph.add(pyneat.nodes.input("features", encoder_input_options()))
        graph.add(self.model.inference())
        graph.add(pyneat.nodes.output("encoded"))

        # A recording starts from zero states.
        states = zero_states(
            {name: input_shapes[name] for name in runtime["state_feedback"].values()}
        )
        run = None
        try:
            for inputs in chunk_inputs(runtime, self.frontend, self.language_slot, blocks):
                tensors_by_name = {**states, **{n: bf16_tensor(v) for n, v in inputs.items()}}
                # One tensor list in the MPK's input order; the run returns the outputs in its
                # order.
                tensors = [tensors_by_name[name] for name in input_names]
                run = run or graph.build(tensors, run_options())
                outputs = dict(zip(output_names, run.run(tensors, ENCODER_TIMEOUT_MS), strict=True))
                states = next_states(outputs, runtime["state_feedback"])
                # to_numpy reads the encoder's BF16 rows as float32, (1, rows, size).
                encoded = outputs[runtime["encoded_output"]].to_numpy()
                yield self.decoder.decode_rows(encoded[:, : runtime["chunk_frames"]])
        finally:
            if run is not None:
                run.close()


def zero_states(shapes: dict[str, list[int]]) -> dict[str, pyneat.Tensor]:
    """A zero BF16 tensor of each shape, all views of one allocation."""
    # Core gap: the tensors of one run may use at most 16 allocations, and the encoder has 74
    # states.
    sizes = [
        -(-2 * int(np.prod(shape)) // STATE_ALIGNMENT_BYTES) * STATE_ALIGNMENT_BYTES
        for shape in shapes.values()
    ]
    allocation = pyneat.Tensor.from_numpy(np.zeros(sum(sizes), np.uint8), copy=True)
    states, offset = {}, 0
    for (name, shape), size in zip(shapes.items(), sizes, strict=True):
        # Core gap: Python has no tensor view; a Sample's tensor is one that shares the storage.
        holder = pyneat.Sample()
        holder.tensor = allocation
        state = holder.tensor
        state.dtype = pyneat.TensorDType.BFloat16
        state.shape = shape
        state.strides_bytes = []
        state.byte_offset = offset
        states[name] = state
        offset += size
    return states


def next_states(outputs: dict[str, Any], state_feedback: dict[str, str]) -> dict[str, Any]:
    """The next call's state inputs: each state output under the input name it feeds."""
    return {input_name: outputs[output_name] for output_name, input_name in state_feedback.items()}


def audio_window(runtime: dict, frontend: Frontend, index: int) -> tuple[int, int]:
    """The first sample and the sample count that call `index` reads.

    The first call reads up to the last sample its last frame touches. A later call starts half a
    transform before its first frame and reads its frames' hops plus one window.
    """
    if index == 0:
        return 0, (runtime["first_mel_frames"] - 1) * frontend.hop_length + frontend.win_length // 2
    first_frame = runtime["first_mel_frames"] + (index - 1) * runtime["mel_frames"]
    start = first_frame * frontend.hop_length - frontend.n_fft // 2
    return start, runtime["mel_frames"] * frontend.hop_length + frontend.win_length


def chunk_inputs(
    runtime: dict, frontend: Frontend, language_slot: int, blocks: Iterable[np.ndarray]
) -> Iterator[dict[str, np.ndarray]]:
    """The float32 inputs of each chunk's encoder call other than the states, each as soon as its
    audio has arrived, until the audio ends."""
    mask, bias, feature_state = (
        runtime["subsampling_mask"],
        runtime["attention_bias"],
        runtime["feature_state"],
    )
    shapes = {port["name"]: port["shape"] for port in runtime["inputs"]}
    state_padding = (
        feature_state["left_padding"],
        feature_state["width"] - feature_state["left_padding"] - runtime["mel_bins"],
    )
    language = np.zeros(shapes[runtime["language"]["input"]], np.float32)
    language.reshape(-1)[language_slot] = 1
    last_frame = np.zeros(runtime["mel_bins"], np.float32)
    audio = ReceivedAudio(blocks)
    index = 0
    while True:
        first = index == 0
        start, size = audio_window(runtime, frontend, index)
        received = audio.read_until(start + size)
        if start >= received:
            return
        available = min(size, received - start)
        samples = np.pad(audio.samples(start, start + size), (0, size - available))
        frame_count = runtime["first_mel_frames"] if first else runtime["mel_frames"]
        features = log_mel(samples, frontend, center=first)[:frame_count]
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
        yield {
            runtime["features_input"]: features.reshape(shapes[runtime["features_input"]]),
            mask["input"]: mask_rows,
            bias["input"]: attention.reshape(shapes[bias["input"]]),
            feature_state["input"]: previous.reshape(shapes[feature_state["input"]]),
            runtime["language"]["input"]: language,
        }
        last_frame = features[-1]
        index += 1
        if available < size:
            return
        audio.drop_before(audio_window(runtime, frontend, index)[0])


def language_slot(
    languages: list[str], language: str, slot_count: int, prompts: dict[str, int]
) -> int:
    """The slot of `language` in the encoder's one-hot language input: its line in the label file,
    whose lines must match this package's slots."""
    if len(languages) != slot_count:
        raise ValueError(
            f"support/labels/{Nemotron_3_5_AsrStreaming_0_6b.LANGUAGES}: {len(languages)} labels, "
            f"but this Nemotron package has {slot_count} language slots"
        )
    slot = languages.index(language)
    expected = package_slot(language, languages, prompts)
    if expected != slot:
        raise ValueError(
            f"support/labels/{Nemotron_3_5_AsrStreaming_0_6b.LANGUAGES}: "
            f"'{language}' is on slot {slot}, "
            f"but this Nemotron package puts it on slot {expected}"
        )
    return slot


def package_slot(language: str, languages: list[str], prompts: dict[str, int]) -> int:
    """The slot the package's prompt dictionary gives `language`: its own key, such as de or
    fr-CA, or else the one slot of its locales that are not labels of their own, such as af-ZA
    for af, and zh-CN but not zh-TW for zh."""
    if language in prompts:
        return prompts[language]
    slots = {
        slot
        for key, slot in prompts.items()
        if key.split("-")[0] == language and key not in languages
    }
    if not slots:
        raise ValueError(
            f"support/labels/{Nemotron_3_5_AsrStreaming_0_6b.LANGUAGES}: "
            f"this Nemotron package has no slot for '{language}'"
        )
    if len(slots) > 1:
        raise ValueError(
            f"support/labels/{Nemotron_3_5_AsrStreaming_0_6b.LANGUAGES}: "
            f"this Nemotron package puts '{language}' on slots "
            f"{', '.join(map(str, sorted(slots)))}"
        )
    return slots.pop()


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


def cpu_session(path: Path) -> Any:
    # Imported here, so the Whisper route runs without ONNX Runtime.
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = CPU_THREADS
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


class RnntGreedyDecoder:
    """Greedy RNN-T decoding of one recording: each encoder row yields tokens until the joiner
    picks blank."""

    def __init__(self, predictor: Any, joiner: Any, tokenizer: Any, runtime: dict) -> None:
        self.predictor, self.joiner, self.tokenizer = predictor, joiner, tokenizer
        self.blank_token_id = runtime["blank_token_id"]
        self.max_symbols_per_step = runtime["max_symbols_per_step"]
        state_shape = (runtime["decoder_layers"], 1, runtime["decoder_hidden_size"])
        self.hidden = np.zeros(state_shape, np.float32)
        self.cell = self.hidden.copy()
        self.tokens: list[int] = []
        self.predict(self.blank_token_id)

    @classmethod
    def from_package(cls, package: Path, runtime: dict) -> RnntGreedyDecoder:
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
        for row in range(encoded.shape[1]):
            for _ in range(self.max_symbols_per_step):
                logits = self.joiner.run(
                    None,
                    {
                        "encoder_frame": encoded[:, row : row + 1],
                        "predictor_output": self.prediction,
                    },
                )[0]
                token = int(logits.argmax())
                if token == self.blank_token_id:
                    break
                self.tokens.append(token)
                self.predict(token)
        return self.tokenizer.decode(self.tokens, skip_special_tokens=True)
