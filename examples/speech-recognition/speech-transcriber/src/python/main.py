"""Transcribe a 16 kHz mono WAV file with Whisper, Parakeet, or Nemotron and print the text so far
after each step.

Parakeet and Nemotron run their encoder MPK on the MLA through a Graph and decode its rows on the
CPU. Nemotron feeds its encoder state back between 560 ms chunks. Whisper runs through
pyneat.genai.ASRModel, one clip of at most 30 s at a time.
"""

from __future__ import annotations

import argparse
import sys
import time
import wave
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pyneat

# The helpers the examples share live in <apps root>/support/python.
for apps_root in Path(__file__).resolve().parents:
    if (apps_root / "support" / "python" / "sima_examples").is_dir():
        sys.path.insert(0, str(apps_root / "support" / "python"))
        break
else:
    raise SystemExit("support/python not found above this example; reinstall the Apps package")

from sima_examples.config import Config
from sima_examples.stop_signals import stop_on_signals
from utils import speech_encoder, whisper
from utils.nemotron import NemotronEncoderInputs
from utils.parakeet import ParakeetEncoderInputs
from utils.transducer import RnntGreedyDecoder, TdtGreedyDecoder

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "common" / "config.yaml"

# The models model.id names, each naming itself for config.choice().
MODEL_IDS = {"whisper": "whisper", "parakeet": "parakeet", "nemotron": "nemotron"}
ENCODER_TIMEOUT_MS = 60000


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser.parse_args(argv)


def read_wav(path: Path) -> np.ndarray:
    """The samples of a 16 kHz mono 16-bit PCM WAV file, as float32 from -1 to 1."""
    try:
        with wave.open(str(path)) as file:
            layout = (file.getframerate(), file.getnchannels(), file.getsampwidth())
            pcm = np.frombuffer(file.readframes(file.getnframes()), "<i2")
    except wave.Error:  # Not a WAV file, or not PCM.
        layout = None
    if layout != (speech_encoder.SAMPLE_RATE, 1, 2):
        raise ValueError(f"input.source: {path} must be a 16 kHz mono 16-bit PCM WAV file")
    return pcm.astype(np.float32) / 32768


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
    tensor = pyneat.Tensor.from_numpy(speech_encoder.bf16_bits(values))
    tensor.dtype = pyneat.TensorDType.BFloat16
    return tensor


def transcribe_with_graph(
    graph: pyneat.Graph,
    audio: np.ndarray,
    encoder_inputs: NemotronEncoderInputs | ParakeetEncoderInputs,
    decoder: RnntGreedyDecoder,
) -> Iterator[str]:
    """Yield the text so far after each encoder call."""
    ports = encoder_inputs.ports
    # A recording starts from zero states; Parakeet has none.
    states = {
        name: bf16_tensor(np.zeros(ports.input_shapes[name], np.float32))
        for name in ports.state_input_by_output.values()
    }
    run = None
    try:
        for call in encoder_inputs.prepare_calls(audio):
            inputs = {**states, **{name: bf16_tensor(value) for name, value in call.inputs.items()}}
            # One tensor list in the MPK's input order; the run returns the outputs in its order.
            tensors = [inputs[name] for name in ports.input_names]
            run = run or graph.build(tensors, run_options())
            outputs = dict(
                zip(ports.output_names, run.run(tensors, ENCODER_TIMEOUT_MS), strict=True)
            )
            states = {name: outputs[output] for output, name in ports.state_input_by_output.items()}
            # to_numpy reads the encoder's BF16 rows as float32, (1, rows, size).
            encoded = outputs[ports.output_names[0]].to_numpy()
            yield decoder.decode_rows(encoded[:, call.new_rows])
    finally:
        if run is not None:
            run.close()


def audio_tensor(clip: np.ndarray) -> pyneat.Tensor:
    tensor = pyneat.Tensor.from_numpy(clip)
    # Core gap: a new AudioSpec has a sample rate and channel count of 0.
    spec = pyneat.AudioSpec()
    spec.sample_rate = speech_encoder.SAMPLE_RATE
    spec.channels = 1
    spec.interleaved = True
    tensor.semantic.audio = spec
    return tensor


def transcribe_with_asr_model(
    model: pyneat.genai.ASRModel, audio: np.ndarray, language: str
) -> Iterator[str]:
    """Yield the text so far after each text piece Whisper streams."""
    earlier_clips = ""
    # Core gap: ASRModel transcribes only the first 30 s of a request's audio.
    for clip in whisper.split_into_clips(audio):
        request = pyneat.GenerationRequest()
        request.audio = audio_tensor(clip)
        request.language = whisper.language_code(language)
        clip_text = ""
        for piece in model.stream(request):
            if piece.text:
                clip_text += piece.text
                yield f"{earlier_clips} {clip_text.strip()}".strip()
        earlier_clips = f"{earlier_clips} {clip_text.strip()}".strip()


def transducer_route(
    model_id: str, model_path: Path, language: str
) -> tuple[NemotronEncoderInputs | ParakeetEncoderInputs, RnntGreedyDecoder]:
    """The encoder inputs and the CPU decoder of the package beside the encoder MPK."""
    package = model_path.parent
    runtime, processor, frontend = speech_encoder.read_package(package)
    if model_id == "nemotron":
        return (
            NemotronEncoderInputs(runtime, processor, frontend, language),
            RnntGreedyDecoder.from_package(package, runtime),
        )
    return ParakeetEncoderInputs(runtime, frontend), TdtGreedyDecoder.from_package(package, runtime)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = Config.load(args.config)
    model_id = config.choice("model.id", MODEL_IDS)
    model_path = args.config.absolute().parent / config.string("model.path")
    language = config.string("inference.language")
    source = Path(config.string("input.source"))
    audio = read_wav(source)
    stop = stop_on_signals()
    print(f"model={model_id} source={source} audio={len(audio) / speech_encoder.SAMPLE_RATE:.1f} s")
    start = time.monotonic()

    if model_id == "whisper":
        asr_model = pyneat.genai.ASRModel(str(model_path))
        steps = transcribe_with_asr_model(asr_model, audio, language)
    else:
        encoder_inputs, decoder = transducer_route(model_id, model_path, language)
        model = pyneat.Model(str(model_path), model_options())
        graph = pyneat.Graph("speech_encoder")
        graph.add(pyneat.nodes.input("features", encoder_input_options()))
        graph.add(model.inference())
        graph.add(pyneat.nodes.output("encoded"))
        steps = transcribe_with_graph(graph, audio, encoder_inputs, decoder)

    text = ""
    for step_text in steps:
        if step_text != text:
            text = step_text
            print(text, flush=True)
        if stop.is_set():
            break
    steps.close()
    outcome = "stopped after" if stop.is_set() else "transcribed in"
    print(f"{outcome} {time.monotonic() - start:.1f} s", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:  # noqa: BLE001 - report the cause in one line, not a traceback
        print(f"[ERR] {error}", file=sys.stderr)
        sys.exit(1)
