"""Unit tests for the speech transcriber: the shipped config and WAV file, each model's
language-label file, the language and task checks, and the parts of each model's class that run
without a model: Whisper's clips and requests, and Cohere's clips, features, encoder inputs, prompt,
greedy decoder, and joined text."""

from __future__ import annotations

import json
import os
import threading
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyneat
import pytest

from tests.utils.config_cases import load_example_main

EXAMPLE_DIR = Path(__file__).resolve().parents[2]
APPS_ROOT = EXAMPLE_DIR.parents[2]
COMMON_DIR = EXAMPLE_DIR / "src" / "common"
LABELS_DIR = APPS_ROOT / "support" / "labels"
# The <|xx|> tokens 50259 to 50357 of devkit/tokenizer.json in whisper-small, whisper-medium, and
# whisper-large-v3-turbo, in token order.
WHISPER_CODES = (
    "en zh de es ru ko fr ja pt tr pl ca nl ar sv it id hi fi vi he uk el ms cs ro da hu ta no th "
    "ur hr bg lt la mi ml cy sk te fa lv bn sr az sl kn et mk br eu is hy ne mn bs kk sq sw gl mr "
    "pa si km sn yo so af oc ka be tg sd gu am yi lo uz fo ht ps tk nn mt sa lb my bo tl mg as tt "
    "haw ln ha ba jw su"
).split()
# The language values of prompt_slots in the Cohere package's processor_config.json, in its order.
COHERE_CODES = "ar de el en es fr it ja ko nl pl pt vi zh".split()
# prompt_template in the Cohere package's processor_config.json.
COHERE_PROMPT_TEMPLATE = [
    "▁",
    "<|startofcontext|>",
    "<|startoftranscript|>",
    "<|pnc|>",
    "<|{transcript_mode}|>",
    "<|{language}|>",
]

main_module = load_example_main(EXAMPLE_DIR, "speech_transcriber_main")

# load_example_main put the example's src/python, and with it utils, on the path.
from utils import cohere, whisper

pytestmark = pytest.mark.unit

RATE = whisper.SAMPLE_RATE
# The feature extractor settings of the Cohere package's processor_config.json, with stand-ins
# for the arrays of frontend.npz.
FRONTEND_SETTINGS = {
    "sampling_rate": RATE,
    "max_audio_clip_s": 35,
    "overlap_chunk_second": 5,
    "n_fft": 512,
    "hop_length": 160,
    "win_length": 400,
    "preemphasis": 0.97,
}
FRONTEND_ARRAYS = {
    "mel_filters": np.random.default_rng(0).random((128, 257)).astype(np.float32),
    "window": np.hanning(400).astype(np.float32),
}
COHERE_FRONTEND = cohere.Frontend(
    clip_samples=35 * RATE,
    cut_search_samples=5 * RATE,
    n_fft=512,
    hop_length=160,
    win_length=400,
    preemphasis=0.97,
    **FRONTEND_ARRAYS,
)
# The encoder sizes of the Cohere package's runtime_config.json.
COHERE_RUNTIME = {
    "mel_frames": 3500,
    "subsampling_factor": 8,
    "padding_mask_segments": [
        {"stride": 2, "offset": 0, "frames": 1750},
        {"stride": 4, "offset": 1760, "frames": 875},
        {"stride": 8, "offset": 2640, "frames": 438},
    ],
    "masked_attention_bias": -10000.0,
    "inputs": [
        {"name": "features", "shape": [1, 3500, 128, 1]},
        {"name": "padding_masks", "shape": [1, 3088, 1, 1]},
        {"name": "attention_bias", "shape": [1, 1, 448, 1]},
    ],
    "outputs": [{"name": "cross_states", "shape": [1, 438, 8192]}],
}
# A decoder of 1 layer and 1 head of size 2, with a longest sequence of 8 tokens, over 3 encoder
# rows.
SMALL_DECODER_RUNTIME = {
    "masked_attention_bias": -10000.0,
    "key_cache_shape": [1, 1, 2, 8],
    "value_cache_shape": [1, 1, 8, 2],
    "cross_keys_shape": [1, 1, 2, 3],
    "eos_token_id": 3,
}


def _noise(seconds: float) -> np.ndarray:
    return np.random.default_rng(1).normal(0, 0.1, int(seconds * RATE)).astype(np.float32)


def _noise_with_gaps(seconds: float, gap_ends: list[float]) -> np.ndarray:
    """Noise with a silent 100 ms step ending at each of `gap_ends`, in seconds."""
    audio = _noise(seconds)
    for end in gap_ends:
        audio[round((end - 0.1) * RATE) : round(end * RATE)] = 0
    return audio


def _write_wav(path: Path, audio: np.ndarray) -> Path:
    with wave.open(str(path), "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(RATE)
        file.writeframes((audio * 32767).astype("<i2").tobytes())
    return path


def test_shipped_config_names_whisper_and_a_readable_wav():
    config = main_module.Config.load(COMMON_DIR / "config.yaml")
    assert config.choice("model.id", main_module.TRANSCRIBERS) is whisper.Whisper
    model_path = COMMON_DIR / config.string("model.path")
    assert model_path.name == "whisper-small-a16w8"
    # The packaged path reaches prebuilt-apps/models from the config file.
    # normpath keeps a models folder that is a symbolic link.
    assert Path(os.path.normpath(model_path)).is_relative_to(APPS_ROOT / "models")
    audio = main_module.read_wav(APPS_ROOT / config.string("input.source"))
    # Longer than one 30 s Whisper clip and one 35 s Cohere clip.
    assert len(audio) > COHERE_FRONTEND.clip_samples > whisper.CLIP_SAMPLES
    assert 0.1 < np.abs(audio).max() <= 1
    language = main_module.model_language(whisper.Whisper, config)
    assert language == config.string("inference.language")
    assert config.choice("inference.task", whisper.Whisper.TASKS) == pyneat.ASRTask.Transcribe


def test_whisper_language_file_lists_the_tokenizer_codes_then_auto():
    lines = (LABELS_DIR / whisper.Whisper.LANGUAGES).read_text(encoding="utf-8").splitlines()
    assert len(lines) == 100 and len(set(lines)) == 100
    assert lines[:99] == WHISPER_CODES and lines[-1] == "auto"


def test_cohere_language_file_lists_the_prompt_languages_without_auto():
    labels = LABELS_DIR / cohere.CohereTranscribe_2_0_Nano.LANGUAGES
    assert labels.read_text(encoding="utf-8").splitlines() == COHERE_CODES


def _config(tmp_path: Path, model_id: str, language: str, task: str = "transcribe"):
    path = tmp_path / "config.yaml"
    path.write_text(
        f"model:\n  id: {model_id}\n  path: missing\ninput:\n  source: missing.wav\n"
        f"inference:\n  language: {language!r}\n  task: {task}\n",
        encoding="utf-8",
    )
    return path


@pytest.mark.parametrize(
    ("model_id", "language"),
    [("whisper", "cy"), ("whisper", "auto"), ("cohere", "ar"), ("cohere", "zh")],
)
def test_model_language_is_a_label_of_the_models_file(tmp_path, model_id, language):
    config = main_module.Config.load(_config(tmp_path, model_id, language))
    Transcriber = main_module.TRANSCRIBERS[model_id]  # noqa: N806 - holds a class
    assert main_module.model_language(Transcriber, config) == language


@pytest.mark.parametrize(
    ("model_id", "language", "labels"),
    [
        ("whisper", "fr-CA", "whisper_languages.txt"),
        ("whisper", "nah", "whisper_languages.txt"),
        ("whisper", "N/A", "whisper_languages.txt"),
        # The example does not detect the language for Cohere, and Welsh is not one of its 14.
        ("cohere", "auto", "cohere_languages.txt"),
        ("cohere", "cy", "cohere_languages.txt"),
    ],
)
def test_main_names_the_key_the_model_and_its_file_for_an_unknown_language(
    tmp_path, monkeypatch, model_id, language, labels
):
    # main replaces sys.stdout; monkeypatch puts it back.
    monkeypatch.setattr(main_module.sys, "stdout", main_module.sys.stdout)
    # The check comes before the WAV file and the model are read: neither exists here.
    with pytest.raises(
        ValueError,
        match=rf"inference.language: unknown value '{language}' for {model_id} "
        rf"\(expected a label from support/labels/{labels}\)",
    ):
        main_module.main(["--config", str(_config(tmp_path, model_id, language))])


def test_legacy_config_without_model_id_uses_whisper(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("model:\n  path: whisper-small-a16w8\n", encoding="utf-8")
    assert main_module.model_id(main_module.Config.load(path)) == "whisper"


@pytest.mark.parametrize("value", ["false", "null", "unknown", "<model-id>"])
def test_explicit_invalid_model_id_never_selects_whisper(tmp_path, monkeypatch, value):
    monkeypatch.setattr(main_module.sys, "stdout", main_module.sys.stdout)
    with pytest.raises(ValueError, match=r"model\.id"):
        main_module.main(["--config", str(_config(tmp_path, value, "en"))])


def test_main_names_the_tasks_cohere_takes_when_asked_to_translate(tmp_path, monkeypatch):
    monkeypatch.setattr(main_module.sys, "stdout", main_module.sys.stdout)
    with pytest.raises(
        ValueError, match=r"inference.task: unknown value 'translate' \(expected transcribe\)"
    ):
        main_module.main(["--config", str(_config(tmp_path, "cohere", "en", "translate"))])


def test_whisper_sends_audio_of_at_most_30_s_as_one_clip():
    # A 1 s pause in the middle cuts nothing: audio of at most 30 s is one request.
    speech = np.concatenate([_noise(8.0), np.zeros(RATE, np.float32), _noise(21.0)])
    clips = list(whisper.speech_clips(speech))
    assert [len(clip) / RATE for clip in clips] == [30.0]
    np.testing.assert_array_equal(clips[0], speech)


def test_whisper_clips_end_at_the_silent_step_in_their_last_5_s():
    speech = _noise_with_gaps(60.0, [27.5, 55.0])
    clips = list(whisper.speech_clips(speech))
    assert [len(clip) / RATE for clip in clips] == [27.5, 27.5, 5.0]
    np.testing.assert_array_equal(np.concatenate(clips), speech)


def test_whisper_clips_without_a_pause_end_at_the_quietest_step_in_their_last_5_s():
    speech = _noise(40.0)
    # A softer step, still above the quiet level, ending at 28.3 s.
    speech[round(28.2 * RATE) : round(28.3 * RATE)] *= 0.3
    clips = list(whisper.speech_clips(speech))
    assert [len(clip) / RATE for clip in clips] == [28.3, 11.7]
    np.testing.assert_array_equal(np.concatenate(clips), speech)


def test_whisper_skips_a_clip_without_speech():
    speech = np.concatenate([_noise(27.4), np.zeros(round(30.1 * RATE), np.float32), _noise(2.5)])
    clips = list(whisper.speech_clips(speech))
    # Of equally quiet steps, the first ends the clip: 27.5 s, then 52.6 s, which ends the
    # silent clip in between.
    assert [len(clip) / RATE for clip in clips] == [27.5, 7.4]
    np.testing.assert_array_equal(clips[0], speech[: round(27.5 * RATE)])
    np.testing.assert_array_equal(clips[1], speech[round(52.6 * RATE) :])


class _CountingAsr:
    """An ASRModel stand-in that counts the requests it streams and keeps their languages, tasks,
    and audio lengths."""

    def __init__(self):
        self.requests = 0
        self.languages = []
        self.tasks = []
        self.audio_samples = []

    def stream(self, request):
        self.requests += 1
        self.languages.append(request.language)
        self.tasks.append(request.asr_task)
        self.audio_samples.append(request.audio.to_numpy().size)
        return iter([SimpleNamespace(text=f" clip{self.requests}")])


def _run_main(tmp_path, monkeypatch, audio: np.ndarray, model_id: str, language: str, task: str):
    """Run main for `model_id` on `audio`, and return its exit code."""
    wav = _write_wav(tmp_path / "speech.wav", audio)
    config = tmp_path / "config.yaml"
    config.write_text(
        f"model:\n  id: {model_id}\n  path: unused\ninput:\n  source: {str(wav)!r}\n"
        f"inference:\n  language: {language!r}\n  task: {task}\n",
        encoding="utf-8",
    )
    # main replaces sys.stdout; monkeypatch puts it back.
    monkeypatch.setattr(main_module.sys, "stdout", main_module.sys.stdout)
    return main_module.main(["--config", str(config)])


def _run_whisper(tmp_path, monkeypatch, audio: np.ndarray, language: str, task: str, model=None):
    """Run main on `audio` with an ASRModel stand-in, and return the stand-in."""
    model = model or _CountingAsr()
    monkeypatch.setattr(pyneat.genai, "ASRModel", lambda path: model)
    monkeypatch.setattr(main_module, "stop_on_signals", threading.Event)
    assert _run_main(tmp_path, monkeypatch, audio, "whisper", language, task) == 0
    return model


def test_each_pieces_words_are_printed_before_the_next_piece_is_read(tmp_path, monkeypatch, capfd):
    """A run that printed the whole transcript at the end would pass a test that reads stdout
    after it exits. This one reads stdout from inside the model, between its pieces."""
    printed_between_pieces = []

    class _PausingAsr:
        def stream(self, request):
            yield SimpleNamespace(text=" Severe weather")
            # main asked for the next piece, so the first piece's words must be out already.
            printed_between_pieces.append(capfd.readouterr().out)
            yield SimpleNamespace(text=" is the generic term")

    _run_whisper(tmp_path, monkeypatch, _noise(2.0), "en", "transcribe", _PausingAsr())
    assert len(printed_between_pieces) == 1
    assert printed_between_pieces[0].endswith("\nSevere weather")
    assert capfd.readouterr().out.startswith(" is the generic term\ntranscribed in ")


def test_a_stop_ends_the_run_after_the_current_step_and_closes_the_steps(
    tmp_path, monkeypatch, capfd
):
    stop = threading.Event()
    closed = []

    class _StoppedTranscriber:
        LANGUAGES = "cohere_languages.txt"
        TASKS = {"transcribe": "transcribe"}

        def __init__(self, model_path, language, task):
            pass

        def transcribe(self, audio):
            try:
                yield "Severe weather"
                stop.set()
                yield "Severe weather is"
                yield "Severe weather is the generic term"
            finally:
                closed.append(True)

    monkeypatch.setitem(main_module.TRANSCRIBERS, "cohere", _StoppedTranscriber)
    monkeypatch.setattr(main_module, "stop_on_signals", lambda: stop)
    assert _run_main(tmp_path, monkeypatch, _noise(1.0), "cohere", "en", "transcribe") == 0
    # The step that was running when the stop arrived still prints its words.
    assert "\nSevere weather is\nstopped after " in capfd.readouterr().out
    assert closed == [True]


def test_whisper_sends_no_request_for_silence(tmp_path, monkeypatch):
    silence = np.zeros(65 * RATE, np.float32)
    assert _run_whisper(tmp_path, monkeypatch, silence, "en", "transcribe").requests == 0


@pytest.mark.parametrize(
    ("task", "asr_task"),
    [("transcribe", pyneat.ASRTask.Transcribe), ("translate", pyneat.ASRTask.Translate)],
)
def test_whisper_requests_carry_each_clip_the_language_label_and_the_task(
    tmp_path, monkeypatch, capfd, task, asr_task
):
    # jw is Whisper's own code for Javanese, which ISO spells jv.
    model = _run_whisper(tmp_path, monkeypatch, _noise_with_gaps(40.0, [30.0]), "jw", task)
    assert model.languages == ["jw", "jw"]
    assert model.tasks == [asr_task, asr_task]
    assert model.audio_samples == [30 * RATE, 10 * RATE]
    # The text of each clip streams onto one line.
    assert "clip1 clip2\ntranscribed in " in capfd.readouterr().out


def _seconds(bounds: list[tuple[int, int]]) -> list[tuple[float, float]]:
    return [(start / RATE, end / RATE) for start, end in bounds]


@pytest.mark.parametrize("samples", [0, 10, 35 * RATE])
def test_cohere_reads_audio_of_at_most_35_s_as_one_clip(samples):
    # A pause cuts nothing: audio of at most 35 s is one encoder call.
    speech = _noise_with_gaps(35.0, [32.0])[:samples]
    assert cohere.clip_bounds(speech, COHERE_FRONTEND) == [(0, samples)]


def test_cohere_clips_end_where_the_silent_step_of_their_last_5_s_starts():
    speech = _noise_with_gaps(80.0, [33.1, 67.3])
    bounds = cohere.clip_bounds(speech, COHERE_FRONTEND)
    assert _seconds(bounds) == [(0.0, 33.0), (33.0, 67.2), (67.2, 80.0)]
    # The clips follow one another, so no audio is left out or read twice.
    np.testing.assert_array_equal(np.concatenate([speech[a:b] for a, b in bounds]), speech)


def test_cohere_clips_without_a_pause_end_where_the_quietest_step_starts():
    # One sample more than a clip holds.
    speech = _noise(36.0)[: 35 * RATE + 1]
    # A softer step starting at 32.5 s, which is sample 520000.
    speech[round(32.5 * RATE) : round(32.6 * RATE)] *= 0.3
    assert cohere.clip_bounds(speech, COHERE_FRONTEND) == [(0, 520000), (520000, 560001)]


def test_cohere_clips_end_at_the_first_of_equally_quiet_steps():
    speech = _noise(40.0)
    speech[31 * RATE : 32 * RATE] = 0
    assert _seconds(cohere.clip_bounds(speech, COHERE_FRONTEND)) == [(0.0, 31.0), (31.0, 40.0)]


def test_cohere_does_not_cut_at_the_last_step_of_a_clip():
    """The upstream split compares the steps that start from 30.0 s to 34.8 s of a clip, and
    leaves out the last one, which starts at 34.9 s."""
    speech = _noise_with_gaps(40.0, [35.0])
    speech[round(31.0 * RATE) : round(31.1 * RATE)] *= 0.3
    assert _seconds(cohere.clip_bounds(speech, COHERE_FRONTEND)) == [(0.0, 31.0), (31.0, 40.0)]


def test_cohere_log_mel_has_one_frame_per_hop():
    assert cohere.log_mel(_noise(1.0), COHERE_FRONTEND).shape == (100, 128)
    # Samples short of a hop add no frame.
    assert cohere.log_mel(_noise(1.0)[:-1], COHERE_FRONTEND).shape == (99, 128)


def test_cohere_log_mel_frame_is_the_windowed_spectrum_around_its_hop():
    audio = _noise(1.0)
    frame, hop, transform = 50, 160, 512
    emphasized = np.concatenate((audio[:1], audio[1:] - 0.97 * audio[:-1])).astype(np.float64)
    # Frame 50 is centered on sample 50 * 160, with the 400-sample window in its middle.
    samples = emphasized[frame * hop - transform // 2 : frame * hop + transform // 2]
    power = np.abs(np.fft.rfft(samples * np.pad(FRONTEND_ARRAYS["window"], 56))) ** 2
    expected = np.log(FRONTEND_ARRAYS["mel_filters"].astype(np.float64) @ power + 2**-24)
    features = cohere.log_mel(audio, COHERE_FRONTEND)
    assert features.dtype == np.float32
    np.testing.assert_allclose(features[frame], expected, rtol=1e-4)


def test_cohere_features_have_zero_mean_and_unit_deviation_per_mel_bin():
    features = cohere.normalized(cohere.log_mel(_noise(2.0), COHERE_FRONTEND))
    assert features.dtype == np.float32 and features.shape == (200, 128)
    np.testing.assert_allclose(features.mean(axis=0), 0, atol=1e-4)
    np.testing.assert_allclose(features.std(axis=0, ddof=1), 1, atol=1e-4)


def test_cohere_marks_the_padding_of_a_short_clip():
    features = np.ones((1124, 128), np.float32)
    inputs = cohere.encoder_inputs(COHERE_RUNTIME, features)
    assert [inputs[port["name"]].shape for port in COHERE_RUNTIME["inputs"]] == [
        (1, 3500, 128, 1),
        (1, 3088, 1, 1),
        (1, 1, 448, 1),
    ]
    assert all(array.dtype == np.float32 for array in inputs.values())
    padded = inputs["features"][0, :, :, 0]
    assert padded[:1124].all() and not padded[1124:].any()
    # One mask row per 2, 4, and 8 feature frames, each segment at its offset.
    masks = inputs["padding_masks"].reshape(-1)
    assert masks[:562].all() and not masks[562:1760].any()
    assert masks[1760:2041].all() and not masks[2041:2640].any()
    assert masks[2640:2781].all() and not masks[2781:].any()
    # The encoder returns one row per 8 feature frames, and attends to none past the audio.
    bias = inputs["attention_bias"].reshape(-1)
    assert not bias[:141].any() and (bias[141:] == -10000).all()


def test_cohere_marks_no_padding_in_a_full_clip():
    inputs = cohere.encoder_inputs(COHERE_RUNTIME, np.ones((3500, 128), np.float32))
    assert inputs["features"].all()
    masks = inputs["padding_masks"].reshape(-1)
    assert masks[:1750].all() and masks[1760:2635].all() and masks[2640:3078].all()
    # Only the rows the segments and the bias hold beyond the encoder's own stay masked.
    assert masks.sum() == 1750 + 875 + 438
    bias = inputs["attention_bias"].reshape(-1)
    assert not bias[:438].any() and (bias[438:] == -10000).all()


def test_cohere_splits_the_encoder_output_into_each_layers_keys_and_values():
    runtime = {"cross_keys_shape": [2, 3, 4, 5]}
    # Each of 5 rows holds, per layer, 3 heads of 4 key numbers and then 3 heads of 4 values.
    cross_states = np.arange(5 * 2 * 2 * 3 * 4, dtype=np.float32).reshape(1, 5, 48)
    keys, values = cohere.cross_attention_inputs(runtime, cross_states)
    assert keys.shape == (2, 3, 4, 5) and values.shape == (2, 3, 5, 4)
    assert keys.flags["C_CONTIGUOUS"] and values.flags["C_CONTIGUOUS"]
    for layer, head, row, number in [(0, 0, 0, 0), (0, 2, 4, 3), (1, 0, 2, 1), (1, 2, 4, 3)]:
        layer_start = layer * 24
        assert (
            keys[layer, head, number, row] == cross_states[0, row, layer_start + head * 4 + number]
        )
        assert (
            values[layer, head, row, number]
            == cross_states[0, row, layer_start + 12 + head * 4 + number]
        )


class _Tokenizer:
    """Knows the prompt tokens of the template for German, and writes token 5 as "t5"."""

    IDS = {
        "▁": 20,
        "<|startofcontext|>": 21,
        "<|startoftranscript|>": 22,
        "<|pnc|>": 23,
        "<|verbatim|>": 24,
        "<|de|>": 25,
    }

    def token_to_id(self, token):
        return self.IDS.get(token)

    def decode(self, tokens, skip_special_tokens):
        assert skip_special_tokens
        return " " + " ".join(f"t{token}" for token in tokens)


def test_cohere_prompt_fills_the_template_with_the_language_and_verbatim_mode():
    tokens = cohere.prompt_tokens(_Tokenizer(), COHERE_PROMPT_TEMPLATE, "de")
    assert tokens == [20, 21, 22, 23, 24, 25]


def test_cohere_prompt_names_a_language_the_package_has_no_token_for():
    with pytest.raises(
        ValueError, match="inference.language: the model package has no prompt for 'cy'"
    ):
        cohere.prompt_tokens(_Tokenizer(), COHERE_PROMPT_TEMPLATE, "cy")


class _DecoderStep:
    """A decoder step stand-in that plays back the likeliest token after each call, and keeps a
    copy of what each call was fed."""

    def __init__(self, answers):
        self.answers = list(answers)
        self.calls = []

    def run(self, _outputs, feeds):
        self.calls.append({name: np.array(value) for name, value in feeds.items()})
        position = int(feeds["position"][0])
        logits = np.eye(8, dtype=np.float32)[self.answers.pop(0)][None, None]
        # The keys and values of this call's token, recognizable by its position.
        return [
            logits,
            np.full((1, 1, 2, 1), position + 1, np.float32),
            np.full((1, 1, 1, 2), -(position + 1), np.float32),
        ]


def test_cohere_decoder_reads_the_prompt_then_each_likeliest_token_until_the_end_token():
    # The answers after the two prompt tokens: tokens 5 and 6, then the end token, 3.
    step = _DecoderStep([0, 5, 6, 3])
    decoder = cohere.GreedyDecoder(step, _Tokenizer(), SMALL_DECODER_RUNTIME, prompt=[1, 2])
    cross_states = np.arange(12, dtype=np.float32).reshape(1, 3, 4)

    assert decoder.decode(cross_states, valid_rows=2) == "t5 t6"

    assert [int(call["token"][0, 0]) for call in step.calls] == [1, 2, 5, 6]
    assert [int(call["position"][0]) for call in step.calls] == [0, 1, 2, 3]
    assert all(call["token"].dtype == call["position"].dtype == np.int64 for call in step.calls)
    last = step.calls[-1]
    # Each call attends to the tokens before it, whose keys and values sit at their positions.
    np.testing.assert_array_equal(last["self_bias"].reshape(-1), [0, 0, 0] + [-10000] * 5)
    np.testing.assert_array_equal(last["past_keys"][0, 0, 0], [1, 2, 3, 0, 0, 0, 0, 0])
    np.testing.assert_array_equal(last["past_values"][0, 0, :, 0], [-1, -2, -3, 0, 0, 0, 0, 0])
    assert (step.calls[0]["self_bias"] == -10000).all() and not step.calls[0]["past_keys"].any()
    # Every call reads the clip's keys and values, and none past its 2 rows of audio.
    np.testing.assert_array_equal(last["cross_bias"].reshape(-1), [0, 0, -10000])
    np.testing.assert_array_equal(last["cross_keys"][0, 0], [[0, 4, 8], [1, 5, 9]])
    np.testing.assert_array_equal(last["cross_values"][0, 0], [[2, 3], [6, 7], [10, 11]])


def test_cohere_decoder_stops_at_the_decoders_longest_sequence():
    # No end token: 2 prompt tokens and 6 written tokens fill the 8 positions.
    step = _DecoderStep([0] + [5] * 20)
    decoder = cohere.GreedyDecoder(step, _Tokenizer(), SMALL_DECODER_RUNTIME, prompt=[1, 2])
    text = decoder.decode(np.zeros((1, 3, 4), np.float32), valid_rows=3)
    assert text == " ".join(["t5"] * 6)
    assert len(step.calls) == 7


class _ClipDecoder:
    """Returns the next of `texts` for each clip, and keeps the clip's rows that hold audio."""

    def __init__(self, texts):
        self.texts, self.valid_rows = list(texts), []

    def decode(self, cross_states, valid_rows):
        assert cross_states.shape == (1, 438, 8192)
        self.valid_rows.append(valid_rows)
        return self.texts.pop(0)


class _Runner:
    def __init__(self):
        self.runs, self.closed = [], False

    def run(self, inputs, timeout_ms):
        self.runs.append([array.shape for array in inputs])
        # Without the batch axis: the class gives the output the package's declared shape.
        output = np.zeros((438, 8192), np.float32)
        return [SimpleNamespace(to_numpy=lambda copy: output)]

    def close(self):
        self.closed = True


class _Model:
    def __init__(self):
        self.runner, self.builds = _Runner(), 0

    def build(self, inputs):
        self.builds += 1
        return self.runner


def _cohere(tmp_path, monkeypatch, language: str, texts: list[str]):
    """The Cohere class on a package folder with the runtime files, with stand-ins for the
    encoder and the decoder. Returns the class, the encoder, and the decoder."""
    package = tmp_path / "model"
    package.mkdir()
    (package / "runtime_config.json").write_text(json.dumps(COHERE_RUNTIME), encoding="utf-8")
    (package / "processor_config.json").write_text(
        json.dumps(
            {"feature_extractor": FRONTEND_SETTINGS, "prompt_template": COHERE_PROMPT_TEMPLATE}
        ),
        encoding="utf-8",
    )
    np.savez(package / "frontend.npz", **FRONTEND_ARRAYS)
    model, decoder = _Model(), _ClipDecoder(texts)
    opened = []
    monkeypatch.setattr(pyneat, "Model", lambda path: opened.append(path) or model)
    monkeypatch.setattr(
        cohere.GreedyDecoder,
        "from_package",
        classmethod(lambda cls, package, runtime, prompt_template, language: decoder),
    )
    mpk = tmp_path / "encoder_mpk.tar.gz"
    transcriber = cohere.CohereTranscribe_2_0_Nano(mpk, language, "transcribe")
    assert opened == [str(mpk)]
    return transcriber, model, decoder


def test_cohere_runs_each_clip_and_joins_the_clip_texts(tmp_path, monkeypatch):
    # The second clip holds no words, and the texts keep one space between them.
    transcriber, model, decoder = _cohere(tmp_path, monkeypatch, "en", ["one two", "", "three"])
    speech = _noise_with_gaps(80.0, [33.1, 67.3])

    assert list(transcriber.transcribe(speech)) == ["one two", "one two", "one two three"]

    # One run for all three clips, each a call with the MPK's three inputs in its order.
    assert model.builds == 1 and model.runner.closed
    assert model.runner.runs == [[(1, 3500, 128, 1), (1, 3088, 1, 1), (1, 1, 448, 1)]] * 3
    # Clips of 33.0 s, 34.2 s, and 12.8 s: one encoder row per 80 ms.
    assert decoder.valid_rows == [413, 428, 160]


@pytest.mark.parametrize(("language", "joined"), [("ja", "一二"), ("zh", "一二"), ("ko", "一 二")])
def test_cohere_joins_clips_without_a_space_in_japanese_and_chinese(
    tmp_path, monkeypatch, language, joined
):
    transcriber, _, _ = _cohere(tmp_path, monkeypatch, language, ["一", "二"])
    speech = _noise_with_gaps(40.0, [33.1])
    assert list(transcriber.transcribe(speech))[-1] == joined


def test_cohere_closes_the_run_when_the_steps_are_closed_early(tmp_path, monkeypatch):
    transcriber, model, _ = _cohere(tmp_path, monkeypatch, "en", ["one", "two"])
    steps = transcriber.transcribe(_noise_with_gaps(40.0, [33.1]))
    assert next(steps) == "one"
    steps.close()
    assert model.runner.closed and len(model.runner.runs) == 1


def test_cohere_pads_a_recording_shorter_than_two_hops(tmp_path, monkeypatch):
    transcriber, _, decoder = _cohere(tmp_path, monkeypatch, "en", [""])
    assert list(transcriber.transcribe(_noise(1.0)[:10])) == [""]
    # Two feature frames, which one encoder row holds.
    assert decoder.valid_rows == [1]
