"""Unit tests for the live speech transcriber: the shipped config and WAV file, the audio sources,
Nemotron's language-label file, and the parts of each model's class that run without a model:
windows and chunks, encoder inputs, Nemotron's state feedback, and the greedy decoders."""

from __future__ import annotations

import os
import stat
import threading
import time
import wave
from pathlib import Path

import numpy as np
import pytest

from tests.utils.config_cases import load_example_main

EXAMPLE_DIR = Path(__file__).resolve().parents[2]
APPS_ROOT = EXAMPLE_DIR.parents[2]
COMMON_DIR = EXAMPLE_DIR / "src" / "common"
LABELS_DIR = APPS_ROOT / "support" / "labels"
NEMOTRON_LANGUAGES = LABELS_DIR / "nemotron_languages.txt"

main_module = load_example_main(EXAMPLE_DIR, "live_speech_transcriber_main")

# load_example_main put the example's src/python, and with it utils, on the path.
from utils import audio_source, nemotron, parakeet

pytestmark = pytest.mark.unit

RATE = audio_source.SAMPLE_RATE
FRONTEND_SETTINGS = {
    "n_fft": 512,
    "hop_length": 160,
    "win_length": 400,
    "preemphasis": 0.97,
    "mel_filters": np.random.default_rng(0).random((128, 257)).astype(np.float32),
    "window": np.hanning(400).astype(np.float32),
}
NEMOTRON_FRONTEND = nemotron.Frontend(**FRONTEND_SETTINGS)
PARAKEET_FRONTEND = parakeet.Frontend(**FRONTEND_SETTINGS)
# The encoder returns one row per 8 mel frames.
SUBSAMPLING_FACTOR = 8


def _nemotron_runtime(lookahead: int) -> dict:
    """Nemotron's runtime_config.json values for a package with `lookahead` frames of lookahead,
    as the recipe's surgery derives them, with a shortened state list. One call returns one frame
    and its lookahead; the first call reads one frame of audio plus the lookahead."""
    chunk_frames = lookahead + 1
    mel_frames = SUBSAMPLING_FACTOR * chunk_frames
    state_shape = [1, 128, 8, 56]
    return {
        "sample_rate": RATE,
        "chunk_ms": 80 * chunk_frames,
        "first_mel_frames": 1 + SUBSAMPLING_FACTOR * lookahead,
        "mel_frames": mel_frames,
        "chunk_frames": chunk_frames,
        "history_frames": 56,
        "mel_bins": 128,
        "features_input": "features",
        "feature_state": {"input": "sub0", "width": 136, "left_padding": 2},
        "subsampling_mask": {
            "input": "subsampling_mask",
            "rows": 48,
            "first_chunk_zero_rows": [0, 1, 2, 32],
        },
        "attention_bias": {"input": "attention_bias", "width": 64, "masked_score": -10000.0},
        "language": {"input": "language_one_hot", "prompts": 128},
        "encoded_output": "encoded",
        "state_feedback": {"b00/next_keys": "b00/keys", "b00/next_values": "b00/values"},
        "inputs": [
            {"name": "features", "shape": [1, mel_frames, 128, 1]},
            {"name": "sub0", "shape": [1, 1, 136, 1]},
            {"name": "subsampling_mask", "shape": [1, 48, 1, 1]},
            {"name": "b00/keys", "shape": state_shape},
            {"name": "b00/values", "shape": state_shape},
            {"name": "attention_bias", "shape": [1, chunk_frames, 64, 1]},
            {"name": "language_one_hot", "shape": [1, 1, 128]},
        ],
        "outputs": [
            {"name": "encoded", "shape": [1, chunk_frames, 640]},
            {"name": "b00/next_keys", "shape": state_shape},
            {"name": "b00/next_values", "shape": state_shape},
        ],
    }


# The two packages the README offers: 320 ms chunks with 3 frames of lookahead, and 80 ms chunks
# with none. Their sizes are those the recipes' tests pin.
NEMOTRON_320MS = _nemotron_runtime(lookahead=3)
NEMOTRON_80MS = _nemotron_runtime(lookahead=0)
assert (NEMOTRON_320MS["first_mel_frames"], NEMOTRON_320MS["mel_frames"]) == (25, 32)
assert (NEMOTRON_80MS["first_mel_frames"], NEMOTRON_80MS["mel_frames"]) == (1, 8)
NEMOTRON = NEMOTRON_320MS
nemotron_packages = pytest.mark.parametrize(
    "runtime", [NEMOTRON_320MS, NEMOTRON_80MS], ids=["320ms", "80ms"]
)
# prompt_dictionary of processor_config.json in Nemotron's w8a16 package: the slot of each key in
# the encoder's one-hot language input. Several keys share a slot.
PACKAGE_PROMPTS = {
    "af-ZA": 54, "am-ET": 49, "ar": 7, "ar-AR": 7, "auto": 101, "ay-BO": 81, "az-AZ": 66,
    "bg": 30, "bg-BG": 30, "bn-IN": 36, "cs": 22, "cs-CZ": 22, "da": 25, "da-DK": 25, "de": 9,
    "de-DE": 9, "el": 21, "el-GR": 21, "en": 0, "en-GB": 1, "en-US": 0, "enGB": 1, "es": 3,
    "es-ES": 2, "es-US": 3, "esES": 2, "et": 60, "et-EE": 60, "fa-IR": 38, "fi": 26,
    "fi-FI": 26, "fr": 8, "fr-CA": 100, "fr-FR": 8, "gn-PY": 82, "gu-IN": 42, "ha-NG": 50,
    "haw-US": 97, "he-IL": 64, "hi": 6, "hi-HI": 6, "hi-IN": 6, "hr": 29, "hr-HR": 29,
    "hu": 23, "hu-HU": 23, "hy-AM": 68, "id-ID": 34, "ig-NG": 53, "it": 15, "it-IT": 15,
    "ja-JA": 10, "ja-JP": 10, "ka-GE": 67, "km-KH": 47, "kn-IN": 43, "ko": 14, "ko-KO": 14,
    "ko-KR": 14, "ku-TR": 65, "ky-KG": 71, "ln-CD": 58, "lt": 31, "lt-LT": 31, "lv": 61,
    "lv-LV": 61, "mi-NZ": 96, "ml-IN": 44, "mr-IN": 41, "ms-MY": 35, "mt-MT": 102,
    "nah-MX": 83, "nb": 103, "nb-NO": 103, "ne-NP": 46, "nl": 16, "nl-NL": 16, "nn": 104,
    "nn-NO": 104, "no": 27, "no-NO": 27, "ny-MW": 57, "or-KE": 59, "pl": 17, "pl-PL": 17,
    "pt": 13, "pt-BR": 12, "pt-PT": 13, "qu-PE": 80, "ro": 20, "ro-RO": 20, "ru": 11,
    "ru-RU": 11, "rw-RW": 55, "si-LK": 45, "sk": 28, "sk-SK": 28, "sl": 62, "sl-SI": 62,
    "sm-WS": 98, "so-SO": 56, "sv": 24, "sv-SE": 24, "sw-KE": 48, "ta-IN": 39, "te-IN": 40,
    "tg-TJ": 70, "th-TH": 32, "to-TO": 99, "tr": 18, "tr-TR": 18, "uk": 19, "uk-UA": 19,
    "ur-PK": 37, "uz-UZ": 69, "vi-VN": 33, "yo-NG": 52, "zh-CN": 4, "zh-TW": 5, "zh-ZH": 4,
    "zu-ZA": 51,
}  # fmt: skip
# Parakeet's runtime_config.json values.
PARAKEET = {
    "sample_rate": RATE,
    "hop_length": 160,
    "left_seconds": 10,
    "chunk_seconds": 2,
    "right_seconds": 2,
    "mel_frames": 1400,
    "subsampling_factor": 8,
    "padding_mask_segments": [
        {"stride": 2, "offset": 0, "frames": 700},
        {"stride": 4, "offset": 704, "frames": 350},
        {"stride": 8, "offset": 1056, "frames": 175},
    ],
    "masked_attention_bias": -10000.0,
    "inputs": [
        {"name": "features", "shape": [1, 1400, 128, 1]},
        {"name": "padding_masks", "shape": [1, 1232, 1, 1]},
        {"name": "attention_bias", "shape": [1, 1, 176, 1]},
    ],
    "outputs": [{"name": "encoded", "shape": [1, 175, 640]}],
}


def _noise(seconds: float) -> np.ndarray:
    return np.random.default_rng(1).normal(0, 0.1, int(seconds * RATE)).astype(np.float32)


def test_shipped_config_names_a_supported_model_and_a_readable_wav():
    config = main_module.Config.load(COMMON_DIR / "config.yaml")
    assert config.string("model.id") in main_module.TRANSCRIBERS
    assert config.string("input.type") == "file"
    model_path = COMMON_DIR / config.string("model.path")
    assert model_path.name == "parakeet_tdt_0_6b_v3_w8a16_mpk.tar.gz"
    # The packaged path reaches prebuilt-apps/models from the config file.
    # normpath keeps a models folder that is a symbolic link.
    assert Path(os.path.normpath(model_path)).is_relative_to(APPS_ROOT / "models")
    audio = audio_source.read_wav(APPS_ROOT / config.string("input.source"))
    assert 0.1 < np.abs(audio).max() <= 1
    # Switching model.id needs no other change: Nemotron's language-label file has the language.
    assert config.string("inference.language") in main_module.load_labels(NEMOTRON_LANGUAGES)


def test_language_file_has_one_unique_label_per_nemotron_slot():
    lines = NEMOTRON_LANGUAGES.read_text(encoding="utf-8").splitlines()
    assert len(lines) == NEMOTRON["language"]["prompts"] == 128
    assert all(line.strip() == line and line for line in lines)
    labels = [line for line in lines if line != "N/A"]
    assert len(labels) == len(set(labels))
    # Every slot the package's dictionary uses has a label, and no other slot does.
    assert {slot for slot, line in enumerate(lines) if line != "N/A"} == set(
        PACKAGE_PROMPTS.values()
    )


def test_each_language_label_sits_on_its_package_slot():
    labels = main_module.load_labels(NEMOTRON_LANGUAGES)
    for slot, label in enumerate(labels):
        if label != "N/A":
            assert nemotron.package_slot(label, labels, PACKAGE_PROMPTS) == slot, label


def _language_config(tmp_path: Path, model_id: str, language: str) -> main_module.Config:
    path = tmp_path / "config.yaml"
    path.write_text(
        f"model:\n  id: {model_id}\ninference:\n  language: {language!r}\n", encoding="utf-8"
    )
    return main_module.Config.load(path)


@pytest.mark.parametrize(
    ("model_id", "language", "labels_file"),
    [
        ("nemotron", "fr-CA", NEMOTRON_LANGUAGES),
        ("nemotron", "auto", NEMOTRON_LANGUAGES),
    ],
)
def test_model_languages_are_the_labels_of_the_models_file(
    tmp_path, model_id, language, labels_file
):
    config = _language_config(tmp_path, model_id, language)
    transcriber = main_module.TRANSCRIBERS[model_id]
    languages = main_module.model_languages(transcriber, config)
    assert languages == main_module.load_labels(labels_file) and language in languages


@pytest.mark.parametrize(
    ("model_id", "language", "labels_file"),
    [
        ("nemotron", "cy", "nemotron_languages.txt"),
        ("nemotron", "N/A", "nemotron_languages.txt"),
    ],
)
def test_model_languages_name_the_key_the_model_and_its_file_for_an_unknown_language(
    tmp_path, model_id, language, labels_file
):
    with pytest.raises(
        ValueError,
        match=rf"inference.language: unknown value '{language}' for {model_id} "
        rf"\(expected a label from support/labels/{labels_file}\)",
    ):
        main_module.model_languages(
            main_module.TRANSCRIBERS[model_id], _language_config(tmp_path, model_id, language)
        )


@pytest.mark.parametrize("language", ["en", "cy", "fr-CA", "xx", "N/A"])
def test_parakeet_reads_no_language_labels(tmp_path, language):
    config = _language_config(tmp_path, "parakeet", language)
    assert main_module.model_languages(parakeet.ParakeetTdt_0_6b_v3, config) == []


@pytest.mark.parametrize("model_module", [nemotron, parakeet])
def test_bf16_bits_round_to_nearest_even(model_module):
    values = np.array([1.0, -2.5, 1 + 2**-8, 1 + 3 * 2**-8, 3.14159], np.float32)
    bits = model_module.bf16_bits(values)
    restored = (bits.astype(np.uint32) << 16).view(np.float32)
    # 1 + 2**-8 is halfway between two BF16 values and rounds to the even one, 1.0.
    np.testing.assert_array_equal(restored[:4], [1.0, -2.5, 1.0, 1 + 4 * 2**-8])
    assert abs(restored[4] - 3.14159) < 2**-6


def test_log_mel_keeps_one_frame_per_hop_when_centered():
    audio = _noise(1.0)
    assert parakeet.log_mel(audio, PARAKEET_FRONTEND).shape == (100, 128)
    assert nemotron.log_mel(audio, NEMOTRON_FRONTEND, center=True).shape == (100, 128)
    # An uncentered window yields every frame its samples hold.
    assert nemotron.log_mel(audio[:9360], NEMOTRON_FRONTEND, center=False).shape == (56, 128)


@nemotron_packages
def test_nemotron_reads_one_chunk_of_audio_per_call_overlapping_by_the_transform(runtime):
    first, frames = runtime["first_mel_frames"], runtime["mel_frames"]

    def window(index):
        return nemotron.audio_window(runtime, NEMOTRON_FRONTEND, index)

    # The first call reads its frames' hops to the middle of the last window; each later call
    # starts half a transform before its first frame and reads its hops plus one window.
    assert window(0) == (0, (first - 1) * 160 + 200)
    assert window(1) == (first * 160 - 256, frames * 160 + 400)
    assert window(2) == ((first + frames) * 160 - 256, frames * 160 + 400)
    # 2 s of audio is 200 frames: the first call, then a call per mel_frames, the last one short.
    calls = list(nemotron.chunk_inputs(runtime, NEMOTRON_FRONTEND, 0, [_noise(2.0)]))
    assert len(calls) == 1 + -(-(200 - first) // frames)
    assert len(calls) == {32: 7, 8: 26}[frames]
    states = set(runtime["state_feedback"].values())
    assert {name: list(value.shape) for name, value in calls[0].items()} == {
        port["name"]: port["shape"] for port in runtime["inputs"] if port["name"] not in states
    }


@nemotron_packages
def test_nemotron_masks_the_first_chunk_and_the_unfilled_history(runtime):
    chunk_frames, history = runtime["chunk_frames"], runtime["history_frames"]
    slot = main_module.load_labels(NEMOTRON_LANGUAGES).index("de")
    # 5 s: enough chunks to fill the 56 cached frames, 14 of 320 ms or 56 of 80 ms, and more.
    calls = list(nemotron.chunk_inputs(runtime, NEMOTRON_FRONTEND, slot, [_noise(5.0)]))
    assert len(calls) > history // chunk_frames + 1
    first_mask = calls[0]["subsampling_mask"].reshape(-1)
    assert np.flatnonzero(first_mask == 0).tolist() == [0, 1, 2, 32]
    assert all(call["subsampling_mask"].all() for call in calls[1:])
    # The key slots no earlier chunk has filled come first and are masked, until the history is
    # full.
    for index, call in enumerate(calls):
        bias = call["attention_bias"].reshape(chunk_frames, 64)
        empty_slots = history - min(index * chunk_frames, history)
        assert (bias[:, :empty_slots] == -10000).all() and (bias[:, empty_slots:] == 0).all()
    assert not calls[history // chunk_frames]["attention_bias"].any()
    # The shorter first chunk starts with 7 zero frames in both packages.
    zero_frames = runtime["mel_frames"] - runtime["first_mel_frames"]
    assert zero_frames == 7
    features = calls[0]["features"][0, :, :, 0]
    assert not features[:zero_frames].any() and features[zero_frames:].all()
    # Each chunk continues from the previous chunk's last frame, padded 2 left and 6 right.
    assert not calls[0]["sub0"].any()
    for previous, call in zip(calls, calls[1:], strict=False):
        state = call["sub0"].reshape(-1)
        np.testing.assert_array_equal(state[2:130], previous["features"][0, -1, :, 0])
        assert not state[:2].any() and not state[130:].any()
    language = calls[3]["language_one_hot"].reshape(-1)
    assert np.flatnonzero(language).tolist() == [9]


def test_nemotron_language_input_for_auto_is_slot_101():
    slot = main_module.load_labels(NEMOTRON_LANGUAGES).index("auto")
    call = next(nemotron.chunk_inputs(NEMOTRON, NEMOTRON_FRONTEND, slot, [_noise(1.0)]))
    assert np.flatnonzero(call["language_one_hot"].reshape(-1)).tolist() == [101]


def test_nemotron_language_slot_is_the_label_line_the_package_agrees_with():
    labels = main_module.load_labels(NEMOTRON_LANGUAGES)
    assert nemotron.language_slot(labels, "de", 128, PACKAGE_PROMPTS) == 9
    assert nemotron.language_slot(labels, "fr-CA", 128, PACKAGE_PROMPTS) == 100
    # The package spells these as locales only: zh-CN, ja-JP, af-ZA.
    assert nemotron.language_slot(labels, "zh", 128, PACKAGE_PROMPTS) == 4
    assert nemotron.language_slot(labels, "ja", 128, PACKAGE_PROMPTS) == 10
    assert nemotron.language_slot(labels, "af", 128, PACKAGE_PROMPTS) == 54


def test_nemotron_language_slot_rejects_labels_that_do_not_match_the_package():
    labels = main_module.load_labels(NEMOTRON_LANGUAGES)
    with pytest.raises(
        ValueError,
        match=r"nemotron_languages.txt: 128 labels, "
        r"but this Nemotron package has 256 language slots",
    ):
        nemotron.language_slot(labels, "de", 256, PACKAGE_PROMPTS)
    moved = {**PACKAGE_PROMPTS, "de": 10}
    with pytest.raises(
        ValueError,
        match=r"nemotron_languages.txt: 'de' is on slot 9, but this Nemotron package puts it on "
        r"slot 10",
    ):
        nemotron.language_slot(labels, "de", 128, moved)


def test_nemotron_language_slot_rejects_swapped_locale_labels():
    labels = main_module.load_labels(NEMOTRON_LANGUAGES)
    en, zh = labels.index("en"), labels.index("zh")
    labels[en], labels[zh] = "zh", "en"
    with pytest.raises(
        ValueError,
        match=r"nemotron_languages.txt: 'zh' is on slot 0, but this Nemotron package puts it on "
        r"slot 4",
    ):
        nemotron.language_slot(labels, "zh", 128, PACKAGE_PROMPTS)
    with pytest.raises(
        ValueError,
        match=r"nemotron_languages.txt: 'en' is on slot 4, but this Nemotron package puts it on "
        r"slot 0",
    ):
        nemotron.language_slot(labels, "en", 128, PACKAGE_PROMPTS)


def test_nemotron_language_slot_rejects_a_label_the_package_has_no_slot_for():
    labels = main_module.load_labels(NEMOTRON_LANGUAGES)
    labels[labels.index("N/A")] = "xx"
    with pytest.raises(
        ValueError, match=r"nemotron_languages.txt: this Nemotron package has no slot for 'xx'"
    ):
        nemotron.language_slot(labels, "xx", 128, PACKAGE_PROMPTS)


@nemotron_packages
def test_nemotron_feeds_each_state_output_back_to_its_input(runtime):
    feedback = runtime["state_feedback"]
    inputs = {port["name"]: port["shape"] for port in runtime["inputs"]}
    outputs = {port["name"]: port["shape"] for port in runtime["outputs"]}
    # Every input the first call does not build is a state, and one output of its shape feeds it.
    built = {"features", "sub0", "subsampling_mask", "attention_bias", "language_one_hot"}
    assert set(feedback.values()) == set(inputs) - built
    assert all(outputs[output] == inputs[state] for output, state in feedback.items())
    assert set(outputs) - set(feedback) == {runtime["encoded_output"]}
    assert outputs[runtime["encoded_output"]][1] == runtime["chunk_frames"]
    # Each state output goes back in under the name of the input it feeds; the rows do not.
    results = {name: f"tensor of {name}" for name in outputs}
    assert nemotron.next_states(results, feedback) == {
        "b00/keys": "tensor of b00/next_keys",
        "b00/values": "tensor of b00/next_values",
    }


def test_parakeet_reads_14_s_windows_every_2_s_and_decodes_their_new_rows():
    total = 20 * RATE
    assert parakeet.window_bounds(PARAKEET, 0, total) == (0, 0, 4 * RATE)
    assert parakeet.window_bounds(PARAKEET, 6, total) == (2 * RATE, 12 * RATE, 16 * RATE)
    assert parakeet.window_bounds(PARAKEET, 9, total) == (8 * RATE, 18 * RATE, 20 * RATE)
    calls = list(parakeet.encoder_calls(PARAKEET, PARAKEET_FRONTEND, [_noise(20.0)]))
    assert len(calls) == 10
    # Each 2 s of new audio is 25 rows of 80 ms, after the window's 10 s of history.
    assert calls[0].new_rows == slice(0, 25)
    assert calls[6].new_rows == slice(125, 150)
    # The last window ends with the audio, 2 s after its new audio starts.
    assert calls[9].new_rows == slice(125, 150)


def test_parakeet_marks_the_padding_of_a_short_window():
    call = next(parakeet.encoder_calls(PARAKEET, PARAKEET_FRONTEND, [_noise(1.0)]))
    features = call.inputs["features"][0, :, :, 0]
    assert features[:100].any() and not features[100:].any()
    masks = call.inputs["padding_masks"].reshape(-1)
    assert masks[:50].all() and not masks[50:704].any()
    assert masks[704:729].all() and not masks[729:1056].any()
    assert masks[1056:1069].all() and not masks[1069:].any()
    bias = call.inputs["attention_bias"].reshape(-1)
    assert not bias[:13].any() and (bias[13:] == -10000).all()
    assert call.new_rows == slice(0, 13)


def _blocks(audio: np.ndarray, size: int) -> list[np.ndarray]:
    return [audio[start : start + size] for start in range(0, len(audio), size)]


def test_the_80_ms_second_window_reads_zeros_before_the_audio():
    # With 80 ms chunks the first call reads 1 mel frame, so the second window starts 96 samples
    # before sample 0, where the centered STFT pads with zeros.
    start, size = nemotron.audio_window(NEMOTRON_80MS, NEMOTRON_FRONTEND, 1)
    assert start == -96
    audio = np.arange(1, 2001, dtype=np.float32)
    received = audio_source.ReceivedAudio([audio])
    received.read_until(start + size)
    expected = np.concatenate([np.zeros(96, np.float32), audio[: size - 96]])
    np.testing.assert_array_equal(received.samples(start, start + size), expected)


# Block sizes that split chunks and windows at every offset, and one block larger than a window.
@nemotron_packages
@pytest.mark.parametrize("size", [1234, audio_source.BLOCK_SAMPLES, 20 * RATE])
def test_chunks_and_windows_do_not_depend_on_the_block_size(runtime, size):
    for seconds in (0.0, 2.0, 2.0 + 1 / RATE, 13.0):
        audio = _noise(seconds)
        whole = list(nemotron.chunk_inputs(runtime, NEMOTRON_FRONTEND, 0, [audio]))
        split = list(nemotron.chunk_inputs(runtime, NEMOTRON_FRONTEND, 0, _blocks(audio, size)))
        assert len(split) == len(whole)
        for got, expected in zip(split, whole, strict=True):
            for name in expected:
                np.testing.assert_array_equal(got[name], expected[name])
        whole = list(parakeet.encoder_calls(PARAKEET, PARAKEET_FRONTEND, [audio]))
        split = list(parakeet.encoder_calls(PARAKEET, PARAKEET_FRONTEND, _blocks(audio, size)))
        assert [call.new_rows for call in split] == [call.new_rows for call in whole]
        for got, expected in zip(split, whole, strict=True):
            np.testing.assert_array_equal(got.inputs["features"], expected.inputs["features"])


def test_parakeet_waits_for_the_audio_after_the_new_audio():
    read = []

    def blocks():
        for block in _blocks(_noise(10.0), RATE):
            read.append(len(block))
            yield block

    calls = parakeet.encoder_calls(PARAKEET, PARAKEET_FRONTEND, blocks())
    next(calls)
    # The first window holds 2 s of new audio and the 2 s after it.
    assert sum(read) == 4 * RATE


def _write_wav(path: Path, audio: np.ndarray) -> Path:
    with wave.open(str(path), "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(RATE)
        file.writeframes((audio * 32767).astype("<i2").tobytes())
    return path


def test_file_blocks_are_100_ms_and_end_when_stop_is_set(tmp_path):
    audio = _noise(1.05)
    path = _write_wav(tmp_path / "speech.wav", audio)
    stop = threading.Event()
    blocks = list(audio_source.file_blocks(str(path), stop))
    assert [len(block) for block in blocks] == [1600] * 10 + [800]
    np.testing.assert_array_equal(np.concatenate(blocks), audio_source.read_wav(path))
    stop.set()
    assert list(audio_source.file_blocks(str(path), stop)) == []


def _fake_arecord(tmp_path, monkeypatch, script: str) -> None:
    """Put an arecord on PATH that runs `script` in sh."""
    arecord = tmp_path / "arecord"
    arecord.write_text(f"#!/bin/sh\n{script}\n")
    arecord.chmod(arecord.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")


def test_microphone_blocks_record_until_stop_is_set(tmp_path, monkeypatch):
    # 100 ms of 16-bit samples of value 257 every 100 ms, like a microphone.
    _fake_arecord(
        tmp_path,
        monkeypatch,
        "while :; do head -c 3200 /dev/zero | tr '\\0' '\\1'; sleep 0.1; done",
    )
    stop = threading.Event()
    blocks = audio_source.microphone_blocks("plughw:CARD=Test,DEV=0", stop)
    try:
        first, second = next(blocks), next(blocks)
        assert len(first) == len(second) == audio_source.BLOCK_SAMPLES
        assert np.allclose(first, 257 / 32768)
        stop.set()
        assert list(blocks) == []
    finally:
        blocks.close()
    assert blocks.recorder.poll() is not None


def test_microphone_blocks_name_the_device_when_arecord_stops(tmp_path, monkeypatch):
    _fake_arecord(
        tmp_path, monkeypatch, "echo 'audio open error: Device or resource busy' >&2; exit 1"
    )
    blocks = audio_source.microphone_blocks("plughw:CARD=Test,DEV=0", threading.Event())
    with pytest.raises(
        RuntimeError, match=r"input.source: arecord stopped recording from plughw:CARD=Test,DEV=0"
    ):
        next(blocks)


def test_microphone_blocks_report_a_missing_arecord(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(RuntimeError, match=r"input.source: arecord not found"):
        next(audio_source.microphone_blocks("plughw:CARD=Test,DEV=0", threading.Event()))


MICROPHONE = "plughw:CARD=Test,DEV=0"


def _run_main(tmp_path, monkeypatch, transcriber: type, input_type: str, source: str, stop):
    """Run main with `transcriber` as the parakeet class on `source`, and return its exit code."""
    config = tmp_path / "config.yaml"
    config.write_text(
        f"model:\n  id: parakeet\n  path: unused\n"
        f"input:\n  type: {input_type}\n  source: {source!r}\n"
        'inference:\n  language: "auto"\n',
        encoding="utf-8",
    )
    monkeypatch.setitem(main_module.TRANSCRIBERS, "parakeet", transcriber)
    monkeypatch.setattr(main_module, "stop_on_signals", lambda: stop)
    # main replaces sys.stdout; monkeypatch puts it back.
    monkeypatch.setattr(main_module.sys, "stdout", main_module.sys.stdout)
    return main_module.main(["--config", str(config)])


def test_each_steps_words_are_printed_before_the_next_step_is_decoded(tmp_path, monkeypatch, capfd):
    """A run that printed the whole transcript at the end would pass a test that reads stdout
    after it exits. This one reads stdout from inside the model, between its steps."""
    wav = _write_wav(tmp_path / "speech.wav", _noise(1.0))
    printed_between_steps = []

    class _PausingTranscriber:
        LANGUAGES = None

        def __init__(self, model_path, language, languages):
            pass

        def transcribe(self, blocks):
            yield "Severe weather"
            # main asked for the next step, so the first step's words must be out already.
            printed_between_steps.append(capfd.readouterr().out)
            yield "Severe weather is the generic term"

    stop = threading.Event()
    assert _run_main(tmp_path, monkeypatch, _PausingTranscriber, "file", str(wav), stop) == 0
    assert printed_between_steps == [f"model=parakeet source={wav}\nSevere weather"]
    assert capfd.readouterr().out.startswith(" is the generic term\ntranscribed in ")


def _wait_for(path: Path) -> bool:
    deadline = time.monotonic() + 5
    while not path.exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    return path.exists()


def test_the_microphone_records_before_the_model_loads(tmp_path, monkeypatch):
    started = tmp_path / "arecord-started"
    monkeypatch.setenv("ARECORD_STARTED", str(started))
    _fake_arecord(
        tmp_path,
        monkeypatch,
        'touch "$ARECORD_STARTED"; '
        "while :; do head -c 3200 /dev/zero | tr '\\0' '\\1'; sleep 0.1; done",
    )
    stop = threading.Event()
    recording_at_load = []

    class _LateTranscriber:
        LANGUAGES = None

        def __init__(self, model_path, language, languages):
            # Loading the model takes a while; arecord must be running by then.
            recording_at_load.append(_wait_for(started))

        def transcribe(self, blocks):
            block = next(iter(blocks))
            assert len(block) == audio_source.BLOCK_SAMPLES
            yield "hi"
            stop.set()

    assert _run_main(tmp_path, monkeypatch, _LateTranscriber, "microphone", MICROPHONE, stop) == 0
    assert recording_at_load == [True]


def test_the_microphone_stops_when_the_model_fails_to_load(tmp_path, monkeypatch):
    started, stopped = tmp_path / "arecord-started", tmp_path / "arecord-stopped"
    monkeypatch.setenv("ARECORD_STARTED", str(started))
    monkeypatch.setenv("ARECORD_STOPPED", str(stopped))
    _fake_arecord(
        tmp_path,
        monkeypatch,
        'trap \'touch "$ARECORD_STOPPED"; exit 0\' TERM; touch "$ARECORD_STARTED"; '
        "while :; do head -c 3200 /dev/zero; sleep 0.1; done",
    )

    class _FailingTranscriber:
        LANGUAGES = None

        def __init__(self, model_path, language, languages):
            # A real model takes seconds to load; by then arecord is recording.
            assert _wait_for(started)
            raise RuntimeError("no model at unused")

    stop = threading.Event()
    with pytest.raises(RuntimeError, match="no model at unused"):
        _run_main(tmp_path, monkeypatch, _FailingTranscriber, "microphone", MICROPHONE, stop)
    assert _wait_for(stopped), "arecord kept recording after the model failed to load"


class _Predictor:
    """Returns the last token as its prediction, so the joiner can see what came before."""

    def __init__(self):
        self.tokens = []

    def run(self, _outputs, feeds):
        token = int(feeds["token"][0, 0])
        self.tokens.append(token)
        return [np.full((1, 1, 1), token, np.float32), feeds["hidden"], feeds["cell"]]


class _Joiner:
    """Plays back (token, duration) answers in order, as one-hot logits."""

    def __init__(self, answers, vocabulary, durations=0):
        self.answers, self.vocabulary, self.durations = list(answers), vocabulary, durations
        self.rows = []

    def run(self, _outputs, feeds):
        self.rows.append(int(feeds["encoder_frame"][0, 0, 0]))
        token, duration = self.answers.pop(0)
        token_logits = np.eye(self.vocabulary, dtype=np.float32)[token][None, None]
        if not self.durations:
            return [token_logits]
        return [token_logits, np.eye(self.durations, dtype=np.float32)[duration][None, None]]


class _Tokenizer:
    def decode(self, tokens, skip_special_tokens):
        assert skip_special_tokens
        return " ".join(f"t{token}" for token in tokens)


def _rows(*values):
    return np.array(values, np.float32).reshape(1, -1, 1)


def test_rnnt_decoder_emits_tokens_until_blank_and_caps_them_per_row():
    runtime = {
        "blank_token_id": 0,
        "max_symbols_per_step": 2,
        "decoder_layers": 2,
        "decoder_hidden_size": 4,
    }
    # Row 10: tokens 5 and 6 reach the cap of 2. Row 11: blank. Row 12: token 7, then blank.
    joiner = _Joiner([(5, 0), (6, 0), (0, 0), (7, 0), (0, 0)], vocabulary=8)
    predictor = _Predictor()
    decoder = nemotron.RnntGreedyDecoder(predictor, joiner, _Tokenizer(), runtime)
    assert decoder.decode_rows(_rows(10, 11)) == "t5 t6"
    assert decoder.decode_rows(_rows(12)) == "t5 t6 t7"
    assert joiner.rows == [10, 10, 11, 12, 12]
    # The predictor starts from blank and then sees each emitted token.
    assert predictor.tokens == [0, 5, 6, 7]


def test_tdt_decoder_advances_by_duration_into_the_next_call():
    runtime = {"blank_token_id": 0, "max_symbols_per_step": 10, "predictor_state_shape": [2, 1, 4]}
    # Row 0: token 3 for 0 rows, then token 4 for 2 rows. Row 2: blank for 2 rows, one past
    # the end of this call's three rows, so the next call starts at its second row.
    joiner = _Joiner([(3, 0), (4, 2), (0, 2), (5, 1)], vocabulary=8, durations=5)
    decoder = parakeet.TdtGreedyDecoder(_Predictor(), joiner, _Tokenizer(), runtime)
    assert decoder.decode_rows(_rows(0, 1, 2)) == "t3 t4"
    assert decoder.decode_rows(_rows(10, 11)) == "t3 t4 t5"
    assert joiner.rows == [0, 0, 2, 11]
