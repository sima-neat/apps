"""Unit tests for the speech transcriber: the shipped config and WAV file, and the parts of each
model's class that run without a model: windows and chunks, encoder inputs, Nemotron's state
feedback, Whisper's clips and language, and the greedy decoders."""

from __future__ import annotations

import os
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tests.utils.config_cases import load_example_main

EXAMPLE_DIR = Path(__file__).resolve().parents[2]
APPS_ROOT = EXAMPLE_DIR.parents[2]
COMMON_DIR = EXAMPLE_DIR / "src" / "common"

main_module = load_example_main(EXAMPLE_DIR, "speech_transcriber_main")

# load_example_main put the example's src/python, and with it utils, on the path.
from utils import nemotron, parakeet, whisper

pytestmark = pytest.mark.unit

RATE = main_module.SAMPLE_RATE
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
# Nemotron's runtime_config.json values, with a shortened state list.
NEMOTRON = {
    "sample_rate": RATE,
    "first_mel_frames": 49,
    "mel_frames": 56,
    "chunk_frames": 7,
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
    "state_feedback": {"b00/next_keys": "b00/keys"},
    "inputs": [
        {"name": "features", "shape": [1, 56, 128, 1]},
        {"name": "sub0", "shape": [1, 1, 136, 1]},
        {"name": "subsampling_mask", "shape": [1, 48, 1, 1]},
        {"name": "b00/keys", "shape": [1, 128, 8, 56]},
        {"name": "attention_bias", "shape": [1, 7, 64, 1]},
        {"name": "language_one_hot", "shape": [1, 1, 128]},
    ],
    "outputs": [
        {"name": "encoded", "shape": [1, 7, 640]},
        {"name": "b00/next_keys", "shape": [1, 128, 8, 56]},
    ],
}
PROMPTS = {"auto": 101, "en-US": 0, "de-DE": 9}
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
    model_path = COMMON_DIR / config.string("model.path")
    assert model_path.name == "parakeet_tdt_0_6b_v3_w8a16_mpk.tar.gz"
    # The packaged path reaches prebuilt-apps/models from the config file.
    # normpath keeps a models folder that is a symbolic link.
    assert Path(os.path.normpath(model_path)).is_relative_to(APPS_ROOT / "models")
    audio = main_module.read_wav(APPS_ROOT / config.string("input.source"))
    # Longer than one 30 s Whisper clip, so the clip split runs.
    assert len(audio) / RATE > whisper.CLIP_SECONDS
    assert 0.1 < np.abs(audio).max() <= 1
    language = config.string("inference.language")
    assert language == "auto" or language.split("-")[0].isalpha()


def test_read_wav_rejects_audio_that_is_not_16_khz_mono_pcm(tmp_path):
    stereo = tmp_path / "stereo.wav"
    with wave.open(str(stereo), "wb") as file:
        file.setnchannels(2)
        file.setsampwidth(2)
        file.setframerate(RATE)
        file.writeframes(b"\0" * 400)
    not_wav = tmp_path / "speech.mp3"
    not_wav.write_bytes(b"ID3" + b"\0" * 100)
    for path in (stereo, not_wav):
        with pytest.raises(ValueError, match=r"input.source: .* 16 kHz mono 16-bit PCM"):
            main_module.read_wav(path)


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


def test_nemotron_reads_560_ms_chunks_that_overlap_by_the_transform():
    def window(index):
        return nemotron.audio_window(NEMOTRON, NEMOTRON_FRONTEND, index)

    assert window(0) == (0, 48 * 160 + 200)
    assert window(1) == (49 * 160 - 256, 56 * 160 + 400)
    assert window(2) == (105 * 160 - 256, 56 * 160 + 400)
    # 2 s of audio: the first chunk, then chunks until one reads past the end.
    calls = list(nemotron.chunk_inputs(NEMOTRON, NEMOTRON_FRONTEND, 0, _noise(2.0)))
    assert len(calls) == 4
    assert {name: list(value.shape) for name, value in calls[0].items()} == {
        port["name"]: port["shape"] for port in NEMOTRON["inputs"] if port["name"] != "b00/keys"
    }


def test_nemotron_masks_the_first_chunk_and_the_unfilled_history():
    language = nemotron.language_index(PROMPTS, "de-DE")
    calls = list(nemotron.chunk_inputs(NEMOTRON, NEMOTRON_FRONTEND, language, _noise(5.0)))
    first_mask = calls[0]["subsampling_mask"].reshape(-1)
    assert np.flatnonzero(first_mask == 0).tolist() == [0, 1, 2, 32]
    assert calls[1]["subsampling_mask"].all()
    for index, call in enumerate(calls[:10]):
        bias = call["attention_bias"].reshape(7, 64)
        empty_slots = 56 - min(index * 7, 56)
        assert (bias[:, :empty_slots] == -10000).all() and (bias[:, empty_slots:] == 0).all()
    # The shorter first chunk starts with zero frames.
    assert not calls[0]["features"][0, :7].any() and calls[0]["features"][0, 7:].any()
    # Each chunk continues from the previous chunk's last frame, padded 2 left and 6 right.
    assert not calls[0]["sub0"].any()
    state = calls[1]["sub0"].reshape(-1)
    np.testing.assert_array_equal(state[2:130], calls[0]["features"][0, -1, :, 0])
    assert not state[:2].any() and not state[130:].any()
    language = calls[3]["language_one_hot"].reshape(-1)
    assert np.flatnonzero(language).tolist() == [9]


def test_nemotron_language_names_the_key_for_an_unknown_locale():
    assert nemotron.language_index(PROMPTS, "auto") == 101
    with pytest.raises(ValueError, match=r"inference.language: unknown value 'xx-XX' for nemotron"):
        nemotron.language_index(PROMPTS, "xx-XX")


def test_nemotron_feeds_each_state_output_back_to_its_input():
    outputs = {"encoded": "rows", "b00/next_keys": "keys", "b00/next_values": "values"}
    feedback = {"b00/next_keys": "b00/keys", "b00/next_values": "b00/values"}
    assert nemotron.next_states(outputs, feedback) == {"b00/keys": "keys", "b00/values": "values"}


def test_parakeet_reads_14_s_windows_every_2_s_and_decodes_their_new_rows():
    total = 20 * RATE
    assert parakeet.window_bounds(PARAKEET, 0, total) == (0, 0, 4 * RATE)
    assert parakeet.window_bounds(PARAKEET, 6, total) == (2 * RATE, 12 * RATE, 16 * RATE)
    assert parakeet.window_bounds(PARAKEET, 9, total) == (8 * RATE, 18 * RATE, 20 * RATE)
    calls = list(parakeet.encoder_calls(PARAKEET, PARAKEET_FRONTEND, _noise(20.0)))
    assert len(calls) == 10
    # Each 2 s of new audio is 25 rows of 80 ms, after the window's 10 s of history.
    assert calls[0].new_rows == slice(0, 25)
    assert calls[6].new_rows == slice(125, 150)
    # The last window ends with the audio, 2 s after its new audio starts.
    assert calls[9].new_rows == slice(125, 150)


def test_parakeet_marks_the_padding_of_a_short_window():
    call = next(parakeet.encoder_calls(PARAKEET, PARAKEET_FRONTEND, _noise(1.0)))
    features = call.inputs["features"][0, :, :, 0]
    assert features[:100].any() and not features[100:].any()
    masks = call.inputs["padding_masks"].reshape(-1)
    assert masks[:50].all() and not masks[50:704].any()
    assert masks[704:729].all() and not masks[729:1056].any()
    assert masks[1056:1069].all() and not masks[1069:].any()
    bias = call.inputs["attention_bias"].reshape(-1)
    assert not bias[:13].any() and (bias[13:] == -10000).all()
    assert call.new_rows == slice(0, 13)


def test_whisper_clips_are_30_s_and_keep_every_sample():
    audio = _noise(65.0)
    clips = whisper.split_into_clips(audio)
    assert [len(clip) / RATE for clip in clips] == [30.0, 30.0, 5.0]
    np.testing.assert_array_equal(np.concatenate(clips), audio)


@pytest.mark.parametrize(("locale", "code"), [("en-US", "en"), ("de-DE", "de"), ("auto", "auto")])
def test_whisper_takes_the_language_part_of_a_locale(locale, code):
    assert whisper.language_code(locale) == code


class _SilentAsr:
    """An ASRModel stand-in whose every stream is one piece without text, as for silence."""

    def __init__(self):
        self.requests = 0

    def stream(self, request):
        self.requests += 1
        return iter([SimpleNamespace(text="")])


def test_whisper_yields_on_silent_clips_so_the_caller_can_stop():
    transcriber = object.__new__(whisper.Whisper)
    transcriber.language, transcriber.model = "en", _SilentAsr()
    steps = transcriber.transcribe(_noise(65.0))
    assert next(steps) == ""
    steps.close()
    assert transcriber.model.requests == 1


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
