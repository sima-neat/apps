"""Unit tests for the speech transcriber: the shipped config and WAV file, Whisper's language-label
file, and the parts that run without a model: the clips, the language check, and the requests."""

from __future__ import annotations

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
WHISPER_LANGUAGES = APPS_ROOT / "support" / "labels" / "whisper_languages.txt"
# The <|xx|> tokens 50259 to 50357 of devkit/tokenizer.json in whisper-small, whisper-medium, and
# whisper-large-v3-turbo, in token order.
WHISPER_CODES = (
    "en zh de es ru ko fr ja pt tr pl ca nl ar sv it id hi fi vi he uk el ms cs ro da hu ta no th "
    "ur hr bg lt la mi ml cy sk te fa lv bn sr az sl kn et mk br eu is hy ne mn bs kk sq sw gl mr "
    "pa si km sn yo so af oc ka be tg sd gu am yi lo uz fo ht ps tk nn mt sa lb my bo tl mg as tt "
    "haw ln ha ba jw su"
).split()

main_module = load_example_main(EXAMPLE_DIR, "speech_transcriber_main")

# load_example_main put the example's src/python, and with it utils, on the path.
from utils import whisper

pytestmark = pytest.mark.unit

RATE = main_module.SAMPLE_RATE


def _noise(seconds: float) -> np.ndarray:
    return np.random.default_rng(1).normal(0, 0.1, int(seconds * RATE)).astype(np.float32)


def test_shipped_config_names_whisper_and_a_readable_wav():
    config = main_module.Config.load(COMMON_DIR / "config.yaml")
    model_path = COMMON_DIR / config.string("model.path")
    assert model_path.name == "whisper-small-a16w8"
    # The packaged path reaches prebuilt-apps/models from the config file.
    # normpath keeps a models folder that is a symbolic link.
    assert Path(os.path.normpath(model_path)).is_relative_to(APPS_ROOT / "models")
    audio = main_module.read_wav(APPS_ROOT / config.string("input.source"))
    # Longer than one 30 s Whisper clip.
    assert len(audio) > whisper.CLIP_SAMPLES
    assert 0.1 < np.abs(audio).max() <= 1
    assert main_module.whisper_language(config) == config.string("inference.language")
    assert config.choice("inference.task", main_module.TASKS) == pyneat.ASRTask.Transcribe


def test_whisper_language_file_lists_the_tokenizer_codes_then_auto():
    lines = WHISPER_LANGUAGES.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 100 and len(set(lines)) == 100
    assert lines[:99] == WHISPER_CODES and lines[-1] == "auto"


def _language_config(tmp_path: Path, language: str) -> main_module.Config:
    path = tmp_path / "config.yaml"
    path.write_text(f"inference:\n  language: {language!r}\n", encoding="utf-8")
    return main_module.Config.load(path)


@pytest.mark.parametrize("language", ["cy", "auto"])
def test_whisper_language_is_a_label_of_whispers_file(tmp_path, language):
    assert main_module.whisper_language(_language_config(tmp_path, language)) == language
    assert language in main_module.load_labels(WHISPER_LANGUAGES)


@pytest.mark.parametrize("language", ["fr-CA", "nah", "N/A"])
def test_whisper_language_names_the_key_and_the_file_for_an_unknown_language(tmp_path, language):
    with pytest.raises(
        ValueError,
        match=rf"inference.language: unknown value '{language}' for whisper "
        r"\(expected a label from support/labels/whisper_languages.txt\)",
    ):
        main_module.whisper_language(_language_config(tmp_path, language))


def _noise_with_gaps(seconds: float, gap_ends: list[float]) -> np.ndarray:
    """Noise with a silent 100 ms step ending at each of `gap_ends`, in seconds."""
    audio = _noise(seconds)
    for end in gap_ends:
        audio[round((end - 0.1) * RATE) : round(end * RATE)] = 0
    return audio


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


def _run_main(tmp_path, monkeypatch, audio: np.ndarray, language: str, task: str, model=None):
    """Run main on `audio` with an ASRModel stand-in, and return the stand-in."""
    wav = tmp_path / "speech.wav"
    with wave.open(str(wav), "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(RATE)
        file.writeframes((audio * 32767).astype("<i2").tobytes())
    config = tmp_path / "config.yaml"
    config.write_text(
        f"model:\n  path: unused\ninput:\n  source: {str(wav)!r}\n"
        f"inference:\n  language: {language!r}\n  task: {task}\n",
        encoding="utf-8",
    )
    model = model or _CountingAsr()
    monkeypatch.setattr(pyneat.genai, "ASRModel", lambda path: model)
    monkeypatch.setattr(main_module, "stop_on_signals", threading.Event)
    # main replaces sys.stdout; monkeypatch puts it back.
    monkeypatch.setattr(main_module.sys, "stdout", main_module.sys.stdout)
    assert main_module.main(["--config", str(config)]) == 0
    return model


def test_each_pieces_words_are_printed_before_the_next_piece_is_read(
    tmp_path, monkeypatch, capfd
):
    """A run that printed the whole transcript at the end would pass a test that reads stdout
    after it exits. This one reads stdout from inside the model, between its pieces."""
    printed_between_pieces = []

    class _PausingAsr:
        def stream(self, request):
            yield SimpleNamespace(text=" Severe weather")
            # main asked for the next piece, so the first piece's words must be out already.
            printed_between_pieces.append(capfd.readouterr().out)
            yield SimpleNamespace(text=" is the generic term")

    _run_main(tmp_path, monkeypatch, _noise_with_gaps(2.0, []), "en", "transcribe", _PausingAsr())
    assert len(printed_between_pieces) == 1
    assert printed_between_pieces[0].endswith("\nSevere weather")
    assert capfd.readouterr().out.startswith(" is the generic term\ntranscribed in ")


def test_whisper_sends_no_request_for_silence(tmp_path, monkeypatch):
    silence = np.zeros(65 * RATE, np.float32)
    assert _run_main(tmp_path, monkeypatch, silence, "en", "transcribe").requests == 0


@pytest.mark.parametrize(
    ("task", "asr_task"),
    [("transcribe", pyneat.ASRTask.Transcribe), ("translate", pyneat.ASRTask.Translate)],
)
def test_whisper_requests_carry_each_clip_the_language_label_and_the_task(
    tmp_path, monkeypatch, capfd, task, asr_task
):
    # jw is Whisper's own code for Javanese, which ISO spells jv.
    model = _run_main(tmp_path, monkeypatch, _noise_with_gaps(40.0, [30.0]), "jw", task)
    assert model.languages == ["jw", "jw"]
    assert model.tasks == [asr_task, asr_task]
    assert model.audio_samples == [30 * RATE, 10 * RATE]
    # The text of each clip streams onto one line.
    assert "clip1 clip2\ntranscribed in " in capfd.readouterr().out
