"""Contract tests for support/python/sima_examples/wav.py, the WAV reader of the speech examples.

The cases need numpy and skip where it is missing, as in the contract job.
"""

from __future__ import annotations

import sys
import wave
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

APPS_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(APPS_ROOT / "support" / "python"))

from sima_examples.wav import SAMPLE_RATE, read_wav  # noqa: E402


def write_wav(path: Path, samples: bytes, rate: int, channels: int, width: int) -> Path:
    with wave.open(str(path), "wb") as file:
        file.setnchannels(channels)
        file.setsampwidth(width)
        file.setframerate(rate)
        file.writeframes(samples)
    return path


def test_read_wav_returns_16_khz_mono_pcm_as_float32_from_minus_1_to_1(tmp_path: Path):
    pcm = np.array([0, 16384, -32768, 32767], "<i2")
    path = write_wav(tmp_path / "speech.wav", pcm.tobytes(), SAMPLE_RATE, 1, 2)
    audio = read_wav(path)
    assert audio.dtype == np.float32
    np.testing.assert_array_equal(audio, [0.0, 0.5, -1.0, 32767 / 32768])


@pytest.mark.parametrize(
    ("name", "rate", "channels", "width"),
    [
        ("stereo.wav", SAMPLE_RATE, 2, 2),
        ("44k.wav", 44100, 1, 2),
        ("8bit.wav", SAMPLE_RATE, 1, 1),
    ],
)
def test_read_wav_names_the_file_that_is_not_16_khz_mono_16_bit(
    tmp_path: Path, name, rate, channels, width
):
    path = write_wav(tmp_path / name, b"\0" * 400, rate, channels, width)
    with pytest.raises(ValueError, match=rf"input.source: .*{name} must be a 16 kHz mono 16-bit"):
        read_wav(path)


def test_read_wav_names_a_file_that_is_not_a_wav_file(tmp_path: Path):
    path = tmp_path / "speech.mp3"
    path.write_bytes(b"ID3" + b"\0" * 100)
    with pytest.raises(ValueError, match=r"input.source: .*speech.mp3 must be a 16 kHz mono"):
        read_wav(path)
