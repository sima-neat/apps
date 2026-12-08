"""The audio every model reads: 100 ms blocks of 16 kHz mono float32 samples from -1 to 1, from a
WAV file or from a microphone through arecord."""

from __future__ import annotations

import queue
import subprocess
import threading
import wave
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import BinaryIO

import numpy as np

SAMPLE_RATE = 16000
BLOCK_SAMPLES = SAMPLE_RATE // 10


def file_blocks(source: str, stop: threading.Event) -> Iterator[np.ndarray]:
    """The blocks of a 16 kHz mono 16-bit PCM WAV file, until it ends or `stop` is set."""
    audio = read_wav(Path(source))
    for start in range(0, len(audio), BLOCK_SAMPLES):
        if stop.is_set():
            return
        yield audio[start : start + BLOCK_SAMPLES]


def microphone_blocks(device: str, stop: threading.Event) -> Iterator[np.ndarray]:
    """The blocks arecord records from the ALSA capture device `device` until `stop` is set."""
    command = ["arecord", "-q", "-D", device, "-f", "S16_LE", "-r", str(SAMPLE_RATE), "-c", "1"]
    try:
        # Its own session keeps Ctrl-C from ending arecord before this program stops reading.
        recorder = subprocess.Popen(
            [*command, "-t", "raw", "-"], stdout=subprocess.PIPE, start_new_session=True
        )
    except FileNotFoundError:
        raise RuntimeError("input.source: arecord not found; install alsa-utils") from None
    blocks: queue.Queue[np.ndarray | None] = queue.Queue()
    # A thread empties the pipe, so no audio is lost while a model loads or decodes.
    threading.Thread(target=read_blocks, args=(recorder.stdout, blocks), daemon=True).start()
    try:
        while not stop.is_set():
            try:
                block = blocks.get(timeout=0.1)
            except queue.Empty:
                continue
            if block is None:
                raise RuntimeError(f"input.source: arecord stopped recording from {device}")
            yield block
    finally:
        recorder.terminate()
        recorder.wait()


def read_blocks(pipe: BinaryIO, blocks: queue.Queue) -> None:
    """Put each block of 16-bit samples from `pipe` on `blocks`, then None when the pipe ends."""
    while data := pipe.read(BLOCK_SAMPLES * 2):
        pcm = np.frombuffer(data[: len(data) - len(data) % 2], "<i2")
        blocks.put(pcm.astype(np.float32) / 32768)
    blocks.put(None)


def read_wav(path: Path) -> np.ndarray:
    """The samples of a 16 kHz mono 16-bit PCM WAV file, as float32 from -1 to 1."""
    try:
        with wave.open(str(path)) as file:
            layout = (file.getframerate(), file.getnchannels(), file.getsampwidth())
            pcm = np.frombuffer(file.readframes(file.getnframes()), "<i2")
    except wave.Error:  # Not a WAV file, or not PCM.
        layout = None
    if layout != (SAMPLE_RATE, 1, 2):
        raise ValueError(f"input.source: {path} must be a 16 kHz mono 16-bit PCM WAV file")
    return pcm.astype(np.float32) / 32768


class ReceivedAudio:
    """The samples read so far from `blocks`, by their position in the whole audio, without those
    the caller has dropped."""

    def __init__(self, blocks: Iterable[np.ndarray]) -> None:
        self.blocks = iter(blocks)
        self.audio = np.empty(0, np.float32)
        self.start = 0

    def read_until(self, end: int) -> int:
        """Read blocks until sample `end` has arrived or the blocks end; the samples received."""
        while self.start + len(self.audio) < end:
            block = next(self.blocks, None)
            if block is None:
                break
            self.audio = np.concatenate([self.audio, block])
        return self.start + len(self.audio)

    def samples(self, start: int, end: int) -> np.ndarray:
        return self.audio[start - self.start : end - self.start]

    def drop_before(self, position: int) -> None:
        """Forget the samples before `position`, which no later window reads."""
        if position > self.start:
            self.audio = self.audio[position - self.start :]
            self.start = position
