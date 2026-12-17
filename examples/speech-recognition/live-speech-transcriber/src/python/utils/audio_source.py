"""The audio every model reads: 100 ms blocks of 16 kHz mono float32 samples from -1 to 1, from a
WAV file or from a microphone through arecord."""

from __future__ import annotations

import queue
import subprocess
import threading
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import BinaryIO

import numpy as np
from sima_examples.wav import SAMPLE_RATE, read_wav

BLOCK_SAMPLES = SAMPLE_RATE // 10


def file_blocks(source: str, stop: threading.Event) -> Iterator[np.ndarray]:
    """The blocks of a 16 kHz mono 16-bit PCM WAV file, until it ends or `stop` is set."""
    audio = read_wav(Path(source))
    for start in range(0, len(audio), BLOCK_SAMPLES):
        if stop.is_set():
            return
        yield audio[start : start + BLOCK_SAMPLES]


def microphone_blocks(device: str, stop: threading.Event) -> MicrophoneBlocks:
    """The blocks arecord records from the ALSA capture device `device`, from now until `stop` is
    set or the blocks are closed."""
    return MicrophoneBlocks(device, stop)


class MicrophoneBlocks:
    """An iterator over the blocks of a recording that arecord starts at once, so speech during a
    model's load is kept, and that `close` ends."""

    def __init__(self, device: str, stop: threading.Event) -> None:
        self.device, self.stop = device, stop
        command = ["arecord", "-q", "-D", device, "-f", "S16_LE", "-r", str(SAMPLE_RATE), "-c", "1"]
        try:
            # Its own session keeps Ctrl-C from ending arecord before this program stops reading.
            self.recorder = subprocess.Popen(
                [*command, "-t", "raw", "-"], stdout=subprocess.PIPE, start_new_session=True
            )
        except FileNotFoundError:
            raise RuntimeError("input.source: arecord not found; install alsa-utils") from None
        self.blocks: queue.Queue[np.ndarray | None] = queue.Queue()
        # A thread empties the pipe, so no audio is lost while a model loads or decodes.
        threading.Thread(
            target=read_blocks, args=(self.recorder.stdout, self.blocks), daemon=True
        ).start()

    def __iter__(self) -> Iterator[np.ndarray]:
        return self

    def __next__(self) -> np.ndarray:
        while not self.stop.is_set():
            try:
                block = self.blocks.get(timeout=0.1)
            except queue.Empty:
                continue
            if block is None:
                raise RuntimeError(f"input.source: arecord stopped recording from {self.device}")
            return block
        raise StopIteration

    def close(self) -> None:
        """Stop recording."""
        if self.recorder.poll() is None:
            self.recorder.terminate()
        self.recorder.wait()


def read_blocks(pipe: BinaryIO, blocks: queue.Queue) -> None:
    """Put each block of 16-bit samples from `pipe` on `blocks`, then None when the pipe ends."""
    while data := pipe.read(BLOCK_SAMPLES * 2):
        pcm = np.frombuffer(data[: len(data) - len(data) % 2], "<i2")
        blocks.put(pcm.astype(np.float32) / 32768)
    blocks.put(None)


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
        """The received samples from `start` to `end`, with zeros for positions before the audio."""
        leading_zeros = max(-start, 0)
        received = self.audio[start + leading_zeros - self.start : end - self.start]
        return np.pad(received, (leading_zeros, 0))

    def drop_before(self, position: int) -> None:
        """Forget the samples before `position`, which no later window reads."""
        if position > self.start:
            self.audio = self.audio[position - self.start :]
            self.start = position
