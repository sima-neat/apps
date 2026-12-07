"""One VLM description per track, fetched from a GenAI server over HTTP.

The server holds the vision-language model in its own process: a GenAI model cannot be built
beside the detector's `Model` (core#1564).
"""

from __future__ import annotations

import base64
import json
import threading
import time
import urllib.error
import urllib.request
from collections import OrderedDict
from dataclasses import dataclass
from queue import Empty, Queue

import cv2
import numpy as np

WORKER_POLL_SECONDS = 0.2
# Longest wait for one description.
REQUEST_TIMEOUT_SECONDS = 30.0
# Descriptions kept, and failed tracks remembered, which bounds a run that never ends.
CACHE_ENTRIES = 256
# Requests one track may fail before it is left with its plain label.
MAX_ATTEMPTS = 3


@dataclass(frozen=True)
class DescriberOptions:
    host: str
    port: int
    model: str
    system_prompt: str
    user_prompt: str
    max_tokens: int
    max_pending_descriptions: int
    interval_seconds: float


class TrackDescriber:
    """Describes each track once. `wants()` then `request()` from the pull loop, and
    `descriptions()` for the message; the HTTP request itself runs on the worker thread."""

    def __init__(self, options: DescriberOptions) -> None:
        self._options = options
        self._queue: Queue[tuple[int, np.ndarray]] = Queue(maxsize=options.max_pending_descriptions)
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._descriptions: OrderedDict[int, str] = OrderedDict()
        self._requested: set[int] = set()
        self._attempts: OrderedDict[int, int] = OrderedDict()
        self._failures = 0
        self._outstanding = 0
        self._described = 0
        self._last_request_at = 0.0
        self._worker = threading.Thread(target=self._run, name="track-describer", daemon=True)

    @property
    def url(self) -> str:
        return f"http://{self._options.host}:{self._options.port}/v1/chat/completions"

    @property
    def failures(self) -> int:
        with self._lock:
            return self._failures

    @property
    def described(self) -> int:
        """Descriptions the server returned. Counted here rather than from the cache, which
        CACHE_ENTRIES bounds, and a track asked about again after eviction counts again."""
        with self._lock:
            return self._described

    def failed_attempts(self, track_id: int) -> int:
        """Requests for this track that failed. The pull loop asks about the tracks with the
        fewest first, so one that keeps failing does not take the turn of the rest."""
        with self._lock:
            return self._attempts.get(track_id, 0)

    def start(self) -> None:
        self._worker.start()

    def close(self) -> None:
        self._stop.set()
        self._worker.join(timeout=REQUEST_TIMEOUT_SECONDS + WORKER_POLL_SECONDS)

    def wants(self, track_id: int) -> bool:
        """Whether this track still needs a description, and whether the limit and the interval
        allow one. Asked before cropping, so a frame of known tracks costs no pixels."""
        with self._lock:
            return self._admits(track_id)

    def request(self, track_id: int, crop: np.ndarray) -> None:
        """Queue one description. The limit and the interval are rechecked under the lock, so
        several new tracks in one frame cannot enqueue past either."""
        with self._lock:
            if not self._admits(track_id):
                return
            self._requested.add(track_id)
            self._last_request_at = time.monotonic()
            self._outstanding += 1
            self._queue.put_nowait((track_id, crop))

    def _admits(self, track_id: int) -> bool:
        """Caller holds the lock. A request counts against the limit from the moment it is queued
        until the worker has finished it, since a crop taken off the queue still holds the MLA."""
        if track_id in self._requested:
            return False
        if self._outstanding >= self._options.max_pending_descriptions:
            return False
        return time.monotonic() - self._last_request_at >= self._options.interval_seconds

    def descriptions(self) -> dict[int, str]:
        with self._lock:
            return dict(self._descriptions)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                track_id, crop = self._queue.get(timeout=WORKER_POLL_SECONDS)
            except Empty:
                continue
            try:
                text = self._describe(crop)
            except (OSError, urllib.error.URLError, TimeoutError, ValueError, KeyError):
                # A description is optional: the track keeps its plain label and the run goes on.
                self._failed(track_id)
            else:
                self._remember(track_id, text)
            finally:
                with self._lock:
                    self._outstanding -= 1
                self._queue.task_done()

    def _failed(self, track_id: int) -> None:
        """Free the track for another request until it has failed MAX_ATTEMPTS times. After that
        it stays reserved until CACHE_ENTRIES failed tracks newer than it push its count out."""
        with self._lock:
            self._failures += 1
            attempts = self._attempts.pop(track_id, 0) + 1
            self._attempts[track_id] = attempts
            if attempts < MAX_ATTEMPTS:
                self._requested.discard(track_id)
            while len(self._attempts) > CACHE_ENTRIES:
                forgotten, count = self._attempts.popitem(last=False)
                # Only a track that gave up holds its reservation for this reason.
                if count >= MAX_ATTEMPTS:
                    self._requested.discard(forgotten)

    def _remember(self, track_id: int, text: str) -> None:
        with self._lock:
            self._descriptions[track_id] = text
            self._described += 1
            self._attempts.pop(track_id, None)
            while len(self._descriptions) > CACHE_ENTRIES:
                evicted, _ = self._descriptions.popitem(last=False)
                self._requested.discard(evicted)

    def _describe(self, crop: np.ndarray) -> str:
        encoded, jpeg = cv2.imencode(".jpg", cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
        if not encoded:
            raise ValueError("the track crop did not encode as JPEG")
        image = base64.b64encode(jpeg.tobytes()).decode("ascii")
        body = {
            "model": self._options.model,
            "max_tokens": self._options.max_tokens,
            "messages": [
                {"role": "system", "content": self._options.system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image}"}},
                        {"type": "text", "text": self._options.user_prompt},
                    ],
                },
            ],
        }
        request = urllib.request.Request(
            self.url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
            payload = json.load(response)
        text = str(payload["choices"][0]["message"]["content"]).strip()
        if not text:
            raise ValueError("the server returned an empty description")
        return text
