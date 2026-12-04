"""One VLM description per track, fetched from a GenAI server over HTTP.

The server holds the vision-language model in its own process: Core refuses a second MLA
handle, so a `VisionLanguageModel` cannot be built beside the detector's `Model` (#805).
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
from queue import Empty, Full, Queue

import cv2
import numpy as np

WORKER_POLL_SECONDS = 0.2


@dataclass(frozen=True)
class DescriberOptions:
    host: str
    port: int
    model: str
    system_prompt: str
    user_prompt: str
    max_tokens: int
    timeout_seconds: float
    max_pending_requests: int
    interval_seconds: float
    cache_tracks: int


class TrackDescriber:
    """Describes each track once. `wants()` then `request()` from the pull loop, and
    `descriptions()` for the message; the HTTP request itself runs on the worker thread."""

    def __init__(self, options: DescriberOptions) -> None:
        self._options = options
        self._queue: Queue[tuple[int, np.ndarray]] = Queue(maxsize=options.max_pending_requests)
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._descriptions: OrderedDict[int, str] = OrderedDict()
        self._requested: set[int] = set()
        self._failures = 0
        self._last_request_at = 0.0
        self._worker = threading.Thread(target=self._run, name="track-describer", daemon=True)

    @property
    def url(self) -> str:
        return f"http://{self._options.host}:{self._options.port}/v1/chat/completions"

    @property
    def failures(self) -> int:
        with self._lock:
            return self._failures

    def start(self) -> None:
        self._worker.start()

    def close(self) -> None:
        self._stop.set()
        self._worker.join(timeout=self._options.timeout_seconds + WORKER_POLL_SECONDS)

    def wants(self, track_id: int) -> bool:
        """Whether this track still needs a description, and whether the interval allows one.
        Asked before cropping, so a frame of known tracks costs no pixels."""
        with self._lock:
            if track_id in self._requested:
                return False
            return time.monotonic() - self._last_request_at >= self._options.interval_seconds

    def request(self, track_id: int, crop: np.ndarray) -> None:
        with self._lock:
            if track_id in self._requested:
                return
            self._requested.add(track_id)
            self._last_request_at = time.monotonic()
        try:
            self._queue.put_nowait((track_id, crop))
        except Full:
            # The track is asked for again on a later frame, once the worker has drained one.
            with self._lock:
                self._requested.discard(track_id)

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
                with self._lock:
                    self._failures += 1
                    self._requested.discard(track_id)
                text = ""
            finally:
                self._queue.task_done()
            if text:
                self._remember(track_id, text)

    def _remember(self, track_id: int, text: str) -> None:
        with self._lock:
            self._descriptions[track_id] = text
            while len(self._descriptions) > self._options.cache_tracks:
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
        with urllib.request.urlopen(request, timeout=self._options.timeout_seconds) as response:
            payload = json.load(response)
        return str(payload["choices"][0]["message"]["content"]).strip()
