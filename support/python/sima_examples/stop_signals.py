"""Stop an example on Ctrl-C, SIGTERM, or a dropped ssh session (SIGHUP).

Mirrors support/cpp/sima_examples/stop_signals.h.
"""

from __future__ import annotations

import signal
import threading


def stop_on_signals() -> threading.Event:
    """An event that SIGINT, SIGTERM, and SIGHUP set, and that pull loops check.

    Only a SIGHUP ignored at start stays ignored, so a `nohup` run survives a closed terminal."""
    stop = threading.Event()
    for signal_number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        if signal_number != signal.SIGHUP or signal.getsignal(signal_number) is not signal.SIG_IGN:
            signal.signal(signal_number, lambda *_: stop.set())
    return stop
