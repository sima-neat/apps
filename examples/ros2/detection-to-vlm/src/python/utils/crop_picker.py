"""Decide which detection is cropped for the vision-language model, and how often."""

from __future__ import annotations

from collections.abc import Iterable

from sima_examples.detection_egress import Box


class CropPicker:
    """Picks the highest-score box of one class, at most once per interval."""

    def __init__(self, class_id: int, interval_seconds: float) -> None:
        self._class_id = class_id
        self._interval_seconds = interval_seconds
        self._next_pick_at = float("-inf")

    def pick(self, boxes: Iterable[Box], now: float) -> Box | None:
        """The box to crop at `now`, in seconds, or None when no crop is due or no box has the
        class. Only a picked box starts the next interval."""
        if now < self._next_pick_at:
            return None
        candidates = (box for box in boxes if box.class_id == self._class_id)
        best = max(candidates, key=lambda box: box.score, default=None)
        if best is not None:
            self._next_pick_at = now + self._interval_seconds
        return best
