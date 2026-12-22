"""Words of assets/datasets/speech/sample.wav that every scoped speech model writes the same way.

The sample joins four recordings. The models differ in punctuation and spelling, mishear a few
words, such as "Aristotle" and "wildfires", and one drops "High winds", so the phrases leave those
out. Before a model joins a test scope, check its DevKit transcript against the phrases.
"""

from __future__ import annotations

import re

# One row per recording: words from its start, its middle, and its end, in the order spoken.
SAMPLE_PHRASES = (
    ("severe weather is the generic term", "potential to cause damage", "loss of human life"),
    ("hail excessive precipitation", "severe weather as", "and cyclones"),
    (
        "philosopher",
        "that everything is made up of a mixture",
        "they were earth water air and fire",
    ),
    (
        "known about basic chemical elements",
        "gold silver and copper from antiquity",
        "with primitive tools",
    ),
)


def spoken_words(text: str) -> str:
    """`text` in lowercase without punctuation, with one space between words."""
    return " ".join(re.findall(r"[a-z0-9']+", text.lower()))


def assert_transcript_follows_sample(transcript: str) -> None:
    """Fails unless `transcript` holds every phrase of the sample, in the order spoken."""
    words = f" {spoken_words(transcript)} "
    position, previous = 0, "the start"
    for phrase in (phrase for recording in SAMPLE_PHRASES for phrase in recording):
        found = words.find(f" {phrase} ", position)
        assert found >= 0, f"missing {phrase!r} after {previous!r} in: {transcript}"
        position, previous = found + len(phrase) + 1, phrase
