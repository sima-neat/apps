"""The shared transcript check accepts what the speech models write and rejects lost speech."""

from __future__ import annotations

import pytest

from tests.utils.speech_sample import SAMPLE_PHRASES, assert_transcript_follows_sample

pytestmark = pytest.mark.unit

# The four recordings as one model writes them, with its own punctuation and capitals.
RECORDINGS = (
    "Severe weather is the generic term for any dangerous weather phenomenon with the potential "
    "to cause damage, serious, social disruption, or loss of human life.",
    "High winds, hail excessive precipitation, and wildfires are forms and effects of severe "
    "weather, as are thunderstorms tornadoes, water spouts, and cyclones.",
    "Aristotle, a philosopher, theorized that everything is made up of a mixture of one or more "
    "four elements. They were earth, water, air, and fire.",
    "People I've known about basic chemical elements such as gold, silver and copper from "
    "antiquity as these can all be discovered in nature and are simple to mine with primitive "
    "tools.",
)


def test_a_transcript_passes_whatever_its_punctuation_and_capitals():
    assert_transcript_follows_sample(" ".join(RECORDINGS))


@pytest.mark.parametrize("lost", range(len(RECORDINGS)))
def test_a_transcript_without_one_recording_fails_with_its_first_phrase(lost):
    kept = [text for index, text in enumerate(RECORDINGS) if index != lost]

    with pytest.raises(AssertionError, match=f"missing '{SAMPLE_PHRASES[lost][0]}'"):
        assert_transcript_follows_sample(" ".join(kept))


def test_a_transcript_cut_before_the_end_of_a_recording_fails_with_the_end_phrase():
    cut = " ".join(RECORDINGS).replace(" with primitive tools.", "")

    with pytest.raises(AssertionError, match="missing 'with primitive tools'"):
        assert_transcript_follows_sample(cut)


def test_recordings_out_of_order_fail():
    swapped = " ".join((RECORDINGS[1], RECORDINGS[0], *RECORDINGS[2:]))

    with pytest.raises(AssertionError, match="missing 'hail excessive precipitation' after"):
        assert_transcript_follows_sample(swapped)
