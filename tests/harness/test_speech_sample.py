"""The shared transcript check accepts what the speech models write and rejects lost speech."""

from __future__ import annotations

import pytest

from tests.utils.speech_sample import SAMPLE_PHRASES, assert_transcript_follows_sample

pytestmark = pytest.mark.unit

# The two DevKit transcripts that differ most from the recording, split at its four recordings.
WHISPER_SMALL = (
    "Severe weather is the generic term for any dangerous weather phenomenon with the potential "
    "to cause damage, serious, social disruption, or loss of human life.",
    "High winds, hail, excessive precipitation, and wildfires are forms and effects of severe "
    "weather as are thunderstorms, tornadoes, water, spouts, and cyclones.",
    "Earth-soddle, philosopher theorized that everything is made up of a mixture of one or more "
    "four elements. They were earth, water, air, and fire.",
    "People I've known about basic chemical elements such as gold, silver and copper from "
    "antiquity as these can all be discovered in nature in native form and are relatively "
    "simple to mine with primitive tools.",
)
NEMOTRON_80MS = (
    "Severe weather is the generic term for any dangerous weather phenomenon with the potential "
    "to cause damage, serious, social disruption, or loss of human life,",
    "hail excessive precipitation, and welfare forms and affect sub severe weather, as our "
    "thunderstorms tornadoes, water spounce, and cyclones.",
    "Aristotle philosopher theorized that everything is made up of a mixture of one or more or "
    "four elements they were earth, water, air, and fire.",
    "People have known about basic chemical elements such as gold, silver, and copper from "
    "antiquity, as these can all be discovered in nature in native form and are relatively "
    "simple to mind with primitive tools.",
)
TRANSCRIPTS = pytest.mark.parametrize(
    "recordings", [WHISPER_SMALL, NEMOTRON_80MS], ids=["whisper-small", "nemotron-80ms"]
)


@TRANSCRIPTS
def test_a_devkit_transcript_passes(recordings):
    assert_transcript_follows_sample(" ".join(recordings))


def test_the_spelling_the_readme_gives_passes():
    assert_transcript_follows_sample(" ".join(WHISPER_SMALL).replace("theorized", "theorised"))


@TRANSCRIPTS
@pytest.mark.parametrize("lost", range(len(SAMPLE_PHRASES)))
def test_a_transcript_without_one_recording_fails_with_its_first_phrase(recordings, lost):
    kept = [text for index, text in enumerate(recordings) if index != lost]

    with pytest.raises(AssertionError, match=f"missing '{SAMPLE_PHRASES[lost][0]}'"):
        assert_transcript_follows_sample(" ".join(kept))


@TRANSCRIPTS
def test_a_transcript_cut_before_the_end_of_a_recording_fails_with_the_end_phrase(recordings):
    cut = " ".join(recordings).rsplit(" with primitive tools", 1)[0]

    with pytest.raises(AssertionError, match="missing 'with primitive tools'"):
        assert_transcript_follows_sample(cut)


@TRANSCRIPTS
def test_recordings_out_of_order_fail(recordings):
    swapped = " ".join((recordings[1], recordings[0], *recordings[2:]))

    with pytest.raises(AssertionError, match="missing 'hail excessive precipitation' after"):
        assert_transcript_follows_sample(swapped)


@TRANSCRIPTS
def test_a_transcript_missing_a_middle_phrase_fails(recordings):
    dropped = " ".join(recordings).replace("potential to cause damage", "potential to cause harm")

    with pytest.raises(AssertionError, match="missing 'potential to cause damage' after"):
        assert_transcript_follows_sample(dropped)


def test_word_boundaries_reject_partial_word_matches():
    pluralized = " ".join(WHISPER_SMALL).replace("philosopher", "philosophers")

    with pytest.raises(AssertionError, match="missing 'philosopher' after"):
        assert_transcript_follows_sample(pluralized)
