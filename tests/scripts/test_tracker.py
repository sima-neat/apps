"""ByteTrack tests shared with the multi-stream tracker's C++ unit test."""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

APPS_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(APPS_ROOT / "support" / "python"))

from sima_examples import tracker

EXPECTED_TRACKS = (
    APPS_ROOT / "examples/tracking/multi-stream-tracker/tests/common/expected_tracks.json"
)

# ByteTrack's settings, which the tests change one at a time.
BYTETRACK = {
    "high_score_threshold": 0.50,
    "low_score_threshold": 0.10,
    "new_track_threshold": 0.60,
    "match_iou_threshold": 0.20,
    "low_match_iou_threshold": 0.50,
    "max_missing_frames": 30,
    "min_confirmed_hits": 2,
    "position_noise": 0.05,
    "velocity_noise": 0.00625,
}
PERSON, CAR, TRUCK, DOG = 0, 2, 7, 16


@dataclass(frozen=True)
class Box:
    """A detection as pyneat.detections.decode_bbox_tensor returns it."""

    x1: float
    y1: float
    x2: float
    y2: float
    score: float = 0.9
    class_id: int = PERSON


def settings(class_id: int, **changes) -> tracker.ClassSettings:
    return tracker.ClassSettings(class_id=class_id, **(BYTETRACK | changes))


def make(*classes: tracker.ClassSettings) -> tracker.MultiClassTracker:
    return tracker.MultiClassTracker(list(classes))


def moving(frame: int, class_id: int = PERSON, x: float = 10.0, speed: float = 4.0,
           score: float = 0.9) -> Box:
    """A 40x80 box moving right by `speed` pixels a frame."""
    return Box(x + speed * frame, 10.0, x + speed * frame + 40.0, 90.0, score, class_id)


def test_a_moving_object_keeps_its_id():
    people = make(settings(PERSON))
    ids = [t.track_id for f in range(10) for t in people.update([moving(f)], f)]

    # Published from the second match on.
    assert len(ids) == 9
    assert set(ids) == {1}


def test_a_track_is_published_from_its_min_confirmed_hits_th_match():
    people = make(settings(PERSON, min_confirmed_hits=3))
    published = [bool(people.update([moving(f)], f)) for f in range(5)]

    assert published == [False, False, True, True, True]


def test_a_low_score_detection_does_not_recover_a_lost_track():
    people = make(settings(PERSON))
    for f in range(4):
        people.update([moving(f)], f)
    # Two frames without a detection mark the track lost.
    people.update([], 4)
    people.update([], 5)
    low = [people.update([moving(f, score=0.2)], f) for f in range(6, 9)]
    high = people.update([moving(9)], 9)

    assert low == [[], [], []]
    assert [t.track_id for t in high] == [1]


def test_each_class_tracks_only_its_own_detections():
    tracks = make(settings(PERSON), settings(CAR))
    for f in range(4):
        out = tracks.update(
            [moving(f, PERSON), moving(f, CAR, x=400.0), moving(f, TRUCK, x=700.0)], f
        )

    # The truck is not a configured class; the IDs share one counter per stream.
    assert [(t.track_id, t.class_id) for t in out] == [(1, PERSON), (2, CAR)]


def test_tracks_never_switch_class():
    tracks = make(settings(PERSON), settings(CAR), settings(TRUCK))
    seen = {}
    for f in range(60):
        # The detector flickers between classes for one object.
        flicker = (PERSON, CAR, TRUCK)[(f // 3) % 3]
        for t in tracks.update([moving(f, flicker), moving(f, PERSON, x=500.0)], f):
            assert seen.setdefault(t.track_id, t.class_id) == t.class_id


def test_short_missed_detections_keep_the_id():
    people = make(settings(PERSON, max_missing_frames=5))
    ids = set()
    for f in range(20):
        detections = [] if f in (8, 9, 10) else [moving(f, speed=8.0)]
        ids |= {t.track_id for t in people.update(detections, f)}

    assert ids == {1}


def test_a_low_score_detection_continues_but_never_starts_a_track():
    people = make(settings(PERSON))
    outs = [people.update([moving(f, score=0.2 if f in (5, 6) else 0.9)], f) for f in range(10)]
    assert [[t.track_id for t in out] for out in outs[1:]] == [[1]] * 9

    fresh = make(settings(PERSON))
    assert not any(fresh.update([moving(f, score=0.3)], f) for f in range(10))


def test_a_lost_track_expires_after_its_class_budget():
    tracks = make(settings(PERSON, max_missing_frames=3), settings(CAR, max_missing_frames=12))
    for f in range(5):
        tracks.update([moving(f, PERSON), moving(f, CAR, x=400.0)], f)
    for f in range(5, 10):
        tracks.update([], f)
    out = []
    for f in range(10, 13):
        out = tracks.update([moving(f, PERSON), moving(f, CAR, x=400.0)], f)

    ids = {t.class_id: t.track_id for t in out}
    # The car waited within its 12 frames; the person outlived its 3 and starts a new ID.
    assert ids[CAR] == 2
    assert ids[PERSON] > 2


def test_the_match_threshold_is_per_class():
    # A fast object without motion history overlaps itself by about 0.18 IoU between frames.
    def ids(threshold: float) -> set[int]:
        cars = make(settings(CAR, match_iou_threshold=threshold, min_confirmed_hits=1))
        return {t.track_id for f in range(3) for t in cars.update([moving(f, CAR, speed=28.0)], f)}

    assert ids(0.1) == {1}
    assert len(ids(0.3)) > 1


def test_the_velocity_noise_changes_the_prediction():
    def x1(velocity_noise: float) -> float:
        cars = make(settings(CAR, velocity_noise=velocity_noise))
        for f in range(6):
            out = cars.update([moving(f, CAR, speed=20.0)], f)
        return out[0].x1

    assert x1(0.05) != pytest.approx(x1(0.00625))


def test_streams_count_ids_apart():
    stream_a = make(settings(PERSON), settings(CAR))
    stream_b = make(settings(PERSON), settings(CAR))
    for f in range(4):
        a = stream_a.update([moving(f, PERSON), moving(f, CAR, x=300.0)], f)
        b = stream_b.update([moving(f, CAR, x=300.0)], f)

    assert [(t.track_id, t.class_id) for t in a] == [(1, PERSON), (2, CAR)]
    assert [(t.track_id, t.class_id) for t in b] == [(1, CAR)]


def test_linear_assignment_is_optimal():
    assert tracker.linear_assignment([[1, 2, 3], [2, 4, 6], [3, 6, 9]], 10) == [
        (0, 2),
        (1, 1),
        (2, 0),
    ]
    assert tracker.linear_assignment([[0.1, 0.2], [0.05, 0.9], [0.4, 0.3]], 1) == [(0, 1), (1, 0)]
    assert tracker.linear_assignment([[0.9]], 0.5) == []
    assert tracker.linear_assignment([], 1) == []


@pytest.mark.parametrize(
    "case", json.loads(EXPECTED_TRACKS.read_text())["cases"], ids=lambda case: case["name"]
)
def test_matches_the_expected_tracks(case):
    """Replays the recorded cases that tests/cpp/test_unit.cpp replays too, so both languages give
    the same IDs and boxes."""
    labels = (APPS_ROOT / "support" / "labels" / "coco80.txt").read_text().splitlines()
    classes = []
    for entry in case["classes"]:
        name = entry["class"]
        class_id = name if isinstance(name, int) else labels.index(name)
        classes.append(settings(class_id, **{k: v for k, v in entry.items() if k != "class"}))
    tracks = make(*classes)
    for f, (detections, expected) in enumerate(zip(case["frames"], case["expected"])):
        out = tracks.update([Box(*d[:5], class_id=d[5]) for d in detections], f)
        assert [[t.track_id, t.class_id] for t in out] == [e[:2] for e in expected], f"frame {f}"
        for t, e in zip(out, expected):
            assert (t.x1, t.y1, t.x2, t.y2) == pytest.approx(tuple(e[3:]), abs=1e-2), f"frame {f}"
