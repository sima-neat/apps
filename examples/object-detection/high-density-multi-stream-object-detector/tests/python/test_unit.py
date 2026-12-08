"""Unit tests for the high-density multi-stream object detector."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from tests.utils.config_cases import load_example_main, shipped_config

sys.path.insert(0, str(Path(__file__).resolve().parent))
from received_metadata_tracker import ReceivedMetadataTracker
from som_floor import mem_total_kb, throughput_floors

EXAMPLE_DIR = Path(__file__).resolve().parents[2]
COMMON_DIR = EXAMPLE_DIR / "src" / "common"

main_module = load_example_main(
    EXAMPLE_DIR, "high_density_multi_stream_object_detector_main"
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("filename", "streams", "fps"),
    [
        ("config.yaml", 20, 0),
        ("config-30x720p20fps.yaml", 30, 20),
        ("config-60x720p10fps.yaml", 60, 10),
    ],
)
def test_shipped_profiles_load(filename, streams, fps):
    """The checks the application leaves to its config: the values it reads are usable."""
    config = shipped_config(COMMON_DIR / filename)
    assert len(config.string_list("input.source")) == streams
    assert config.integer("input.fps") == fps
    assert (config.integer("input.width"), config.integer("input.height")) == (0, 0), (
        "RTSP streams report their own frame size"
    )
    assert config.string("input.codec") in main_module.RTSP_CODECS
    assert (EXAMPLE_DIR.parents[2] / config.string("model.labels")).is_file()
    for key in ("input.rtsp.latency_ms", "inference.max_detections",
                "inference.max_inflight_per_stream", "inference.max_inflight_total",
                "input.decoder_buffers", "inference.queue_depth", "inference.internal_queue_depth"):
        assert config.integer(key) > 0, key
    assert 0 <= config.number("inference.min_score") <= 1
    assert 0 <= config.number("inference.nms_iou") <= 1
    assert config.string("output.insight.host")


# 8388608 kB is 8 GiB. The other two values are DevKits', one per SOM.
@pytest.mark.parametrize(
    ("mem_total", "floors"),
    [
        (8_388_608, (520.0, 13.0)),
        (8_388_609, (560.0, 14.0)),
        (6_839_664, (520.0, 13.0)),
        (14_042_352, (560.0, 14.0)),
    ],
)
def test_floor_follows_the_som_memory(mem_total, floors):
    meminfo = f"MemTotal:       {mem_total} kB\nMemFree:         1048576 kB\n"
    assert throughput_floors(mem_total_kb(meminfo)) == floors


@pytest.mark.parametrize("meminfo", ["MemFree: 1048576 kB\n", "MemTotal:\n"])
def test_meminfo_without_mem_total_fails(meminfo):
    with pytest.raises(ValueError, match="/proc/meminfo has no MemTotal value"):
        mem_total_kb(meminfo)


def test_tracker_measures_one_window_after_warmup():
    tracker = ReceivedMetadataTracker(2, 1, 30.0, 90.0, 30.0, start=0.0)
    tracker.observe(0, "w0", True, 0.5)
    tracker.observe(1, "w1", True, 0.5)
    tracker.start_measurement(1.0)
    assert not tracker.observe(0, "m0", True, 30.999)
    assert tracker.stalled_streams(31.0) == [1], "stream 1 sent nothing for 30 s"
    assert tracker.observe(1, "m1", True, 31.0)
    assert (tracker.elapsed_s, tracker.measured_frames) == (30.0, [1, 1])
    assert not tracker.observe(0, "late", True, 31.5)
    assert tracker.measured_frames == [1, 1], "a frame after the window is not counted"
