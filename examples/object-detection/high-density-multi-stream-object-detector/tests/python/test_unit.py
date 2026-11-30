"""Unit tests for the high-density multi-stream object detector."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from tests.utils.config_cases import load_example_main

sys.path.insert(0, str(Path(__file__).resolve().parent))
from som_floor import mem_total_kb, som_memory_gib, throughput_floors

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
    config = main_module.Config.load(COMMON_DIR / filename)
    assert len(config.string_list("input.source")) == streams
    assert config.integer("input.fps") == fps
    assert (config.integer("input.width"), config.integer("input.height")) == (0, 0), (
        "RTSP streams report their own frame size"
    )
    assert config.string("input.codec") in main_module.RTSP_CODECS
    assert (EXAMPLE_DIR.parents[2] / config.string("model.labels")).is_file()
    for key in ("input.rtsp.latency_ms", "inference.max_detections",
                "inference.max_inflight_per_stream", "inference.max_inflight_total",
                "app.decoder_buffers", "app.queue_depth", "app.internal_queue_depth"):
        assert config.integer(key) > 0, key
    assert 0 <= config.number("inference.min_score") <= 1
    assert 0 <= config.number("inference.nms_iou") <= 1
    assert config.string("output.insight.host")


# MemTotal values below each SOM's DRAM size, as the kernel reserves part of it.
@pytest.mark.parametrize(
    ("mem_total", "som_gib", "aggregate", "per_stream"),
    [
        (15_728_640, 16, 550.0, 13.75),
        (8_388_609, 16, 550.0, 13.75),
        (8_388_608, 8, 500.0, 12.5),
        (7_340_032, 8, 500.0, 12.5),
    ],
)
def test_floor_follows_the_som_memory(mem_total, som_gib, aggregate, per_stream):
    meminfo = f"MemTotal:       {mem_total} kB\nMemFree:         1048576 kB\n"
    assert som_memory_gib(mem_total_kb(meminfo)) == som_gib
    assert throughput_floors(som_gib, 20) == (aggregate, per_stream)


def test_unknown_som_memory_gives_no_size():
    """Without MemTotal the e2e fails instead of guessing a floor."""
    assert mem_total_kb("MemFree:         1048576 kB\n") is None
