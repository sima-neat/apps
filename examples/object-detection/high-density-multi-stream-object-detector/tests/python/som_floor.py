"""Throughput floors for the DevKit's SOM. tests/cpp/som_floor.h holds the same floors in C++."""

from __future__ import annotations

# MemTotal is the SOM's DRAM minus the memory the kernel reserves. An 8 GiB SOM never reads more
# than 8 GiB, and a 16 GiB SOM reads more unless it reserves over half its DRAM.
EIGHT_GIB_KB = 8 * 1024 * 1024
# Aggregate received-metadata FPS for 20 streams of one 720p30 source, per SOM memory size in GiB.
# Provisional until 30 s DevKit runs confirm them. CI's 9 s windows measured 509 to 596 FPS on
# 16 GiB SOMs and 476 to 536 FPS on 8 GiB single-DRAM SOMs.
AGGREGATE_FPS_FLOOR = {16: 550.0, 8: 500.0}


def mem_total_kb(meminfo: str) -> int | None:
    """Return MemTotal from /proc/meminfo text, or None when the text has no MemTotal line."""
    for line in meminfo.splitlines():
        name, _, value = line.partition(":")
        if name == "MemTotal":
            return int(value.split()[0])
    return None


def som_memory_gib(total_kb: int) -> int:
    return 16 if total_kb > EIGHT_GIB_KB else 8


def throughput_floors(som_gib: int, streams: int) -> tuple[float, float]:
    """Return the aggregate and the per-stream FPS floors for a SOM memory size."""
    aggregate = AGGREGATE_FPS_FLOOR[som_gib]
    # A stream below half its even share is starved. The aggregate floor cannot see that, and the
    # normal spread between streams stays above it.
    return aggregate, aggregate / streams / 2
