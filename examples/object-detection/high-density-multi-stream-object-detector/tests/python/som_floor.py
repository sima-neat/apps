"""Throughput floors for the DevKit's SOM. tests/cpp/som_floor.h holds the same floors in C++."""

from __future__ import annotations

# The e2e opens one 720p30 source this many times.
STREAMS = 20
# A MemTotal above 8 GiB means a 16 GiB SOM, because an 8 GiB SOM cannot report more.
EIGHT_GIB_KB = 8 * 1024 * 1024
# Aggregate received-metadata FPS for the STREAMS streams.
AGGREGATE_FPS_FLOOR_16_GIB = 520.0
AGGREGATE_FPS_FLOOR_8_GIB = 500.0


def mem_total_kb(meminfo: str) -> int:
    """Return MemTotal from /proc/meminfo text."""
    for line in meminfo.splitlines():
        name, _, value = line.partition(":")
        if name == "MemTotal":
            return int(value.split()[0])
    raise ValueError("/proc/meminfo has no MemTotal line")


def is_16_gib_som(total_kb: int) -> bool:
    return total_kb > EIGHT_GIB_KB


def throughput_floors(sixteen_gib: bool) -> tuple[float, float]:
    """Return the aggregate and the per-stream FPS floors for the SOM."""
    aggregate = AGGREGATE_FPS_FLOOR_16_GIB if sixteen_gib else AGGREGATE_FPS_FLOOR_8_GIB
    # A stream below half its even share is starved, which the aggregate floor cannot see.
    return aggregate, aggregate / STREAMS / 2
