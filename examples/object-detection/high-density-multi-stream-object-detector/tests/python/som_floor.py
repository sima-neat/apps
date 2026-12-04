"""Throughput floors for the DevKit. tests/cpp/som_floor.h holds the same floors in C++."""

from __future__ import annotations

# The e2e opens one 720p30 source this many times.
STREAMS = 20
# Aggregate received-metadata FPS for the STREAMS streams. One floor serves every SOM,
# because the SOM's memory does not predict this rate.
AGGREGATE_FPS_FLOOR = 520.0


def mem_total_kb(meminfo: str) -> int:
    for line in meminfo.splitlines():
        name, _, value = line.partition(":")
        if name == "MemTotal":
            fields = value.split()
            if not fields:
                break
            return int(fields[0])
    raise ValueError("/proc/meminfo has no MemTotal value")


def throughput_floors() -> tuple[float, float]:
    """Return the aggregate and the per-stream FPS floors."""
    # A stream below half its even share is starved, which the aggregate floor cannot see.
    return AGGREGATE_FPS_FLOOR, AGGREGATE_FPS_FLOOR / STREAMS / 2
