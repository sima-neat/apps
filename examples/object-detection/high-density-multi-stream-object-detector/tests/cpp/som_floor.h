#pragma once

// Throughput floors for the DevKit's SOM. tests/python/som_floor.py holds the same floors in
// Python.

#include <cstddef>
#include <cstdint>
#include <optional>
#include <sstream>
#include <string>
#include <utility>

namespace high_density::testing {

// MemTotal is the SOM's DRAM minus the memory the kernel reserves. An 8 GiB SOM never reads more
// than 8 GiB, and a 16 GiB SOM reads more unless it reserves over half its DRAM.
constexpr std::uint64_t kEightGibKb = 8ULL * 1024 * 1024;
// Aggregate received-metadata FPS for 20 streams of one 720p30 source, per SOM memory size.
// Provisional until 30 s DevKit runs confirm them. CI's 9 s windows measured 509 to 596 FPS on
// 16 GiB SOMs and 476 to 536 FPS on 8 GiB single-DRAM SOMs.
constexpr double kAggregateFpsFloor16Gib = 550.0;
constexpr double kAggregateFpsFloor8Gib = 500.0;

// MemTotal from /proc/meminfo text, or nullopt when the text has no MemTotal line.
inline std::optional<std::uint64_t> mem_total_kb(const std::string& meminfo) {
  std::istringstream lines(meminfo);
  std::string line;
  while (std::getline(lines, line)) {
    const auto colon = line.find(':');
    if (colon != std::string::npos && line.compare(0, colon, "MemTotal") == 0) {
      return std::stoull(line.substr(colon + 1));
    }
  }
  return std::nullopt;
}

inline int som_memory_gib(std::uint64_t total_kb) {
  return total_kb > kEightGibKb ? 16 : 8;
}

// The aggregate and the per-stream FPS floors for a SOM memory size.
inline std::pair<double, double> throughput_floors(int som_gib, std::size_t streams) {
  const double aggregate = som_gib == 16 ? kAggregateFpsFloor16Gib : kAggregateFpsFloor8Gib;
  // A stream below half its even share is starved. The aggregate floor cannot see that, and the
  // normal spread between streams stays above it.
  return {aggregate, aggregate / static_cast<double>(streams) / 2};
}

} // namespace high_density::testing
