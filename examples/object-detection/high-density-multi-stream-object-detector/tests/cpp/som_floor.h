#pragma once

// Throughput floors for the DevKit's SOM. tests/python/som_floor.py holds the same floors in
// Python.

#include <cstdint>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

namespace high_density::testing {

// The e2e opens one 720p30 source this many times.
constexpr int kStreams = 20;
// A MemTotal above 8 GiB means a 16 GiB SOM, because an 8 GiB SOM cannot report more.
constexpr std::uint64_t kEightGibKb = 8ULL * 1024 * 1024;
// Aggregate received-metadata FPS for the kStreams streams.
constexpr double kAggregateFpsFloor16Gib = 520.0;
constexpr double kAggregateFpsFloor8Gib = 500.0;

// MemTotal from /proc/meminfo text.
inline std::uint64_t mem_total_kb(const std::string& meminfo) {
  std::istringstream lines(meminfo);
  std::string line;
  while (std::getline(lines, line)) {
    const auto colon = line.find(':');
    if (colon != std::string::npos && line.compare(0, colon, "MemTotal") == 0) {
      return std::stoull(line.substr(colon + 1));
    }
  }
  throw std::runtime_error("/proc/meminfo has no MemTotal line");
}

inline bool is_16_gib_som(std::uint64_t total_kb) {
  return total_kb > kEightGibKb;
}

// The aggregate and the per-stream FPS floors for the SOM.
inline std::pair<double, double> throughput_floors(bool sixteen_gib) {
  const double aggregate = sixteen_gib ? kAggregateFpsFloor16Gib : kAggregateFpsFloor8Gib;
  // A stream below half its even share is starved, which the aggregate floor cannot see.
  return {aggregate, aggregate / kStreams / 2};
}

} // namespace high_density::testing
