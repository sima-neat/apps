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
constexpr double kAggregateFpsFloor16Gib = 570.0;
constexpr double kAggregateFpsFloor8Gib = 500.0;

inline std::uint64_t mem_total_kb(const std::string& meminfo) {
  std::istringstream lines(meminfo);
  std::string line;
  while (std::getline(lines, line)) {
    const auto colon = line.find(':');
    if (colon != std::string::npos && line.compare(0, colon, "MemTotal") == 0) {
      std::istringstream fields(line.substr(colon + 1));
      std::uint64_t value = 0;
      if (fields >> value) {
        return value;
      }
      break;
    }
  }
  throw std::runtime_error("/proc/meminfo has no MemTotal value");
}

// The aggregate and the per-stream FPS floors for a SOM with this MemTotal.
inline std::pair<double, double> throughput_floors(std::uint64_t total_kb) {
  const double aggregate =
      total_kb > kEightGibKb ? kAggregateFpsFloor16Gib : kAggregateFpsFloor8Gib;
  // A stream below half its even share is starved, which the aggregate floor cannot see.
  return {aggregate, aggregate / kStreams / 2};
}

} // namespace high_density::testing
