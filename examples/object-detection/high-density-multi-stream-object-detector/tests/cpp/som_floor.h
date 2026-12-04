#pragma once

// Throughput floors for the DevKit. tests/python/som_floor.py holds the same floors in
// Python.

#include <cstdint>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

namespace high_density::testing {

// The e2e opens one 720p30 source this many times.
constexpr int kStreams = 20;
// Aggregate received-metadata FPS for the kStreams streams. One floor serves every SOM,
// because the SOM's memory does not predict this rate.
constexpr double kAggregateFpsFloor = 520.0;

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

// The aggregate and the per-stream FPS floors.
inline std::pair<double, double> throughput_floors() {
  // A stream below half its even share is starved, which the aggregate floor cannot see.
  return {kAggregateFpsFloor, kAggregateFpsFloor / kStreams / 2};
}

} // namespace high_density::testing
