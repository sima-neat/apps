#ifndef PCIE_HIGH_DENSITY_STALL_TRACKER_H
#define PCIE_HIGH_DENSITY_STALL_TRACKER_H

#include <chrono>
#include <cstdint>

namespace pcie_high_density {

// One tracker per stream. `results` counts arrivals, including results the dispatcher later
// drops; work is frames awaiting a result or continued input.
class StallTracker {
public:
  using clock = std::chrono::steady_clock;

  // Returns true once the card has returned no result for `timeout` while work
  // is outstanding.
  bool update(std::uint64_t results, bool work_outstanding, clock::time_point now,
              std::chrono::milliseconds timeout) {
    if (!initialized_) {
      initialized_ = true;
      last_progress_ = now;
      last_returned_ = results;
    }

    const bool made_progress = results != last_returned_;

    // Hold the clock while results arrive or nothing is outstanding, so the deadline starts
    // when work resumes and idle time never counts.
    if (made_progress || !work_outstanding) {
      last_returned_ = results;
      last_progress_ = now;
      return false;
    }

    return (now - last_progress_) >= timeout;
  }

  // How long the currently-outstanding work has gone without a result.
  clock::duration stalled_for(clock::time_point now) const {
    return now - last_progress_;
  }

private:
  bool initialized_ = false;
  clock::time_point last_progress_{};
  std::uint64_t last_returned_ = 0;
};

} // namespace pcie_high_density

#endif // PCIE_HIGH_DENSITY_STALL_TRACKER_H
