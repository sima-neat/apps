// Copyright 2026 SiMa Technologies, Inc.
// SPDX-License-Identifier: Apache-2.0

// The frames one stream sent to the card that still wait for their result.

#pragma once

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <unordered_map>

namespace pcie_high_density {

struct FrameContext {
  std::uint64_t identifier = 0;
  std::uint32_t frame_id = 0;
  std::int64_t pts_ns = -1;
  std::int64_t dts_ns = -1;
  std::int64_t duration_ns = -1;
  std::chrono::steady_clock::time_point admitted_at;
};

// Thread-safe: the stream's input probe admits, its result handler takes, the main loop expires.
class FrameTracker {
public:
  explicit FrameTracker(std::size_t capacity) : capacity_(capacity) {}

  // How many of the oldest frames were dropped to stay within the capacity, or nothing when
  // frame_id is already waiting.
  std::optional<std::size_t> admit(const FrameContext& frame) {
    std::lock_guard lock(mutex_);
    if (!frames_.emplace(frame.frame_id, frame).second) {
      return std::nullopt;
    }
    std::size_t dropped = 0;
    while (frames_.size() > capacity_) {
      frames_.erase(
          std::min_element(frames_.begin(), frames_.end(), [](const auto& lhs, const auto& rhs) {
            return lhs.second.admitted_at < rhs.second.admitted_at;
          }));
      ++dropped;
    }
    return dropped;
  }

  // The waiting frame with this frame_id and identifier, removed from the tracker.
  std::optional<FrameContext> take(std::uint32_t frame_id, std::uint64_t identifier) {
    std::lock_guard lock(mutex_);
    const auto found = frames_.find(frame_id);
    if (found == frames_.end() || found->second.identifier != identifier) {
      return std::nullopt;
    }
    FrameContext frame = found->second;
    frames_.erase(found);
    return frame;
  }

  // Removes the frames admitted more than `timeout` before `now` and returns how many.
  std::size_t expire(std::chrono::steady_clock::time_point now,
                     std::chrono::steady_clock::duration timeout) {
    std::lock_guard lock(mutex_);
    return std::erase_if(
        frames_, [&](const auto& entry) { return now - entry.second.admitted_at > timeout; });
  }

  std::size_t outstanding() const {
    std::lock_guard lock(mutex_);
    return frames_.size();
  }

private:
  const std::size_t capacity_;
  mutable std::mutex mutex_;
  std::unordered_map<std::uint32_t, FrameContext> frames_;
};

} // namespace pcie_high_density
