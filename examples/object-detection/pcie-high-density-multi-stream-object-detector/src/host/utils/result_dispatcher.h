// Copyright 2026 SiMa Technologies, Inc.
// SPDX-License-Identifier: Apache-2.0

// A worker thread that handles queued results in order, so GStreamer callbacks never wait on it.

#pragma once

#include <condition_variable>
#include <cstddef>
#include <deque>
#include <functional>
#include <mutex>
#include <optional>
#include <thread>
#include <utility>

namespace pcie_high_density {

template <typename Item> class ResultDispatcher {
public:
  using Handler = std::function<void(Item)>;

  // `handle` runs on the worker for each item. A full queue passes its oldest item to `discard`.
  ResultDispatcher(std::size_t capacity, Handler handle, Handler discard)
      : capacity_(capacity), handle_(std::move(handle)), discard_(std::move(discard)),
        worker_([this] { run(); }) {}

  ~ResultDispatcher() {
    stop();
  }

  ResultDispatcher(const ResultDispatcher&) = delete;
  ResultDispatcher& operator=(const ResultDispatcher&) = delete;

  // False once stop() has begun, and the item is not handled.
  bool enqueue(Item item) {
    std::optional<Item> dropped;
    {
      std::lock_guard lock(mutex_);
      if (stopping_) {
        return false;
      }
      if (queue_.size() == capacity_) {
        dropped = std::move(queue_.front());
        queue_.pop_front();
      }
      queue_.push_back(std::move(item));
    }
    if (dropped) {
      discard_(std::move(*dropped));
    }
    ready_.notify_one();
    return true;
  }

  // Handles every item already queued, then joins the worker.
  void stop() {
    {
      std::lock_guard lock(mutex_);
      if (!worker_.joinable()) {
        return;
      }
      stopping_ = true;
    }
    ready_.notify_one();
    worker_.join();
  }

  std::size_t pending() const {
    std::lock_guard lock(mutex_);
    return queue_.size();
  }

private:
  void run() {
    while (true) {
      Item item;
      {
        std::unique_lock lock(mutex_);
        ready_.wait(lock, [this] { return stopping_ || !queue_.empty(); });
        if (queue_.empty()) {
          return;
        }
        item = std::move(queue_.front());
        queue_.pop_front();
      }
      handle_(std::move(item));
    }
  }

  const std::size_t capacity_;
  const Handler handle_;
  const Handler discard_;
  mutable std::mutex mutex_;
  std::condition_variable ready_;
  std::deque<Item> queue_;
  bool stopping_ = false;
  // Last, so the worker starts after every member it uses exists.
  std::thread worker_;
};

} // namespace pcie_high_density
