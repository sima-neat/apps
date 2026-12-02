// Per-class ByteTrack tracker, one set per stream. Mirrors utils/tracker.py, so both languages
// give the same track IDs and boxes to the same detections.

#pragma once

#include "neat.h"

#include <memory>
#include <utility>
#include <vector>

namespace multi_stream_tracker {

// Tracker settings for one detection class, as app.tracking.classes sets them. Doubles, as
// Python reads them, so a score at a threshold falls on the same side in both.
struct ClassSettings {
  int class_id = -1;
  double high_score_threshold = 0.0;    // Score that lets a detection continue or start matching.
  double low_score_threshold = 0.0;     // Lower scores only keep an active track alive.
  double new_track_threshold = 0.0;     // Score an unmatched detection needs to start a track.
  double match_iou_threshold = 0.0;     // Overlap a high-score detection needs with a track.
  double low_match_iou_threshold = 0.0; // Overlap a low-score detection needs with a track.
  int max_missing_frames = 0;           // Frames a lost track waits to be matched again.
  int min_confirmed_hits = 0;           // Matches before a track is published.
  double position_noise = 0.0;          // Kalman position noise, relative to box height.
  double velocity_noise = 0.0;          // Kalman velocity noise, relative to box height.
};

// A published track: its ID and its filtered box.
struct TrackedDetection {
  int track_id = 0;
  float x1 = 0.0f;
  float y1 = 0.0f;
  float x2 = 0.0f;
  float y2 = 0.0f;
  float score = 0.0f;
  int class_id = -1;
};

// Minimum-cost assignment (Hungarian); pairs whose cost exceeds `max_cost` are dropped.
std::vector<std::pair<int, int>> linear_assignment(const std::vector<std::vector<double>>& cost,
                                                   double max_cost);

// ByteTrack for one class. Track IDs come from a counter the class trackers of one stream share.
class ByteTracker {
public:
  ByteTracker(ClassSettings settings, std::shared_ptr<int> next_track_id);
  ~ByteTracker();

  ByteTracker(ByteTracker&&) noexcept;
  ByteTracker& operator=(ByteTracker&&) noexcept;
  ByteTracker(const ByteTracker&) = delete;
  ByteTracker& operator=(const ByteTracker&) = delete;

  // Matches the class's detections of frame `frame_index` and returns the confirmed tracks it
  // updated or started, ordered by track ID.
  std::vector<TrackedDetection> update(const std::vector<simaai::neat::Box>& detections,
                                       int frame_index);

private:
  ClassSettings settings_;
  std::shared_ptr<int> next_track_id_;

  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// One ByteTracker per configured class, with track IDs unique within the stream.
class MultiClassTracker {
public:
  explicit MultiClassTracker(const std::vector<ClassSettings>& settings);

  std::vector<TrackedDetection> update(const std::vector<simaai::neat::Box>& detections,
                                       int frame_index);

private:
  std::vector<ByteTracker> trackers_;
};

} // namespace multi_stream_tracker
