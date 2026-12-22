// Copyright 2026 SiMa Technologies, Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// The host work between YOLO26 and BlazePose: person ROIs, their crops, the pose decode, the
// landmark smoothing, the ROI tracker, and the Insight messages. Mirrors
// src/python/utils/pose.py, so both languages send the same metadata.

#pragma once

#include "neat.h"

#include <nlohmann/json.hpp>
#include <opencv2/core/mat.hpp>

#include <array>
#include <chrono>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace pose {

constexpr int kInputSize = 256; // BlazePose input side, in pixels.
constexpr std::size_t kLandmarks = 33;
// Landmarks, presence, segmentation mask, heatmaps, and world landmarks.
constexpr std::size_t kModelOutputs = 5;
// YOLO26 refreshes a tracked stream this often, so people who enter the scene are found.
constexpr std::chrono::milliseconds kRedetectPeriod{200};

// A person box in frame pixels.
struct Person {
  float x1 = 0.0F;
  float y1 = 0.0F;
  float x2 = 0.0F;
  float y2 = 0.0F;
  float score = 0.0F;
};

// The square crop around a person: its corner and side, in frame pixels.
struct Roi {
  int x = 0;
  int y = 0;
  int side = 0;
};

// One person's landmarks: `image` rows are x, y, confidence in frame pixels, `world` rows x, y,
// z, confidence in meters.
struct Pose {
  int index = 0; // The person's place in the frame's ROI list.
  Person person;
  float presence = 0.0F;
  std::array<std::array<double, 3>, kLandmarks> image{};
  std::array<std::array<double, 4>, kLandmarks> world{};
};

// The highest-scoring person boxes (COCO class 0) of a detector result.
std::vector<Person> people(const std::vector<simaai::neat::Box>& boxes, int max_people);

Roi square_roi(const Person& person, double scale);

// The ROI of an NV12 frame resized to the BlazePose input and converted to RGB. The part of the
// ROI outside the frame is black.
cv::Mat crop_rgb(const simaai::neat::Nv12View& frame, const Roi& roi);

// The 33 body landmarks of one BlazePose result, refined with their heatmaps and mapped from the
// crop to the frame, or nothing when a landmark is not finite. The outputs are the MLA's own: BF16,
// with the last axis padded to a multiple of 8.
std::optional<Pose> decode_pose(std::span<const std::uint16_t> landmarks,
                                std::span<const std::uint16_t> heatmap,
                                std::span<const std::uint16_t> world_landmarks, float presence,
                                const Roi& roi, const Person& person, int index);

// The float a BF16 value, its upper half, stands for.
float bf16_to_float(std::uint16_t bits);

float box_iou(const Person& left, const Person& right);

// One stream's landmark smoothing: a pose that continues one of the previous frame's poses, the
// one whose box overlaps it most, moves part of the way from it.
class PoseSmoother {
public:
  std::vector<Pose> smooth(std::vector<Pose> poses);

private:
  std::vector<Pose> previous_;
};

// One stream's people to crop. Each frame's landmarks give the next frame's boxes, so a tracked
// stream skips YOLO26, which runs only when nobody is tracked and every kRedetectPeriod.
class RoiTracker {
public:
  using Clock = std::chrono::steady_clock;

  bool needs_detection(Clock::time_point now) const;
  // A refresh that finds nobody keeps the tracked people; BlazePose presence ends them.
  void detected(std::vector<Person> found, Clock::time_point now);
  // The boxes around this frame's poses, most present first, for the next frame.
  void observe(const std::vector<Pose>& poses, int max_people);
  const std::vector<Person>& tracked() const {
    return people_;
  }

private:
  std::vector<Person> people_;
  std::optional<Clock::time_point> last_detection_;
};

// The `pose-estimation` data Insight draws over the video.
nlohmann::json pose_message(std::vector<Pose> poses, const std::string& stream_id);

// The `auxiliary-visualization` data of Insight's 3D Pose panel: the world landmarks of
// pose_message.
nlohmann::json world_view_message(const nlohmann::json& pose_data);

} // namespace pose
