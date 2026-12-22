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

#include "pose.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace pose {
namespace {

constexpr std::array<const char*, kLandmarks> kLandmarkNames = {
    "nose",        "left_eye_inner",  "left_eye",        "left_eye_outer", "right_eye_inner",
    "right_eye",   "right_eye_outer", "left_ear",        "right_ear",      "mouth_left",
    "mouth_right", "left_shoulder",   "right_shoulder",  "left_elbow",     "right_elbow",
    "left_wrist",  "right_wrist",     "left_pinky",      "right_pinky",    "left_index",
    "right_index", "left_thumb",      "right_thumb",     "left_hip",       "right_hip",
    "left_knee",   "right_knee",      "left_ankle",      "right_ankle",    "left_heel",
    "right_heel",  "left_foot_index", "right_foot_index"};
constexpr std::size_t kRawLandmarks = 39; // The model outputs 39 landmarks; 33 are the body.
// MediaPipe's landmark refinement: a landmark moves to the center of its heatmap within
// kRefineReach cells, when a cell there reaches kRefineConfidence.
constexpr int kHeatmapSize = 64;
constexpr int kRefineReach = 3;
constexpr double kRefineConfidence = 0.5;
constexpr double kSmoothing = 0.5;    // Share of the new estimate a matched landmark moves.
constexpr float kMinMatchIou = 0.15F; // Box overlap at which a pose continues the previous.

// The MLA pads an output's last axis to a multiple of 8 values.
constexpr std::size_t padded(std::size_t values) {
  return (values + 7) / 8 * 8;
}

int round_half_away(double value) {
  return value >= 0.0 ? static_cast<int>(std::floor(value + 0.5))
                      : static_cast<int>(std::ceil(value - 0.5));
}

// Rounds half away from zero to 1/scale, in double so the JSON keeps the short decimal.
double round_to(double value, double scale) {
  return std::round(value * scale) / scale;
}

double sigmoid(double value) {
  const double exp = std::exp(-std::abs(value));
  return value >= 0.0 ? 1.0 / (1.0 + exp) : exp / (1.0 + exp);
}

// A body landmark's x, y in crop pixels, moved to the probability-weighted mean of its heatmap
// logits around it.
std::array<double, 2> refine(double x, double y, std::span<const std::uint16_t> heatmap,
                             std::size_t landmark) {
  constexpr double kStride = static_cast<double>(kInputSize) / kHeatmapSize;
  const int column = static_cast<int>(x / kStride);
  const int row = static_cast<int>(y / kStride);
  // A landmark whose cell is not on the heatmap keeps its place.
  if (column < 0 || column >= kHeatmapSize || row < 0 || row >= kHeatmapSize) {
    return {x, y};
  }
  double best = 0.0;
  double total = 0.0;
  double column_sum = 0.0;
  double row_sum = 0.0;
  for (int r = std::max(0, row - kRefineReach); r <= std::min(kHeatmapSize - 1, row + kRefineReach);
       ++r) {
    for (int c = std::max(0, column - kRefineReach);
         c <= std::min(kHeatmapSize - 1, column + kRefineReach); ++c) {
      const auto cell = static_cast<std::size_t>(r * kHeatmapSize + c);
      const double weight =
          sigmoid(bf16_to_float(heatmap[cell * padded(kRawLandmarks) + landmark]));
      best = std::max(best, weight);
      total += weight;
      column_sum += weight * c;
      row_sum += weight * r;
    }
  }
  if (best < kRefineConfidence || !std::isfinite(total)) {
    return {x, y};
  }
  return {column_sum / total * kStride, row_sum / total * kStride};
}

} // namespace

std::vector<Person> people(const std::vector<simaai::neat::Box>& boxes, int max_people) {
  std::vector<Person> found;
  for (const auto& box : boxes) {
    if (box.class_id == 0 && std::isfinite(box.score)) {
      found.push_back({box.x1, box.y1, box.x2, box.y2, box.score});
    }
  }
  std::stable_sort(found.begin(), found.end(), [](const Person& left, const Person& right) {
    return left.score > right.score;
  });
  if (found.size() > static_cast<std::size_t>(max_people)) {
    found.resize(static_cast<std::size_t>(max_people));
  }
  return found;
}

Roi square_roi(const Person& person, double scale) {
  const double width = static_cast<double>(person.x2) - person.x1;
  const double height = static_cast<double>(person.y2) - person.y1;
  const int side = std::max(1, round_half_away(std::max(width, height) * scale));
  const double center_x = (static_cast<double>(person.x1) + person.x2) * 0.5;
  const double center_y = (static_cast<double>(person.y1) + person.y2) * 0.5;
  return {round_half_away(center_x - side * 0.5), round_half_away(center_y - side * 0.5), side};
}

cv::Mat crop_rgb(const simaai::neat::Nv12View& frame, const Roi& roi) {
  // The views only read the frame, so dropping const here writes nothing.
  const cv::Mat y(frame.height, frame.width, CV_8UC1, const_cast<std::uint8_t*>(frame.y),
                  static_cast<std::size_t>(frame.y_stride));
  const cv::Mat uv(frame.height / 2, frame.width / 2, CV_8UC2, const_cast<std::uint8_t*>(frame.uv),
                   static_cast<std::size_t>(frame.uv_stride));
  const double scale = static_cast<double>(roi.side) / kInputSize;
  const double offset = 0.5 * scale - 0.5; // Aligns pixel centers.
  constexpr int kFlags = cv::INTER_LINEAR | cv::WARP_INVERSE_MAP;
  cv::Mat y_crop;
  cv::Mat uv_crop;
  cv::warpAffine(y, y_crop, cv::Matx23d(scale, 0.0, roi.x + offset, 0.0, scale, roi.y + offset),
                 cv::Size(kInputSize, kInputSize), kFlags, cv::BORDER_CONSTANT, cv::Scalar(16));
  cv::warpAffine(
      uv, uv_crop, cv::Matx23d(scale, 0.0, roi.x * 0.5 + offset, 0.0, scale, roi.y * 0.5 + offset),
      cv::Size(kInputSize / 2, kInputSize / 2), kFlags, cv::BORDER_CONSTANT, cv::Scalar(128, 128));
  cv::Mat rgb;
  cv::cvtColorTwoPlane(y_crop, uv_crop, rgb, cv::COLOR_YUV2RGB_NV12);
  return rgb;
}

float bf16_to_float(std::uint16_t bits) {
  return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
}

std::optional<Pose> decode_pose(std::span<const std::uint16_t> landmarks,
                                std::span<const std::uint16_t> heatmap,
                                std::span<const std::uint16_t> world_landmarks, float presence,
                                const Roi& roi, const Person& person, int index) {
  if (landmarks.size() != padded(kRawLandmarks * 5) ||
      world_landmarks.size() != padded(kRawLandmarks * 3) ||
      heatmap.size() != kHeatmapSize * kHeatmapSize * padded(kRawLandmarks)) {
    throw std::runtime_error("BlazePose returned outputs of an unexpected size");
  }
  const auto finite = [](std::uint16_t bits) { return std::isfinite(bf16_to_float(bits)); };
  // The padding holds no landmark.
  landmarks = landmarks.first(kRawLandmarks * 5);
  world_landmarks = world_landmarks.first(kRawLandmarks * 3);
  if (!std::ranges::all_of(landmarks, finite) || !std::ranges::all_of(world_landmarks, finite)) {
    return std::nullopt;
  }
  Pose pose;
  pose.index = index;
  pose.person = person;
  pose.presence = presence;
  const double scale = static_cast<double>(roi.side) / kInputSize;
  for (std::size_t i = 0; i < kLandmarks; ++i) {
    const auto raw = [&](std::size_t value) { return bf16_to_float(landmarks[i * 5 + value]); };
    const auto world = [&](std::size_t axis) {
      return bf16_to_float(world_landmarks[i * 3 + axis]);
    };
    // A landmark's confidence is the lower of its visibility and presence probabilities.
    const double confidence = std::min(sigmoid(raw(3)), sigmoid(raw(4)));
    const auto [x, y] = refine(raw(0), raw(1), heatmap, i);
    pose.image[i] = {x * scale + roi.x, y * scale + roi.y, confidence};
    pose.world[i] = {world(0), world(1), world(2), confidence};
  }
  return pose;
}

float box_iou(const Person& left, const Person& right) {
  const float width = std::max(0.0F, std::min(left.x2, right.x2) - std::max(left.x1, right.x1));
  const float height = std::max(0.0F, std::min(left.y2, right.y2) - std::max(left.y1, right.y1));
  const float intersection = width * height;
  const float union_area = (left.x2 - left.x1) * (left.y2 - left.y1) +
                           (right.x2 - right.x1) * (right.y2 - right.y1) - intersection;
  return union_area > 0.0F ? intersection / union_area : 0.0F;
}

std::vector<Pose> PoseSmoother::smooth(std::vector<Pose> poses) {
  std::vector<bool> used(previous_.size(), false);
  for (Pose& pose : poses) {
    int match = -1;
    float best = kMinMatchIou;
    for (std::size_t i = 0; i < previous_.size(); ++i) {
      const float overlap = used[i] ? 0.0F : box_iou(pose.person, previous_[i].person);
      if (overlap >= best) {
        match = static_cast<int>(i);
        best = overlap;
      }
    }
    if (match < 0) {
      continue;
    }
    used[static_cast<std::size_t>(match)] = true;
    const Pose& previous = previous_[static_cast<std::size_t>(match)];
    for (std::size_t i = 0; i < kLandmarks; ++i) {
      for (std::size_t axis = 0; axis < 2; ++axis) {
        pose.image[i][axis] =
            previous.image[i][axis] + kSmoothing * (pose.image[i][axis] - previous.image[i][axis]);
      }
      for (std::size_t axis = 0; axis < 3; ++axis) {
        pose.world[i][axis] =
            previous.world[i][axis] + kSmoothing * (pose.world[i][axis] - previous.world[i][axis]);
      }
    }
  }
  previous_ = poses;
  return poses;
}

bool RoiTracker::needs_detection(Clock::time_point now) const {
  return people_.empty() || !last_detection_ || now - *last_detection_ >= kRedetectPeriod;
}

void RoiTracker::detected(std::vector<Person> found, Clock::time_point now) {
  last_detection_ = now;
  if (!found.empty() || people_.empty()) {
    people_ = std::move(found);
  }
}

void RoiTracker::observe(const std::vector<Pose>& poses, int max_people) {
  std::vector<Person> boxes;
  for (const Pose& pose : poses) {
    Person box{std::numeric_limits<float>::max(), std::numeric_limits<float>::max(),
               std::numeric_limits<float>::lowest(), std::numeric_limits<float>::lowest(),
               pose.presence};
    for (const auto& point : pose.image) {
      box.x1 = std::min(box.x1, static_cast<float>(point[0]));
      box.y1 = std::min(box.y1, static_cast<float>(point[1]));
      box.x2 = std::max(box.x2, static_cast<float>(point[0]));
      box.y2 = std::max(box.y2, static_cast<float>(point[1]));
    }
    boxes.push_back(box);
  }
  std::stable_sort(boxes.begin(), boxes.end(), [](const Person& left, const Person& right) {
    return left.score > right.score;
  });
  if (boxes.size() > static_cast<std::size_t>(max_people)) {
    boxes.resize(static_cast<std::size_t>(max_people));
  }
  people_ = std::move(boxes);
}

nlohmann::json pose_message(std::vector<Pose> poses, const std::string& stream_id) {
  std::sort(poses.begin(), poses.end(),
            [](const Pose& left, const Pose& right) { return left.index < right.index; });
  nlohmann::json published = nlohmann::json::array();
  for (const Pose& pose : poses) {
    nlohmann::json keypoints = nlohmann::json::array();
    nlohmann::json world_keypoints = nlohmann::json::array();
    for (std::size_t i = 0; i < kLandmarks; ++i) {
      const auto& point = pose.image[i];
      const auto& world = pose.world[i];
      keypoints.push_back({{"name", kLandmarkNames[i]},
                           {"x", round_half_away(point[0])},
                           {"y", round_half_away(point[1])},
                           {"confidence", round_to(point[2], 1000.0)}});
      world_keypoints.push_back({{"name", kLandmarkNames[i]},
                                 {"x", round_to(world[0], 1'000'000.0)},
                                 {"y", round_to(world[1], 1'000'000.0)},
                                 {"z", round_to(world[2], 1'000'000.0)},
                                 {"confidence", round_to(world[3], 1000.0)}});
    }
    const Person& person = pose.person;
    published.push_back({{"id", "pose_" + std::to_string(pose.index + 1)},
                         {"label", "person"},
                         {"presence", round_to(pose.presence, 1000.0)},
                         {"confidence", round_to(person.score, 1000.0)},
                         {"bbox",
                          {round_half_away(person.x1), round_half_away(person.y1),
                           round_half_away(std::max(0.0F, person.x2 - person.x1)),
                           round_half_away(std::max(0.0F, person.y2 - person.y1))}},
                         {"keypoints", std::move(keypoints)},
                         {"world_keypoints", std::move(world_keypoints)}});
  }
  return {{"stream_id", stream_id}, {"poses", std::move(published)}};
}

nlohmann::json world_view_message(const nlohmann::json& pose_data) {
  nlohmann::json poses = nlohmann::json::array();
  for (const auto& pose : pose_data.at("poses")) {
    poses.push_back({{"id", pose.at("id")},
                     {"presence", pose.at("presence")},
                     {"keypoints", pose.at("world_keypoints")}});
  }
  return {{"schema_version", 1},
          {"id", "world-pose"},
          {"renderer", "blazepose-3d"},
          {"title", "3D Pose"},
          {"stream_id", pose_data.at("stream_id")},
          {"payload", {{"poses", std::move(poses)}}}};
}

} // namespace pose
