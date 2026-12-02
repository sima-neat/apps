// Copyright 2026 SiMa Technologies, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "insight_metadata.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace insight_metadata {
namespace {

constexpr const char* kUnknownLabel = "unknown";

std::string label(const std::vector<std::string>& labels, int class_id) {
  return class_id >= 0 && class_id < static_cast<int>(labels.size())
             ? labels[static_cast<std::size_t>(class_id)]
             : kUnknownLabel;
}

} // namespace

using sima_examples::segmentation_egress::round_confidence;

std::vector<Entry> objects(const std::vector<simaai::neat::Box>& boxes,
                           const std::vector<std::string>& labels, int frame_w, int frame_h) {
  std::vector<Entry> entries;
  int index = 1;
  for (const auto& box : boxes) {
    const int x = std::max(0, static_cast<int>(box.x1));
    const int y = std::max(0, static_cast<int>(box.y1));
    const int width = std::max(0, std::min(static_cast<int>(box.x2 - box.x1), frame_w - x));
    const int height = std::max(0, std::min(static_cast<int>(box.y2 - box.y1), frame_h - y));
    entries.push_back({{"id", "obj_" + std::to_string(index++)},
                       {"label", label(labels, box.class_id)},
                       {"confidence", round_confidence(box.score)},
                       {"bbox",
                        {static_cast<double>(x), static_cast<double>(y), static_cast<double>(width),
                         static_cast<double>(height)}}});
  }
  return entries;
}

std::vector<Entry> poses(const std::vector<float>& boxes, const std::vector<float>& keypoints) {
  const std::size_t keypoint_set = kCocoKeypointNames.size() * 3;
  if (boxes.size() / 6 != keypoints.size() / keypoint_set) {
    throw std::runtime_error("pose decode returned " + std::to_string(boxes.size() / 6) +
                             " boxes but " + std::to_string(keypoints.size() / keypoint_set) +
                             " keypoint sets");
  }
  std::vector<Entry> entries;
  for (std::size_t i = 0; i < boxes.size() / 6; ++i) {
    const float* box = boxes.data() + i * 6;
    const float* points = keypoints.data() + i * keypoint_set;
    Entry joints = Entry::array();
    for (std::size_t k = 0; k < kCocoKeypointNames.size(); ++k) {
      joints.push_back({{"name", kCocoKeypointNames[k]},
                        {"x", std::lround(points[k * 3])},
                        {"y", std::lround(points[k * 3 + 1])},
                        {"confidence", round_confidence(points[k * 3 + 2])}});
    }
    entries.push_back(
        {{"id", "pose_" + std::to_string(i + 1)},
         {"label", "person"},
         {"confidence", round_confidence(box[4])},
         {"bbox",
          {std::lround(box[0]), std::lround(box[1]), std::lround(std::max(0.0f, box[2] - box[0])),
           std::lround(std::max(0.0f, box[3] - box[1]))}},
         {"keypoints", std::move(joints)}});
  }
  return entries;
}

} // namespace insight_metadata
