// Copyright 2026 SiMa Technologies, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "insight_metadata.h"

#include <algorithm>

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

} // namespace insight_metadata
