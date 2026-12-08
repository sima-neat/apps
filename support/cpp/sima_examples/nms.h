#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace sima_examples {

// Greedy non-maximum suppression on the host, for the models whose boxes Neat does not decode.
// Mirrors sima_examples.nms in support/python.

// A box as x1, y1, x2, y2. All the boxes of one call share a unit, pixels or normalized.
using Box = std::array<float, 4>;

// The intersection over union of two boxes. A box with x2 < x1 or y2 < y1 has no area, and an
// empty union gives 0.
inline float box_iou(const Box& a, const Box& b) {
  const float overlap_w = std::max(0.0f, std::min(a[2], b[2]) - std::max(a[0], b[0]));
  const float overlap_h = std::max(0.0f, std::min(a[3], b[3]) - std::max(a[1], b[1]));
  const float overlap = overlap_w * overlap_h;
  const float area_a = std::max(0.0f, a[2] - a[0]) * std::max(0.0f, a[3] - a[1]);
  const float area_b = std::max(0.0f, b[2] - b[0]) * std::max(0.0f, b[3] - b[1]);
  const float union_area = area_a + area_b - overlap;
  return union_area > 0.0f ? overlap / union_area : 0.0f;
}

// The indices of the boxes greedy non-maximum suppression keeps, highest score first. Equal
// scores keep their input order. A box is dropped when its overlap with a kept box is above
// `nms_iou`. The search stops once `max_detections` boxes are kept.
inline std::vector<std::size_t> keep_after_nms(const std::vector<Box>& boxes,
                                               const std::vector<float>& scores, float nms_iou,
                                               int max_detections) {
  if (scores.size() != boxes.size()) {
    throw std::invalid_argument("keep_after_nms needs " + std::to_string(boxes.size()) +
                                " scores, got " + std::to_string(scores.size()));
  }
  if (max_detections < 1) {
    throw std::invalid_argument("keep_after_nms needs max_detections of 1 or more, got " +
                                std::to_string(max_detections));
  }
  std::vector<std::size_t> order(boxes.size());
  std::iota(order.begin(), order.end(), std::size_t{0});
  std::stable_sort(order.begin(), order.end(),
                   [&](std::size_t a, std::size_t b) { return scores[a] > scores[b]; });
  std::vector<std::size_t> kept;
  for (const std::size_t candidate : order) {
    if (kept.size() >= static_cast<std::size_t>(max_detections)) {
      break;
    }
    if (std::none_of(kept.begin(), kept.end(), [&](std::size_t k) {
          return box_iou(boxes[k], boxes[candidate]) > nms_iou;
        })) {
      kept.push_back(candidate);
    }
  }
  return kept;
}

} // namespace sima_examples
