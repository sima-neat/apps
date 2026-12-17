// PointPillars' anchor head decoded on the CPU, as Neat has no BoxDecodeType for it (Core gap):
// the anchors, box and direction decode, and rotated bird's-eye-view NMS of OpenPCDet's KITTI
// pointpillar.yaml.
#pragma once

#include "pillars.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace pointpillars {

// The head's grid is the canvas halved, with 3 classes x 2 rotations = 6 anchors per cell.
constexpr int kHeadRows = 248;
constexpr int kHeadCols = 216;
constexpr int kNumClasses = 3;
constexpr int kNumRotations = 2;
constexpr int kAnchorsPerCell = kNumClasses * kNumRotations;
// Channels of the three head outputs, in the package's output order: class logits, the 7 box
// deltas, and the 2 direction logits of each anchor.
constexpr int kClassChannels = kAnchorsPerCell * kNumClasses;
constexpr int kBoxChannels = kAnchorsPerCell * 7;
constexpr int kDirectionChannels = kAnchorsPerCell * 2;
// Candidates that go into NMS, best first.
constexpr int kPreNmsMax = 4096;

// Length, width, and height of each class's anchor, its bottom z, and the two anchor yaws, in
// class order Car, Pedestrian, Cyclist.
constexpr std::array<std::array<float, 3>, kNumClasses> kAnchorSize = {
    {{3.9f, 1.6f, 1.56f}, {0.8f, 0.6f, 1.73f}, {1.76f, 0.6f, 1.73f}}};
constexpr std::array<float, kNumClasses> kAnchorBottom = {-1.78f, -0.6f, -0.6f};
constexpr std::array<float, kNumRotations> kAnchorYaw = {0.0f, 1.57f};
constexpr float kDirectionOffset = 0.78539f;
constexpr float kPi = 3.14159265358979323846f;

// A 3D box in the LiDAR frame (x forward, y left, z up): its centre, size, and yaw.
struct Box {
  float x, y, z, length, width, height, yaw;
  float score;
  int label;
};

inline float from_bf16(uint16_t bits) {
  const uint32_t word = static_cast<uint32_t>(bits) << 16;
  float value;
  std::memcpy(&value, &word, sizeof(value));
  return value;
}

// One BF16 head output [248, 216, C]: channel c of cell (row * 216 + column) is the uint16 at
// data + cell * cell_stride bytes, + c. The output may pad C, so cell_stride is the tensor's own.
struct HeadView {
  const uint8_t* data;
  std::size_t cell_stride;
  const uint16_t* cell(std::size_t index) const {
    return reinterpret_cast<const uint16_t*>(data + index * cell_stride);
  }
};

// The class logit a box needs to reach min_score, as the score is the logit's sigmoid.
inline float min_logit(float min_score) {
  return static_cast<float>(std::log(static_cast<double>(min_score) / (1.0 - min_score)));
}

// The boxes of the anchors whose best class logit reaches min_logit, best first, at most
// kPreNmsMax. Each box is the anchor moved by the box head and turned by the direction head.
inline std::vector<Box> decode_boxes(const HeadView& cls, const HeadView& box, const HeadView& dir,
                                     float min_logit) {
  struct Candidate {
    int anchor;
    int label;
    float logit;
  };
  std::vector<Candidate> candidates;
  for (int cell = 0; cell < kHeadRows * kHeadCols; ++cell) {
    const uint16_t* logits = cls.cell(static_cast<std::size_t>(cell));
    // Most cells hold no object: one pass over their logits skips them.
    float top = from_bf16(logits[0]);
    for (int k = 1; k < kClassChannels; ++k) {
      top = std::max(top, from_bf16(logits[k]));
    }
    if (top < min_logit) {
      continue;
    }
    for (int a = 0; a < kAnchorsPerCell; ++a) {
      int label = 0;
      float best = from_bf16(logits[a * kNumClasses]);
      for (int k = 1; k < kNumClasses; ++k) {
        const float logit = from_bf16(logits[a * kNumClasses + k]);
        if (logit > best) {
          best = logit;
          label = k;
        }
      }
      if (best >= min_logit) {
        candidates.push_back({cell * kAnchorsPerCell + a, label, best});
      }
    }
  }
  // Ties keep anchor order, as numpy's stable argsort does.
  std::stable_sort(candidates.begin(), candidates.end(),
                   [](const Candidate& l, const Candidate& r) { return l.logit > r.logit; });
  if (candidates.size() > static_cast<std::size_t>(kPreNmsMax)) {
    candidates.resize(kPreNmsMax);
  }

  const float x_step = (kRange[3] - kRange[0]) / static_cast<float>(kHeadCols - 1);
  const float y_step = (kRange[4] - kRange[1]) / static_cast<float>(kHeadRows - 1);
  std::vector<Box> boxes;
  boxes.reserve(candidates.size());
  for (const Candidate& c : candidates) {
    const int cell = c.anchor / kAnchorsPerCell;
    const int a = c.anchor % kAnchorsPerCell;
    const auto& size = kAnchorSize[static_cast<std::size_t>(a / kNumRotations)];
    const float anchor_x = kRange[0] + static_cast<float>(cell % kHeadCols) * x_step;
    const float anchor_y = kRange[1] + static_cast<float>(cell / kHeadCols) * y_step;
    const float anchor_z =
        kAnchorBottom[static_cast<std::size_t>(a / kNumRotations)] + size[2] / 2.0f;
    const float diagonal = std::sqrt(size[0] * size[0] + size[1] * size[1]);
    const uint16_t* delta = box.cell(static_cast<std::size_t>(cell)) + a * 7;
    const uint16_t* direction = dir.cell(static_cast<std::size_t>(cell)) + a * 2;
    Box b;
    b.x = from_bf16(delta[0]) * diagonal + anchor_x;
    b.y = from_bf16(delta[1]) * diagonal + anchor_y;
    b.z = from_bf16(delta[2]) * size[2] + anchor_z;
    b.length = std::exp(from_bf16(delta[3])) * size[0];
    b.width = std::exp(from_bf16(delta[4])) * size[1];
    b.height = std::exp(from_bf16(delta[5])) * size[2];
    // The direction head says which way along its axis the box faces: fold the yaw into one
    // half turn above kDirectionOffset, then add a half turn for direction bin 1.
    const float yaw = from_bf16(delta[6]) + kAnchorYaw[static_cast<std::size_t>(a % kNumRotations)];
    const float bin = from_bf16(direction[1]) > from_bf16(direction[0]) ? 1.0f : 0.0f;
    const float folded = yaw - kDirectionOffset;
    b.yaw = folded - std::floor(folded / kPi) * kPi + kDirectionOffset + kPi * bin;
    b.score = 1.0f / (1.0f + std::exp(-c.logit));
    b.label = c.label;
    boxes.push_back(b);
  }
  return boxes;
}

// The box's corners in the bird's-eye view, counterclockwise.
inline std::array<std::array<float, 2>, 4> bev_corners(const Box& b) {
  const float cos_yaw = std::cos(b.yaw);
  const float sin_yaw = std::sin(b.yaw);
  constexpr std::array<float, 4> u = {0.5f, -0.5f, -0.5f, 0.5f};
  constexpr std::array<float, 4> v = {0.5f, 0.5f, -0.5f, -0.5f};
  std::array<std::array<float, 2>, 4> corners{};
  for (std::size_t k = 0; k < 4; ++k) {
    const float du = u[k] * b.length;
    const float dv = v[k] * b.width;
    corners[k] = {b.x + du * cos_yaw - dv * sin_yaw, b.y + du * sin_yaw + dv * cos_yaw};
  }
  return corners;
}

// Intersection over union of two boxes in the bird's-eye view: one box's outline clipped by
// each edge of the other (Sutherland-Hodgman), which is exact for two rectangles.
inline float bev_iou(const Box& a, const Box& b) {
  using Point = std::array<float, 2>;
  const auto clip_by = bev_corners(b);
  std::array<Point, 16> polygon{};
  std::array<Point, 16> next{};
  const auto a_corners = bev_corners(a);
  std::copy(a_corners.begin(), a_corners.end(), polygon.begin());
  int n = 4;
  for (std::size_t e = 0; e < 4 && n > 0; ++e) {
    const Point p = clip_by[e];
    const Point q = clip_by[(e + 1) % 4];
    const auto side = [&](const Point& r) {
      return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]);
    };
    const auto crossing = [&](const Point& from, const Point& to, float s_from, float s_to) {
      const float t = s_from / (s_from - s_to);
      return Point{from[0] + t * (to[0] - from[0]), from[1] + t * (to[1] - from[1])};
    };
    int m = 0;
    for (int k = 0; k < n; ++k) {
      const Point& current = polygon[static_cast<std::size_t>(k)];
      const Point& previous = polygon[static_cast<std::size_t>((k + n - 1) % n)];
      const float s_current = side(current);
      const float s_previous = side(previous);
      if (s_current >= 0.0f) {
        if (s_previous < 0.0f) {
          next[static_cast<std::size_t>(m++)] = crossing(previous, current, s_previous, s_current);
        }
        next[static_cast<std::size_t>(m++)] = current;
      } else if (s_previous >= 0.0f) {
        next[static_cast<std::size_t>(m++)] = crossing(previous, current, s_previous, s_current);
      }
    }
    n = m;
    std::copy(next.begin(), next.begin() + n, polygon.begin());
  }
  float twice_area = 0.0f;
  for (int k = 0; k < n; ++k) {
    const Point& p = polygon[static_cast<std::size_t>(k)];
    const Point& q = polygon[static_cast<std::size_t>((k + 1) % n)];
    twice_area += p[0] * q[1] - p[1] * q[0];
  }
  const float intersection = n < 3 ? 0.0f : 0.5f * std::fabs(twice_area);
  const float union_area = a.length * a.width + b.length * b.width - intersection;
  return intersection / std::max(union_area, 1e-9f);
}

// Greedy NMS over boxes in score order: a box is kept unless it overlaps a kept box by more than
// nms_iou in the bird's-eye view, up to max_detections boxes. Boxes whose circumscribed circles
// do not meet cannot overlap, so only the other pairs are clipped.
inline std::vector<Box> nms(const std::vector<Box>& boxes, float nms_iou, int max_detections) {
  std::vector<float> radius(boxes.size());
  for (std::size_t i = 0; i < boxes.size(); ++i) {
    radius[i] = 0.5f * std::hypot(boxes[i].length, boxes[i].width);
  }
  std::vector<char> suppressed(boxes.size(), 0);
  std::vector<Box> kept;
  for (std::size_t i = 0;
       i < boxes.size() && kept.size() < static_cast<std::size_t>(max_detections); ++i) {
    if (suppressed[i] != 0) {
      continue;
    }
    kept.push_back(boxes[i]);
    for (std::size_t j = i + 1; j < boxes.size(); ++j) {
      const float dx = boxes[j].x - boxes[i].x;
      const float dy = boxes[j].y - boxes[i].y;
      const float reach = radius[i] + radius[j];
      if (suppressed[j] == 0 && dx * dx + dy * dy < reach * reach &&
          bev_iou(boxes[i], boxes[j]) > nms_iou) {
        suppressed[j] = 1;
      }
    }
  }
  return kept;
}

} // namespace pointpillars
