// Copyright 2026 SiMa Technologies, Inc.
// SPDX-License-Identifier: Apache-2.0

// SCRFD face detection on the host: the letterbox of a photo and the decode of the model's
// outputs. Mirrors utils/scrfd.py in the Python implementation.

#pragma once

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace scrfd {

// Core gap: Neat Core 0.6.2 has no BoxDecodeType for SCRFD, so the host decodes its raw outputs.
// scrfd_2.5g_bnkps: a 640x640 input, three strides, and two anchors per cell.
constexpr int kInputSize = 640;
constexpr std::array<int, 3> kStrides = {8, 16, 32};
constexpr int kAnchorsPerCell = 2;
// Overlap at which non-maximum suppression drops the weaker face, as InsightFace's SCRFD uses.
constexpr float kNmsIou = 0.4f;

// A face in frame pixels. `landmarks` holds five x, y pairs: left eye, right eye, nose tip, left
// mouth corner, right mouth corner. `class_id` is the gallery index of the person it matches, or
// -1.
struct Face {
  float x1 = 0.0f;
  float y1 = 0.0f;
  float x2 = 0.0f;
  float y2 = 0.0f;
  float score = 0.0f;
  std::array<cv::Point2f, 5> landmarks{};
  int class_id = -1;
};

// Where a frame lands in the model input: scaled to `width` x `height` pixels at `pad_left`,
// `pad_top`. Frame pixels times `scale_x` and `scale_y` are model-input pixels.
struct Letterbox {
  int width = 0;
  int height = 0;
  int pad_left = 0;
  int pad_top = 0;
  float scale_x = 1.0f;
  float scale_y = 1.0f;
};

// The letterbox of a `width` x `height` frame, centered as Neat Core 0.6.2 places it: the long
// side fills the input, and the short side rounds up in float32.
inline Letterbox letterbox(int width, int height) {
  Letterbox fit;
  fit.width = kInputSize;
  fit.height = kInputSize;
  if (height < width) {
    fit.height = static_cast<int>(std::ceil(float(height * kInputSize) / float(width)));
  } else {
    fit.width = static_cast<int>(std::ceil(float(width * kInputSize) / float(height)));
  }
  fit.pad_left = (kInputSize - fit.width) / 2;
  fit.pad_top = (kInputSize - fit.height) / 2;
  fit.scale_x = static_cast<float>(fit.width) / static_cast<float>(width);
  fit.scale_y = static_cast<float>(fit.height) / static_cast<float>(height);
  return fit;
}

// A BGR photo as the model input, preprocessed as the graph's frames are: letterboxed with black
// bars, RGB, float32 in [0, 1].
inline std::pair<cv::Mat, Letterbox> photo_input(const cv::Mat& bgr) {
  const Letterbox fit = letterbox(bgr.cols, bgr.rows);
  cv::Mat scaled;
  cv::resize(bgr, scaled, cv::Size(fit.width, fit.height), 0, 0, cv::INTER_LINEAR);
  cv::cvtColor(scaled, scaled, cv::COLOR_BGR2RGB);
  cv::Mat canvas(kInputSize, kInputSize, CV_32FC3, cv::Scalar::all(0));
  scaled.convertTo(canvas(cv::Rect(fit.pad_left, fit.pad_top, fit.width, fit.height)), CV_32FC3,
                   1.0 / 255.0);
  return {canvas, fit};
}

// Intersection over union of two faces' boxes.
inline float overlap(const Face& a, const Face& b) {
  const float width = std::max(0.0f, std::min(a.x2, b.x2) - std::max(a.x1, b.x1));
  const float height = std::max(0.0f, std::min(a.y2, b.y2) - std::max(a.y1, b.y1));
  const float intersection = width * height;
  const float area_union =
      (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - intersection;
  return area_union > 0.0f ? intersection / area_union : 0.0f;
}

// The faces in SCRFD's nine outputs, best first: the score logits, the boxes, and the landmarks
// at strides 8, 16, and 32. Boxes and landmarks come back in frame pixels.
inline std::vector<Face> decode(const std::vector<std::vector<float>>& outputs,
                                const Letterbox& fit, float min_score, int max_faces) {
  if (outputs.size() != 9) {
    throw std::runtime_error("expected 9 SCRFD outputs, got " + std::to_string(outputs.size()));
  }
  // sigmoid(logit) >= t is logit >= log(t / (1 - t)), so most anchors skip the exponential.
  const float min_logit = std::log(min_score / (1.0f - min_score));
  const auto frame_x = [&](float x) {
    return (x - static_cast<float>(fit.pad_left)) / fit.scale_x;
  };
  const auto frame_y = [&](float y) { return (y - static_cast<float>(fit.pad_top)) / fit.scale_y; };
  std::vector<Face> candidates;
  for (std::size_t s = 0; s < kStrides.size(); ++s) {
    const int stride = kStrides[s];
    const auto& logits = outputs[s];
    const auto& sides = outputs[3 + s];
    const auto& points = outputs[6 + s];
    if (sides.size() != logits.size() * 4 || points.size() != logits.size() * 10) {
      throw std::runtime_error("unexpected SCRFD output sizes at stride " + std::to_string(stride));
    }
    for (std::size_t i = 0; i < logits.size(); ++i) {
      // Written as Python's logits >= min_logit, so a NaN skips the anchor in both languages.
      if (!(logits[i] >= min_logit)) {
        continue;
      }
      // Both anchors of a cell take its top-left corner as their center.
      const auto cell = static_cast<int>(i) / kAnchorsPerCell;
      const auto center_x = static_cast<float>(cell % (kInputSize / stride) * stride);
      const auto center_y = static_cast<float>(cell / (kInputSize / stride) * stride);
      // Boxes and landmarks are distances from the anchor center, in strides.
      const float* side = &sides[i * 4];
      Face face;
      face.x1 = frame_x(center_x - side[0] * stride);
      face.y1 = frame_y(center_y - side[1] * stride);
      face.x2 = frame_x(center_x + side[2] * stride);
      face.y2 = frame_y(center_y + side[3] * stride);
      face.score = 1.0f / (1.0f + std::exp(-logits[i]));
      const float* point = &points[i * 10];
      for (std::size_t k = 0; k < face.landmarks.size(); ++k) {
        face.landmarks[k] = {frame_x(center_x + point[k * 2] * stride),
                             frame_y(center_y + point[k * 2 + 1] * stride)};
      }
      candidates.push_back(face);
    }
  }

  std::stable_sort(candidates.begin(), candidates.end(),
                   [](const Face& a, const Face& b) { return a.score > b.score; });
  std::vector<Face> faces;
  for (const auto& candidate : candidates) {
    if (static_cast<int>(faces.size()) == max_faces) {
      break;
    }
    if (std::all_of(faces.begin(), faces.end(),
                    [&](const Face& face) { return overlap(candidate, face) <= kNmsIou; })) {
      faces.push_back(candidate);
    }
  }
  return faces;
}

} // namespace scrfd
