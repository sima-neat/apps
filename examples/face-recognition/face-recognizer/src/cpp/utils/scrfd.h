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

// How a frame fits the model input: frame pixels times `scale`, plus the padding.
struct Letterbox {
  float scale = 1.0f;
  int pad_left = 0;
  int pad_top = 0;
};

// The letterbox of a `width` x `height` frame, centered as Neat's preprocessing places it.
inline Letterbox letterbox(int width, int height) {
  const double scale =
      std::min(static_cast<double>(kInputSize) / width, static_cast<double>(kInputSize) / height);
  return {static_cast<float>(scale),
          (kInputSize - static_cast<int>(std::lround(width * scale))) / 2,
          (kInputSize - static_cast<int>(std::lround(height * scale))) / 2};
}

// A BGR photo as the model input, preprocessed as the graph's frames are: letterboxed with black
// bars, RGB, float32 in [0, 1].
inline std::pair<cv::Mat, Letterbox> photo_input(const cv::Mat& bgr) {
  const Letterbox fit = letterbox(bgr.cols, bgr.rows);
  const double scale = std::min(static_cast<double>(kInputSize) / bgr.cols,
                                static_cast<double>(kInputSize) / bgr.rows);
  const cv::Size size(static_cast<int>(std::lround(bgr.cols * scale)),
                      static_cast<int>(std::lround(bgr.rows * scale)));
  cv::Mat scaled;
  cv::resize(bgr, scaled, size, 0, 0, cv::INTER_LINEAR);
  cv::cvtColor(scaled, scaled, cv::COLOR_BGR2RGB);
  cv::Mat canvas(kInputSize, kInputSize, CV_32FC3, cv::Scalar::all(0));
  scaled.convertTo(canvas(cv::Rect(cv::Point(fit.pad_left, fit.pad_top), size)), CV_32FC3,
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
  const auto frame_x = [&](float x) { return (x - static_cast<float>(fit.pad_left)) / fit.scale; };
  const auto frame_y = [&](float y) { return (y - static_cast<float>(fit.pad_top)) / fit.scale; };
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
      if (logits[i] < min_logit) {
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
