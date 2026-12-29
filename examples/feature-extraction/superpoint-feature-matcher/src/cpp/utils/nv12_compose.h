// Copyright 2026 SiMa Technologies, Inc.
// SPDX-License-Identifier: Apache-2.0

// The reference and live frames joined in NV12 with one colored line per match, and the counts
// of the frames sent. Mirrors utils/nv12_compose.py.

#pragma once

#include "lightglue.h"

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace matcher {

// Line colors, from red at the match threshold to green at score 1. Each color's lines are drawn
// in one call, without anti-aliasing.
inline constexpr int kColorSteps = 16;
// Line thickness in luma pixels (chroma is half resolution, so its lines use half thickness).
inline constexpr int kLineThickness = 2;
// Each match also gets a dot at both ends, drawn the same way.
inline constexpr int kDotDiameter = 7;
// The summary's inlier ratio samples every tenth frame, as RANSAC is too slow for every frame.
inline constexpr int kInlierSampleInterval = 10;
// The encoder reads NV12 with a row pitch that is a multiple of 64 bytes and a row count that is a
// multiple of 8.
inline constexpr int kEncoderPitchAlignment = 64;
inline constexpr int kEncoderRowAlignment = 8;
// Frames the displayed rate is measured over.
inline constexpr std::size_t kFpsWindow = 30;

// A composed NV12 frame, its match count (empty when not matched), and its inlier ratio (empty
// when not sampled).
struct Rendered {
  cv::Mat canvas;
  std::optional<int> match_count;
  std::optional<double> inlier_ratio;
};

// What the example sent, for the summary line and the displayed rate.
struct MatchStats {
  int frames = 0;
  int matched_frames = 0;
  std::int64_t total_matches = 0;
  double inlier_sum = 0.0;
  int inlier_samples = 0;
  double first_sent_s = 0.0;
  double last_sent_s = 0.0;
  std::deque<double> recent_sent_s;

  // `sent_s` is when the frame was sent, in seconds of any steady clock.
  void record(const Rendered& rendered, double sent_s) {
    if (frames == 0) {
      first_sent_s = sent_s;
    }
    ++frames;
    last_sent_s = sent_s;
    recent_sent_s.push_back(sent_s);
    if (recent_sent_s.size() > kFpsWindow) {
      recent_sent_s.pop_front();
    }
    if (rendered.match_count) {
      ++matched_frames;
      total_matches += *rendered.match_count;
    }
    if (rendered.inlier_ratio) {
      inlier_sum += *rendered.inlier_ratio;
      ++inlier_samples;
    }
  }

  double recent_fps() const {
    return recent_sent_s.size() > 1 ? static_cast<double>(recent_sent_s.size() - 1) /
                                          (recent_sent_s.back() - recent_sent_s.front())
                                    : 0.0;
  }

  std::string summary() const {
    const double average =
        matched_frames ? static_cast<double>(total_matches) / matched_frames : 0.0;
    const double inliers = inlier_samples ? inlier_sum / inlier_samples : 0.0;
    const double elapsed = last_sent_s - first_sent_s;
    const double fps = elapsed > 0.0 ? (frames - 1) / elapsed : 0.0;
    return cv::format("frames=%d matched=%d skipped=%d average_matches=%.1f inlier_ratio=%.2f "
                      "output_fps=%.1f",
                      frames, matched_frames, frames - matched_frames, average, inliers, fps);
  }
};

inline int nv12_height(const cv::Mat& nv12) {
  return nv12.rows * 2 / 3;
}

// The frame's gray image, a view of its luma rows.
inline cv::Mat luma_plane(const cv::Mat& nv12) {
  return nv12.rowRange(0, nv12_height(nv12));
}

// A decoded frame as NV12 [3H/2, W], luma then interleaved chroma, skipping decoder padding.
// NV16 (4:2:2 MJPEG) keeps every other chroma row.
inline cv::Mat nv12_from_planes(const std::uint8_t* payload, std::size_t size, int width,
                                int height, std::size_t y_offset, std::size_t y_stride,
                                std::size_t uv_offset, std::size_t uv_stride, bool nv16) {
  cv::Mat nv12(height * 3 / 2, width, CV_8UC1);
  const auto copy_plane = [&](std::size_t offset, std::size_t stride, cv::Mat rows) {
    if (offset + stride * static_cast<std::size_t>(rows.rows - 1) +
            static_cast<std::size_t>(width) >
        size) {
      throw std::runtime_error("decoded frame smaller than its planes");
    }
    // copyTo only reads the plane, so dropping const here writes nothing.
    cv::Mat(rows.rows, width, CV_8UC1, const_cast<std::uint8_t*>(payload + offset), stride)
        .copyTo(rows);
  };
  copy_plane(y_offset, y_stride, nv12.rowRange(0, height));
  copy_plane(uv_offset, nv16 ? 2 * uv_stride : uv_stride, nv12.rowRange(height, nv12.rows));
  return nv12;
}

// An NV12 frame in the encoder's layout: its luma plane is `rows` rows of `pitch` bytes.
struct PaddedNv12 {
  cv::Mat nv12;
  int pitch = 0;
  int rows = 0;
};

// The frame zero-padded to the encoder's alignment, or the frame itself when it is aligned.
inline PaddedNv12 pad_nv12_for_encoder(const cv::Mat& nv12) {
  const int height = nv12_height(nv12);
  const int width = nv12.cols;
  const int pitch =
      (width + kEncoderPitchAlignment - 1) / kEncoderPitchAlignment * kEncoderPitchAlignment;
  const int rows =
      (height + kEncoderRowAlignment - 1) / kEncoderRowAlignment * kEncoderRowAlignment;
  if (pitch == width && rows == height) {
    return {nv12, pitch, rows};
  }
  cv::Mat padded = cv::Mat::zeros(rows * 3 / 2, pitch, CV_8UC1);
  luma_plane(nv12).copyTo(padded(cv::Rect(0, 0, width, height)));
  nv12.rowRange(height, nv12.rows).copyTo(padded(cv::Rect(0, rows, width, height / 2)));
  return {padded, pitch, rows};
}

// Each score's color step, 0 (red) at the match threshold to kColorSteps - 1 (green) at 1.
inline std::vector<int> color_steps(const std::vector<float>& scores, float threshold) {
  std::vector<int> steps;
  steps.reserve(scores.size());
  for (const float score : scores) {
    const float strength = std::clamp((score - threshold) / (1.0F - threshold), 0.0F, 1.0F);
    steps.push_back(cvRound(strength * (kColorSteps - 1)));
  }
  return steps;
}

struct Nv12Color {
  std::uint8_t y = 0;
  cv::Scalar uv;
};

// A BGR color's luma and (U, V) chroma, as OpenCV converts BGR to YUV 4:2:0.
inline Nv12Color nv12_color(const cv::Scalar& bgr) {
  const cv::Mat pixels(2, 2, CV_8UC3, bgr);
  cv::Mat yuv;
  cv::cvtColor(pixels, yuv, cv::COLOR_BGR2YUV_I420);
  return {yuv.at<std::uint8_t>(0, 0),
          cv::Scalar(yuv.at<std::uint8_t>(2, 0), yuv.at<std::uint8_t>(2, 1))};
}

// Each color step's color, from red at step 0 to green at kColorSteps - 1.
inline const std::array<Nv12Color, kColorSteps>& step_colors() {
  static const std::array<Nv12Color, kColorSteps> colors = [] {
    std::array<Nv12Color, kColorSteps> steps;
    for (int step = 0; step < kColorSteps; ++step) {
      const double strength = static_cast<double>(step) / (kColorSteps - 1);
      steps[step] =
          nv12_color(cv::Scalar(0, cvRound(255 * strength), cvRound(255 * (1 - strength))));
    }
    return steps;
  }();
  return colors;
}

// White text on a darkened box, readable on any frame.
inline void draw_label(cv::Mat& luma, cv::Mat& chroma, const std::string& text, cv::Point origin,
                       double scale) {
  static const std::uint8_t white = nv12_color(cv::Scalar(255, 255, 255)).y;
  const int thickness = std::max(1, cvRound(scale * 1.5));
  int baseline = 0;
  const cv::Size size =
      cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, scale, thickness, &baseline);
  const int pad = std::max(4, size.height / 3);
  const cv::Rect box = cv::Rect(cv::Point(origin.x - pad, origin.y - size.height - pad),
                                cv::Point(origin.x + size.width + pad, origin.y + baseline + pad)) &
                       cv::Rect(0, 0, luma.cols, luma.rows);
  cv::Mat luma_box = luma(box);
  luma_box /= 3;
  // The box's chroma moves toward neutral as its luma darkens.
  cv::Mat chroma_box =
      chroma(cv::Rect(box.tl() / 2, box.br() / 2) & cv::Rect(0, 0, chroma.cols, chroma.rows));
  chroma_box.convertTo(chroma_box, -1, 1.0 / 3, 128.0 * 2 / 3);
  cv::putText(luma, text, origin, cv::FONT_HERSHEY_SIMPLEX, scale, cv::Scalar(white), thickness,
              cv::LINE_AA);
}

using Polylines = std::vector<std::vector<cv::Point>>;

// One color's lines, and a dot at both ends of each: a zero-length line drawn with a thick pen.
inline void draw_segments(cv::Mat& plane, const Polylines& segments, const cv::Scalar& color,
                          int line_thickness, int dot_diameter) {
  Polylines dots;
  dots.reserve(segments.size() * 2);
  for (const auto& segment : segments) {
    for (const cv::Point& point : segment) {
      dots.push_back({point, point});
    }
  }
  cv::polylines(plane, segments, false, color, line_thickness, cv::LINE_8);
  cv::polylines(plane, dots, false, color, dot_diameter, cv::LINE_8);
}

// The reference on the left and the live frame on the right, in NV12, with one line per match and
// a dot at each of its ends. The strongest color steps are drawn last, on top.
inline cv::Mat compose_frame(const cv::Mat& reference_nv12, const cv::Mat& live_nv12,
                             const MatchLines& lines, const std::vector<int>& steps,
                             const std::string& status) {
  const int height = nv12_height(reference_nv12);
  const int width = reference_nv12.cols;
  cv::Mat canvas;
  cv::hconcat(reference_nv12, live_nv12, canvas);
  cv::Mat luma = luma_plane(canvas);
  // The chroma plane has half the resolution, so everything is drawn there at half coordinates.
  cv::Mat chroma(height / 2, width, CV_8UC2, canvas.ptr(height));
  std::array<Polylines, kColorSteps> luma_segments;
  std::array<Polylines, kColorSteps> chroma_segments;
  for (std::size_t i = 0; i < lines.endpoints.size(); ++i) {
    const cv::Vec4i& line = lines.endpoints[i];
    luma_segments[steps[i]].push_back({{line[0], line[1]}, {line[2], line[3]}});
    chroma_segments[steps[i]].push_back({{line[0] / 2, line[1] / 2}, {line[2] / 2, line[3] / 2}});
  }
  for (int step = 0; step < kColorSteps; ++step) {
    if (!luma_segments[step].empty()) {
      const Nv12Color& color = step_colors()[step];
      draw_segments(luma, luma_segments[step], cv::Scalar(color.y), kLineThickness, kDotDiameter);
      draw_segments(chroma, chroma_segments[step], color.uv, kLineThickness / 2, kDotDiameter / 2);
    }
  }
  const double scale = height / 1200.0;
  const int margin = cvRound(30 * scale);
  const int line_height = cvRound(56 * scale);
  const int top = margin + line_height / 2;
  draw_label(luma, chroma, "Reference", {margin, top}, scale);
  draw_label(luma, chroma, "Live", {width + margin, top}, scale);
  draw_label(luma, chroma, status, {width + margin, top + line_height}, scale);
  draw_label(luma, chroma, "Line color: match score, red low, green high",
             {margin, height - margin}, scale);
  return canvas;
}

} // namespace matcher
