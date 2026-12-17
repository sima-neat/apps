// The bird's-eye view of one point cloud with its boxes: x (forward) points up, y (left) points
// left, 0.1 m per pixel over the detection range, points shaded by height.
#pragma once

#include "anchor_head.h"
#include "pillars.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace pointpillars {

constexpr float kMetresPerPixel = 0.1f;

inline cv::Point2f bev_pixel(float x, float y) {
  return {(kRange[4] - y) / kMetresPerPixel, (kRange[3] - x) / kMetresPerPixel};
}

// points holds x, y, z, intensity per point, as a KITTI .bin file does.
inline cv::Mat bev_image(const float* points, std::size_t point_count,
                         const std::vector<Box>& boxes, const std::vector<std::string>& labels,
                         const std::string& title) {
  static const std::array<cv::Scalar, 3> class_colors = {
      cv::Scalar(60, 200, 255), cv::Scalar(80, 80, 255), cv::Scalar(255, 160, 60)};
  const int width = static_cast<int>(std::lround((kRange[4] - kRange[1]) / kMetresPerPixel));
  const int height = static_cast<int>(std::lround((kRange[3] - kRange[0]) / kMetresPerPixel));
  cv::Mat image(height, width, CV_8UC3, cv::Scalar(18, 18, 18));

  for (int metres = 10; metres < 70; metres += 10) {
    const int row = static_cast<int>(bev_pixel(static_cast<float>(metres), 0.0f).y);
    cv::line(image, {0, row}, {width - 1, row}, {48, 48, 48}, 1);
    cv::putText(image, std::to_string(metres) + " m", {4, row - 3}, cv::FONT_HERSHEY_SIMPLEX, 0.35,
                {110, 110, 110}, 1, cv::LINE_AA);
  }

  static const cv::Mat height_colors = [] {
    cv::Mat ramp(1, 256, CV_8UC1);
    for (int i = 0; i < 256; ++i) {
      ramp.at<uint8_t>(0, i) = static_cast<uint8_t>(i);
    }
    cv::Mat colors;
    cv::applyColorMap(ramp, colors, cv::COLORMAP_VIRIDIS);
    return colors;
  }();
  for (std::size_t i = 0; i < point_count * 4; i += 4) {
    const cv::Point2f p = bev_pixel(points[i], points[i + 1]);
    if (p.x < 0 || p.y < 0 || p.x >= static_cast<float>(width) ||
        p.y >= static_cast<float>(height)) {
      continue;
    }
    const float level =
        std::clamp((points[i + 2] - kRange[2]) / (kRange[5] - kRange[2]), 0.0f, 1.0f);
    image.at<cv::Vec3b>(static_cast<int>(p.y), static_cast<int>(p.x)) =
        height_colors.at<cv::Vec3b>(0, static_cast<int>(level * 255.0f));
  }

  for (const Box& b : boxes) {
    const cv::Scalar color = class_colors[static_cast<std::size_t>(b.label) % class_colors.size()];
    std::vector<cv::Point> outline;
    for (const auto& corner : bev_corners(b)) {
      outline.push_back(bev_pixel(corner[0], corner[1]));
    }
    cv::polylines(image, outline, true, color, 2, cv::LINE_AA);
    const cv::Point2f centre = bev_pixel(b.x, b.y);
    const cv::Point2f front =
        bev_pixel(b.x + 0.5f * b.length * std::cos(b.yaw), b.y + 0.5f * b.length * std::sin(b.yaw));
    cv::line(image, centre, front, color, 2, cv::LINE_AA);
    char score[16];
    std::snprintf(score, sizeof(score), "%.2f", b.score);
    cv::putText(image, score, {static_cast<int>(centre.x) + 8, static_cast<int>(centre.y) - 6},
                cv::FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv::LINE_AA);
  }

  cv::putText(image, title, {8, 18}, cv::FONT_HERSHEY_SIMPLEX, 0.5, {230, 230, 230}, 1,
              cv::LINE_AA);
  for (std::size_t k = 0; k < labels.size() && k < class_colors.size(); ++k) {
    const int y = 40 + 18 * static_cast<int>(k);
    cv::rectangle(image, {8, y - 9}, {20, y + 1}, class_colors[k], cv::FILLED);
    cv::putText(image, labels[k], {26, y}, cv::FONT_HERSHEY_SIMPLEX, 0.45, {230, 230, 230}, 1,
                cv::LINE_AA);
  }
  return image;
}

} // namespace pointpillars
