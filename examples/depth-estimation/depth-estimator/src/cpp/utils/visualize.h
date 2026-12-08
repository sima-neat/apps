// The saved depth view: the image, its depth, and the model's confidence side by side.
// src/python/utils/visualize.py does the same in Python.
#pragma once

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

namespace visualize {

// One output map as a height x width float matrix, without the model's size-1 axes.
template <typename Shape>
cv::Mat plane(const std::vector<float>& values, const Shape& shape) {
  std::vector<int> dims;
  std::string shape_text;
  for (const auto dim : shape) {
    shape_text += (shape_text.empty() ? "" : ", ") + std::to_string(dim);
    if (dim != 1) {
      dims.push_back(static_cast<int>(dim));
    }
  }
  if (dims.size() != 2 || values.size() != static_cast<size_t>(dims[0]) * dims[1]) {
    throw std::runtime_error("expected a 2-D map, got shape [" + shape_text + "]");
  }
  return cv::Mat(dims[0], dims[1], CV_32F, const_cast<float*>(values.data())).clone();
}

// The map scaled from its own minimum and maximum to 0-255; a flat map is all 0.
inline cv::Mat scaled_to_8bit(const cv::Mat& values) {
  double low = 0.0;
  double high = 0.0;
  cv::minMaxLoc(values, &low, &high);
  if (!(high > low)) {
    return cv::Mat::zeros(values.size(), CV_8U);
  }
  cv::Mat scaled;
  values.convertTo(scaled, CV_8U, 255.0 / (high - low), -low * 255.0 / (high - low));
  return scaled;
}

// Depth in the Inferno colormap, nearer brighter.
inline cv::Mat depth_panel(const cv::Mat& depth) {
  const cv::Mat nearer_brighter = 255 - scaled_to_8bit(depth);
  cv::Mat colored;
  cv::applyColorMap(nearer_brighter, colored, cv::COLORMAP_INFERNO);
  return colored;
}

// Confidence in gray, higher brighter.
inline cv::Mat confidence_panel(const cv::Mat& confidence) {
  cv::Mat gray;
  cv::cvtColor(scaled_to_8bit(confidence), gray, cv::COLOR_GRAY2BGR);
  return gray;
}

// The part of the image the model sees: scaled to cover width x height, center cut out.
inline cv::Mat input_panel(const cv::Mat& bgr, int width, int height) {
  const double scale = std::max(static_cast<double>(width) / bgr.cols,
                                static_cast<double>(height) / bgr.rows);
  const cv::Size size(std::max(width, static_cast<int>(bgr.cols * scale + 0.5)),
                      std::max(height, static_cast<int>(bgr.rows * scale + 0.5)));
  cv::Mat resized;
  cv::resize(bgr, resized, size, 0.0, 0.0, cv::INTER_AREA);
  return resized(cv::Rect((size.width - width) / 2, (size.height - height) / 2, width, height))
      .clone();
}

// The image, depth, and confidence panels side by side, each the size of the depth map.
inline cv::Mat depth_view(const cv::Mat& bgr, const cv::Mat& depth, const cv::Mat& confidence) {
  if (confidence.size() != depth.size()) {
    throw std::runtime_error("depth is " + std::to_string(depth.cols) + " x " +
                             std::to_string(depth.rows) + ", but confidence is " +
                             std::to_string(confidence.cols) + " x " +
                             std::to_string(confidence.rows));
  }
  cv::Mat view;
  cv::hconcat(std::vector<cv::Mat>{input_panel(bgr, depth.cols, depth.rows), depth_panel(depth),
                                   confidence_panel(confidence)},
              view);
  return view;
}

} // namespace visualize
