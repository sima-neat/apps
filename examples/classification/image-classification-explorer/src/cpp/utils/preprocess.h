// Copyright 2026 SiMa Technologies, Inc.
// SPDX-License-Identifier: Apache-2.0

// Crop an image the way the ImageNet models were evaluated: shorter side to 256, then the center
// 224 x 224. Mirrors utils/preprocess.py in the Python implementation.

#pragma once

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <map>
#include <string>

namespace preprocess {

constexpr int kResizeShorter = 256;
constexpr int kCropSize = 224;

// The filter each model's evaluation resized with, by model ID.
inline const std::map<std::string, int> kResizeFilters = {
    {"resnet_50", cv::INTER_CUBIC},
    {"resnet_18", cv::INTER_LINEAR},
    {"densenet_121", cv::INTER_CUBIC},
    {"resnext_101_64x4d", cv::INTER_LINEAR},
};

// The size with the shorter side at kResizeShorter. The longer side is truncated, as
// torchvision's Resize does.
inline cv::Size resized_size(int width, int height) {
  if (width <= height) {
    return {kResizeShorter, kResizeShorter * height / width};
  }
  return {kResizeShorter * width / height, kResizeShorter};
}

// Where a window `extra` pixels smaller than the image starts, so that it is centered. A half
// pixel rounds to even, as torchvision's CenterCrop does.
inline int crop_offset(int extra) {
  int half = extra / 2;
  if (extra % 2 != 0 && half % 2 != 0) {
    ++half;
  }
  return half;
}

// The image resized and cropped to kCropSize x kCropSize, as RGB.
inline cv::Mat center_crop(const cv::Mat& bgr, int resize_filter) {
  const cv::Size size = resized_size(bgr.cols, bgr.rows);
  // Shrinking averages areas, closer than OpenCV's bilinear or bicubic to the Pillow filters the
  // models were evaluated with. The model's own filter enlarges.
  const bool shrinks = size.width < bgr.cols && size.height < bgr.rows;
  cv::Mat resized;
  cv::resize(bgr, resized, size, 0, 0, shrinks ? cv::INTER_AREA : resize_filter);
  const cv::Rect window(crop_offset(size.width - kCropSize), crop_offset(size.height - kCropSize),
                        kCropSize, kCropSize);
  cv::Mat rgb;
  cv::cvtColor(resized(window), rgb, cv::COLOR_BGR2RGB);
  return rgb;
}

} // namespace preprocess
