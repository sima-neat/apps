// Copyright 2026 SiMa Technologies, Inc.
// SPDX-License-Identifier: Apache-2.0

// LightGlue (SiMa)'s steps around its model, and what the matches become. Mirrors
// utils/lightglue.py.

#pragma once

#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace matcher {

// LightGlue takes exactly 512 keypoints per image and has no padding mask.
inline constexpr int kKeypoints = 512;
// SuperPoint's input size, which LightGlue's keypoint normalization assumes.
inline const cv::Size kModelInputSize(640, 480);
// SuperPoint Open's score threshold for LightGlue (SiMa)'s MagicLeapDemoV1 profile.
inline constexpr float kScoreThreshold = 0.0005F;
// LightGlue (SiMa)'s learned keypoint projection (positional_encoder.projector.weight, [32, 2]).
// Each row turns a normalized keypoint into one rotary phase.
// clang-format off
inline constexpr std::array<std::array<double, 2>, 32> kLightGlueProjection{{
    {0.08318950235843658, 0.6774044632911682},
    {0.2920153737068176, -1.3349378108978271},
    {-0.17980918288230896, 0.3783778250217438},
    {-1.7823086977005005, 0.07210353016853333},
    {4.744513988494873, 0.04180072993040085},
    {-0.6157473921775818, -0.5543196201324463},
    {0.5716578364372253, -0.7401420474052429},
    {0.9733695387840271, 0.8295098543167114},
    {-0.2004658728837967, 0.27083060145378113},
    {1.287962794303894, -1.4621189832687378},
    {-0.19961653649806976, 2.511103630065918},
    {-1.2951748371124268, -1.531430959701538},
    {-0.019307244569063187, -0.262973815202713},
    {-0.5902109146118164, -3.9794089794158936},
    {0.4916444718837738, -0.07793774455785751},
    {-2.10978627204895, -1.044113278388977},
    {-0.7042346000671387, 1.3306858539581299},
    {0.2637191712856293, -0.06063549965620041},
    {0.08325491845607758, -0.4559934139251709},
    {-1.1780943870544434, -1.8275517225265503},
    {-0.24958890676498413, -0.008069454692304134},
    {-2.4558589458465576, 3.657297372817993},
    {-1.3794723749160767, 0.7489506602287292},
    {0.3159292936325073, -1.082567572593689},
    {-1.5829063653945923, -0.0016104200622066855},
    {0.510277271270752, 2.450988292694092},
    {-1.1056272983551025, 0.18773646652698517},
    {0.26688459515571594, -0.5642189383506775},
    {-0.6180219054222107, 0.06329232454299927},
    {-0.3679959177970886, 1.752336859703064},
    {0.5551366806030273, 1.0927859544754028},
    {0.462662011384964, 0.6437541842460632},
}};
// clang-format on

// One frame's 512 best keypoints, in pixels of the model's input.
struct Features {
  cv::Mat keypoints;   // CV_32F [512, 2], (x, y)
  cv::Mat descriptors; // CV_32F [512, 256], unit length
};

// Keypoint pairs, as indices into the reference's and the live frame's keypoints.
struct Matches {
  std::vector<int> reference;
  std::vector<int> live;
  std::vector<float> scores;
};

// Line endpoints in pixels of the composed frame, (x0, y0, x1, y1), and their scores.
struct MatchLines {
  std::vector<cv::Vec4i> endpoints;
  std::vector<float> scores;
};

// LightGlue's rotary encoding [N, 128] of 640x480 keypoints: normalize as
// ((x, y) - (320, 240)) / 320, project to 32 phases, then repeat each cos and sin twice.
inline cv::Mat lightglue_encoding(const cv::Mat& keypoints) {
  cv::Mat encoding(keypoints.rows, 128, CV_32F);
  for (int i = 0; i < keypoints.rows; ++i) {
    const double x = (keypoints.at<float>(i, 0) - 320.0) / 320.0;
    const double y = (keypoints.at<float>(i, 1) - 240.0) / 320.0;
    float* row = encoding.ptr<float>(i);
    for (std::size_t j = 0; j < kLightGlueProjection.size(); ++j) {
      const double phase = x * kLightGlueProjection[j][0] + y * kLightGlueProjection[j][1];
      row[2 * j] = row[2 * j + 1] = static_cast<float>(std::cos(phase));
      row[64 + 2 * j] = row[65 + 2 * j] = static_cast<float>(std::sin(phase));
    }
  }
  return encoding;
}

// The mutual best pairs of a CV_32F score matrix whose score exceeds the threshold.
inline Matches mutual_matches(const cv::Mat& scores, float threshold) {
  std::vector<int> best_live(scores.rows);
  std::vector<int> best_reference(scores.cols, 0);
  std::vector<float> column_best(scores.cols, -std::numeric_limits<float>::infinity());
  for (int i = 0; i < scores.rows; ++i) {
    const float* row = scores.ptr<float>(i);
    best_live[i] = static_cast<int>(std::max_element(row, row + scores.cols) - row);
    for (int j = 0; j < scores.cols; ++j) {
      if (row[j] > column_best[j]) {
        column_best[j] = row[j];
        best_reference[j] = i;
      }
    }
  }
  Matches matches;
  for (int i = 0; i < scores.rows; ++i) {
    const int live = best_live[i];
    const float best = scores.at<float>(i, live);
    if (best_reference[live] == i && best > threshold) {
      matches.reference.push_back(i);
      matches.live.push_back(live);
      matches.scores.push_back(best);
    }
  }
  return matches;
}

// The matches in LightGlue's output, the probability that each two keypoints match.
inline Matches lightglue_matches(const std::vector<float>& scores, float threshold) {
  constexpr std::size_t kScores = std::size_t{kKeypoints} * kKeypoints;
  if (scores.size() != kScores) {
    throw std::runtime_error("LightGlue returned " + std::to_string(scores.size()) +
                             " scores, expected " + std::to_string(kScores));
  }
  // mutual_matches only reads the matrix, so dropping const here writes nothing.
  return mutual_matches(cv::Mat(kKeypoints, kKeypoints, CV_32F, const_cast<float*>(scores.data())),
                        threshold);
}

// One line per match, weakest first so strongest draw on top. `scale` maps model-input pixels
// (sima-neat/core#1328) to the frame, and `width` is one frame's width.
inline MatchLines match_lines(const Matches& matches, const Features& reference,
                              const Features& live, cv::Point2f scale, int width) {
  std::vector<std::size_t> order(matches.scores.size());
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
    return matches.scores[a] < matches.scores[b];
  });
  MatchLines lines;
  for (const std::size_t k : order) {
    const float* start = reference.keypoints.ptr<float>(matches.reference[k]);
    const float* end = live.keypoints.ptr<float>(matches.live[k]);
    lines.endpoints.emplace_back(cvRound(start[0] * scale.x), cvRound(start[1] * scale.y),
                                 cvRound(end[0] * scale.x + static_cast<float>(width)),
                                 cvRound(end[1] * scale.y));
    lines.scores.push_back(matches.scores[k]);
  }
  return lines;
}

// The share of matches consistent with one camera motion (a fundamental matrix).
inline double inlier_ratio(const std::vector<cv::Vec4i>& endpoints) {
  if (endpoints.size() < 8) {
    return 0.0;
  }
  std::vector<cv::Point2f> start;
  std::vector<cv::Point2f> end;
  for (const cv::Vec4i& line : endpoints) {
    start.emplace_back(static_cast<float>(line[0]), static_cast<float>(line[1]));
    end.emplace_back(static_cast<float>(line[2]), static_cast<float>(line[3]));
  }
  cv::Mat inliers;
  cv::findFundamentalMat(start, end, cv::FM_RANSAC, 1.0, 0.999, inliers);
  return inliers.empty() ? 0.0
                         : static_cast<double>(cv::countNonZero(inliers)) /
                               static_cast<double>(endpoints.size());
}

// An H.264 level the encoder accepts, with its largest frame in macroblocks, macroblocks per
// second, and Main-profile bitrate in kbit/s (ITU-T H.264 Table A-1).
struct H264Level {
  const char* name;
  int max_frame_macroblocks;
  std::int64_t max_macroblocks_per_second;
  int max_bitrate_kbps;
};
inline constexpr std::array<H264Level, 6> kH264Levels{{
    {"4.0", 8192, 245760, 20000},
    {"4.1", 8192, 245760, 50000},
    {"4.2", 8704, 522240, 50000},
    {"5.0", 22080, 589824, 135000},
    {"5.1", 36864, 983040, 240000},
    {"5.2", 36864, 2073600, 240000},
}};

// The lowest H.264 level that holds the frame size, its macroblock rate, and the bitrate.
inline std::string encoder_level(int width, int height, int fps, int bitrate_kbps) {
  const int macroblocks = ((width + 15) / 16) * ((height + 15) / 16);
  for (const H264Level& level : kH264Levels) {
    if (macroblocks <= level.max_frame_macroblocks &&
        std::int64_t{macroblocks} * fps <= level.max_macroblocks_per_second &&
        bitrate_kbps <= level.max_bitrate_kbps) {
      return level.name;
    }
  }
  throw std::runtime_error(std::to_string(width) + "x" + std::to_string(height) + " at " +
                           std::to_string(fps) + " fps and " + std::to_string(bitrate_kbps) +
                           " kbit/s exceeds H.264 level 5.2");
}

} // namespace matcher
