// Copyright 2026 SiMa Technologies, Inc.
// SPDX-License-Identifier: Apache-2.0

// Face recognition on the host: the ArcFace alignment, the gallery of known people, and matching.
// Mirrors utils/recognition.py in the Python implementation.

#pragma once

#include "sima_examples/image_folder.h"
#include "scrfd.h"

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <functional>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace recognition {

constexpr int kArcFaceSize = 112;
// Where ArcFace expects the five landmarks in its 112x112 input, from InsightFace: left eye,
// right eye, nose tip, left mouth corner, right mouth corner.
inline const std::array<cv::Point2d, 5> kArcFaceTemplate = {{{38.2946, 51.6963},
                                                             {73.5318, 51.5014},
                                                             {56.0252, 71.7366},
                                                             {41.5493, 92.3655},
                                                             {70.7299, 92.2041}}};

using Embedding = std::vector<float>;

// The known people: embeddings[i] is the unit-length mean embedding of names[i].
struct Gallery {
  std::vector<std::string> names;
  std::vector<Embedding> embeddings;
};

inline Embedding unit(Embedding vector) {
  double norm = 0.0;
  for (const float value : vector) {
    norm += static_cast<double>(value) * value;
  }
  const double scale = 1.0 / std::max(std::sqrt(norm), 1e-12);
  for (float& value : vector) {
    value = static_cast<float>(value * scale);
  }
  return vector;
}

// The least-squares rotation, uniform scale, and shift that moves `landmarks` onto
// kArcFaceTemplate, as a 2x3 matrix: x' = a*x - b*y + c and y' = b*x + a*y + d.
inline cv::Mat similarity_transform(const std::array<cv::Point2f, 5>& landmarks) {
  cv::Point2d source_mean, target_mean;
  for (std::size_t i = 0; i < landmarks.size(); ++i) {
    source_mean += cv::Point2d(landmarks[i]) / 5.0;
    target_mean += kArcFaceTemplate[i] / 5.0;
  }
  double spread = 0.0, dot = 0.0, cross = 0.0;
  for (std::size_t i = 0; i < landmarks.size(); ++i) {
    const cv::Point2d p = cv::Point2d(landmarks[i]) - source_mean;
    const cv::Point2d q = kArcFaceTemplate[i] - target_mean;
    spread += p.x * p.x + p.y * p.y;
    dot += p.x * q.x + p.y * q.y;
    cross += p.x * q.y - p.y * q.x;
  }
  if (spread <= 0.0) {
    throw std::runtime_error("face landmarks are all at one point");
  }
  const double a = dot / spread;
  const double b = cross / spread;
  const double c = target_mean.x - a * source_mean.x + b * source_mean.y;
  const double d = target_mean.y - b * source_mean.x - a * source_mean.y;
  return (cv::Mat_<double>(2, 3) << a, -b, c, b, a, d);
}

// ArcFace's input for one face: the 112x112 crop that puts its landmarks where ArcFace expects
// them, RGB, float32 in [-1, 1]. Pixels outside the image are black, as in InsightFace's alignment.
inline cv::Mat aligned_face(const cv::Mat& bgr, const std::array<cv::Point2f, 5>& landmarks) {
  cv::Mat crop;
  cv::warpAffine(bgr, crop, similarity_transform(landmarks), cv::Size(kArcFaceSize, kArcFaceSize),
                 cv::INTER_LINEAR);
  cv::cvtColor(crop, crop, cv::COLOR_BGR2RGB);
  cv::Mat input;
  crop.convertTo(input, CV_32FC3, 1.0 / 127.5, -1.0);
  return input;
}

// One person per subfolder of `folder`, named after it: the mean embedding of their photos.
// `embed_photo` returns the embedding of a photo's best face, or nothing when it finds no face. A
// photo without a face is skipped with a warning, and a person without one is left out.
inline Gallery
load_gallery(const std::filesystem::path& folder,
             const std::function<std::optional<Embedding>(const cv::Mat&)>& embed_photo) {
  if (!std::filesystem::is_directory(folder)) {
    throw std::runtime_error("app.gallery_dir is not a folder: " + folder.string());
  }
  std::vector<std::filesystem::path> people;
  for (const auto& entry : std::filesystem::directory_iterator(folder)) {
    if (entry.is_directory()) {
      people.push_back(entry.path());
    }
  }
  std::sort(people.begin(), people.end());
  Gallery gallery;
  for (const auto& person : people) {
    std::vector<Embedding> found;
    for (const auto& photo : sima_examples::image_paths(person)) {
      auto embedding = embed_photo(sima_examples::read_image(photo));
      if (!embedding.has_value()) {
        std::cerr << "[warn] no face in " << photo.string() << "; skipped\n";
        continue;
      }
      found.push_back(std::move(*embedding));
    }
    if (found.empty()) {
      continue;
    }
    Embedding mean(found.front().size(), 0.0f);
    for (const auto& embedding : found) {
      for (std::size_t i = 0; i < mean.size(); ++i) {
        mean[i] += embedding[i] / static_cast<float>(found.size());
      }
    }
    gallery.names.push_back(person.filename().string());
    gallery.embeddings.push_back(unit(std::move(mean)));
  }
  if (gallery.names.empty()) {
    throw std::runtime_error("app.gallery_dir: no face found in a person folder of " +
                             folder.string());
  }
  return gallery;
}

// The gallery index of the person the unit-length `embedding` shows, or -1. The best cosine
// similarity must reach `threshold` and lead the second best by `margin`, so a near tie names
// nobody.
inline int match(const Embedding& embedding, const Gallery& gallery, double threshold,
                 double margin) {
  int best = -1;
  double best_similarity = -1.0;
  double runner_up = -1.0;
  for (std::size_t person = 0; person < gallery.embeddings.size(); ++person) {
    double similarity = 0.0;
    for (std::size_t i = 0; i < embedding.size(); ++i) {
      similarity += static_cast<double>(embedding[i]) * gallery.embeddings[person][i];
    }
    if (similarity > best_similarity) {
      runner_up = best_similarity;
      best_similarity = similarity;
      best = static_cast<int>(person);
    } else if (similarity > runner_up) {
      runner_up = similarity;
    }
  }
  return best_similarity < threshold || best_similarity - runner_up < margin ? -1 : best;
}

} // namespace recognition
