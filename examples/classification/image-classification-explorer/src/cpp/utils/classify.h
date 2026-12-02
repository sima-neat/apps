// Copyright 2026 SiMa Technologies, Inc.
// SPDX-License-Identifier: Apache-2.0

// Turn a model's class scores into its top-1 class, and compare the models' classes. Mirrors
// utils/classify.py in the Python implementation.

#pragma once

#include <algorithm>
#include <cmath>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace classify {

struct Prediction {
  int class_id = 0;
  std::string label;
  double probability = 0.0;
};

// The highest-scoring class, with its softmax probability over every class.
inline Prediction top_prediction(const std::vector<float>& scores,
                                 const std::vector<std::string>& labels) {
  if (scores.size() != labels.size()) {
    throw std::runtime_error("the model scores " + std::to_string(scores.size()) +
                             " classes, but its labels file has " + std::to_string(labels.size()));
  }
  const auto top = std::max_element(scores.begin(), scores.end());
  const int class_id = static_cast<int>(top - scores.begin());
  // Softmax at the top class: exp(0) over the sum of exp(score - top score).
  double sum = 0.0;
  for (const float score : scores) {
    sum += std::exp(static_cast<double>(score) - static_cast<double>(*top));
  }
  return {class_id, labels[static_cast<size_t>(class_id)], 1.0 / sum};
}

// Whether every model chose the same class. Class IDs, not labels, because two ImageNet classes
// are both called "crane".
inline bool agreement(const std::vector<Prediction>& predictions) {
  std::set<int> class_ids;
  for (const auto& prediction : predictions) {
    class_ids.insert(prediction.class_id);
  }
  return class_ids.size() == 1;
}

} // namespace classify
