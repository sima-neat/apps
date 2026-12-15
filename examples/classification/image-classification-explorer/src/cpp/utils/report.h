// Copyright 2026 SiMa Technologies, Inc.
// SPDX-License-Identifier: Apache-2.0

// Print each image's classes and write them all to a CSV file. Mirrors utils/report.py in the
// Python implementation.

#pragma once

#include "classify.h"

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace report {

// Each model's ID and its prediction for every image, in image order.
using ModelResults = std::vector<std::pair<std::string, std::vector<classify::Prediction>>>;

inline std::string fixed(double value, int decimals) {
  std::ostringstream out;
  out << std::fixed << std::setprecision(decimals) << value;
  return out.str();
}

// A CSV field, quoted only when it holds a comma, a quote, or a line break.
inline std::string csv_field(const std::string& value) {
  if (value.find_first_of(",\"\r\n") == std::string::npos) {
    return value;
  }
  std::string quoted = "\"";
  for (const char c : value) {
    quoted += c == '"' ? std::string("\"\"") : std::string(1, c);
  }
  return quoted + "\"";
}

// The top-1 class of each model for image `index`, and whether the models agree.
inline std::string summary_line(size_t index, const std::vector<std::filesystem::path>& paths,
                                const ModelResults& results) {
  std::vector<classify::Prediction> predictions;
  std::string line = "[" + std::to_string(index + 1) + "/" + std::to_string(paths.size()) + "] " +
                     paths[index].filename().string() + ": ";
  for (const auto& [model_id, model_predictions] : results) {
    const classify::Prediction& prediction = model_predictions[index];
    line += (predictions.empty() ? "" : ", ") + model_id + " " + prediction.label + " (" +
            fixed(prediction.probability, 2) + ")";
    predictions.push_back(prediction);
  }
  return line + " -> " + (classify::agreement(predictions) ? "agree" : "disagree");
}

// One row per image and model, images in order and models in config order.
inline void write_csv(const std::filesystem::path& path,
                      const std::vector<std::filesystem::path>& paths,
                      const ModelResults& results) {
  std::ofstream out(path);
  out << "image,model,class_id,label,probability\n";
  for (size_t index = 0; index < paths.size(); ++index) {
    for (const auto& [model_id, predictions] : results) {
      const classify::Prediction& prediction = predictions[index];
      out << csv_field(paths[index].string()) << "," << csv_field(model_id) << ","
          << prediction.class_id << "," << csv_field(prediction.label) << ","
          << fixed(prediction.probability, 4) << "\n";
    }
  }
  out.close();
  if (!out) {
    throw std::runtime_error("cannot write " + path.string());
  }
}

} // namespace report
