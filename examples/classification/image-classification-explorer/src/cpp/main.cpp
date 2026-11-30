// Copyright 2026 SiMa Technologies, Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Classifies a folder of images with several ImageNet models and compares their top-1 classes.
// Each model classifies every image in turn. The CPU resizes and crops each image as the model was
// evaluated, and Neat normalizes it and runs the model.

#include "neat.h"
#include "sima_examples/config.h"
#include "sima_examples/example_utils.h"
#include "sima_examples/image_folder.h"
#include "sima_examples/labels.h"
#include "utils/classify.h"
#include "utils/preprocess.h"
#include "utils/report.h"

#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace neat = simaai::neat;

namespace {

fs::path parse_args(int argc, char** argv) {
  const fs::path adjacent_config = fs::path(argv[0]).parent_path() / "config.yaml";
  fs::path config_path = fs::exists(adjacent_config)
                             ? adjacent_config
                             : sima_examples::default_config_path(SIMANEAT_APPS_EXAMPLE_SOURCE_DIR);
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--config" && i + 1 < argc) {
      config_path = argv[++i];
    } else {
      throw std::runtime_error("usage: " + std::string(argv[0]) + " [--config <path>]");
    }
  }
  return config_path;
}

// RGB images already cropped to the model's input size, normalized as for ImageNet.
neat::Model::Options model_options() {
  neat::Model::Options options;
  options.preprocess.kind = neat::InputKind::Image;
  options.preprocess.color_convert.input_format = neat::PreprocessColorFormat::RGB;
  options.preprocess.preset = neat::NormalizePreset::ImageNet;
  return options;
}

neat::Tensor image_tensor(const cv::Mat& rgb) {
  return neat::Tensor::from_cv_mat(rgb, neat::ImageSpec::PixelFormat::RGB);
}

// The model's top-1 class for each image, in image order.
std::vector<classify::Prediction> classify_images(neat::Model& model,
                                                  const std::vector<fs::path>& paths,
                                                  int resize_filter,
                                                  const std::vector<std::string>& labels) {
  std::vector<classify::Prediction> predictions;
  for (const fs::path& path : paths) {
    // Cropped on the CPU: Neat's center crop has no bicubic filter (sima-neat/core#1342).
    const cv::Mat rgb = preprocess::center_crop(sima_examples::read_image(path), resize_filter);
    const neat::TensorList outputs = model.run(neat::TensorList{image_tensor(rgb)});
    predictions.push_back(
        classify::top_prediction(sima_examples::tensor_to_floats(outputs.at(0)), labels));
  }
  return predictions;
}

int run_app(const fs::path& config_path) {
  const auto config = sima_examples::Config::load(config_path);
  const auto paths = sima_examples::image_paths(config.string("input.source"));
  report::ModelResults results;
  for (const auto& entry : config.mapping_list("model")) {
    const std::string model_id = entry.string("id");
    const int resize_filter = entry.choice("id", preprocess::kResizeFilters);
    const auto labels = sima_examples::load_labels(entry.string("labels"));
    const fs::path model_path = fs::absolute(config_path).parent_path() / entry.string("path");
    std::cout << "Classifying " << paths.size() << " images with " << model_id << std::endl;
    // Destroyed at the end of this iteration, so the models take the MLA one at a time.
    neat::Model model(model_path.string(), model_options());
    results.emplace_back(model_id, classify_images(model, paths, resize_filter, labels));
  }

  for (size_t index = 0; index < paths.size(); ++index) {
    std::cout << report::summary_line(index, paths, results) << "\n";
  }
  const fs::path output_dir = config.string("output.dir");
  fs::create_directories(output_dir);
  const fs::path csv_path = output_dir / "classifications.csv";
  report::write_csv(csv_path, paths, results);
  std::cout << "Done: " << paths.size() << " images, " << results.size() << " models -> "
            << csv_path.string() << std::endl;
  return 0;
}

} // namespace

int main(int argc, char** argv) {
  try {
    return run_app(parse_args(argc, argv));
  } catch (const std::exception& error) {
    std::cerr << "[ERR] " << error.what() << "\n";
    return 1;
  }
}
