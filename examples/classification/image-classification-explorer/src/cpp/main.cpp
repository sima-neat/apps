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
// Each model classifies every image in turn. Neat resizes, crops, and normalizes each image as the
// model was evaluated, and runs the model.

#include "neat.h"
#include "sima_examples/config.h"
#include "sima_examples/example_utils.h"
#include "sima_examples/image_folder.h"
#include "sima_examples/labels.h"
#include "utils/classify.h"
#include "utils/report.h"

#include <filesystem>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace neat = simaai::neat;

namespace {

// The ImageNet classifiers this example was checked with. Another model needs an entry here.
const std::map<std::string, std::string> kModelIds = {{"resnet_50", "resnet_50"},
                                                      {"resnet_18", "resnet_18"},
                                                      {"densenet_121", "densenet_121"},
                                                      {"resnext_101_64x4d", "resnext_101_64x4d"}};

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

// BGR images of any size: shorter side to 256, center 224 x 224, normalized as for ImageNet.
neat::Model::Options model_options() {
  neat::Model::Options options;
  options.preprocess.kind = neat::InputKind::Image;
  options.preprocess.color_convert.input_format = neat::PreprocessColorFormat::BGR;
  options.preprocess.resize.mode = neat::ResizeMode::Crop;
  options.preprocess.resize.shorter_side = 256;
  // Antialiased, like the Pillow resize these models were evaluated with.
  options.preprocess.resize.interpolation = neat::ResizeInterpolation::BilinearAntialiased;
  options.preprocess.preset = neat::NormalizePreset::ImageNet;
  return options;
}

neat::Tensor image_tensor(const cv::Mat& bgr) {
  return neat::Tensor::from_cv_mat(bgr, neat::ImageSpec::PixelFormat::BGR);
}

// The model's top-1 class for each image, in image order.
std::vector<classify::Prediction> classify_images(neat::Model& model,
                                                  const std::vector<fs::path>& paths,
                                                  const std::vector<std::string>& labels) {
  std::vector<classify::Prediction> predictions;
  for (const fs::path& path : paths) {
    const cv::Mat bgr = sima_examples::read_image(path);
    const neat::TensorList outputs = model.run(neat::TensorList{image_tensor(bgr)});
    predictions.push_back(
        classify::top_prediction(sima_examples::tensor_to_floats(outputs.at(0)), labels));
  }
  return predictions;
}

int run_app(const fs::path& config_path) {
  const auto config = sima_examples::Config::load(config_path);
  config.require_set();
  const auto paths = sima_examples::image_paths(config.string("input.source"));
  const auto entries = config.mapping_list("model");
  if (entries.size() < 2) {
    throw std::runtime_error("model: needs at least two entries to compare");
  }
  report::ModelResults results;
  for (const auto& entry : entries) {
    const std::string model_id = entry.choice("id", kModelIds);
    const auto labels = sima_examples::load_labels(entry.string("labels"));
    const fs::path model_path = fs::absolute(config_path).parent_path() / entry.string("path");
    std::cout << "Classifying " << paths.size() << " images with " << model_id << std::endl;
    // Destroyed at the end of this iteration, so the models take the MLA one at a time.
    neat::Model model(model_path.string(), model_options());
    results.emplace_back(model_id, classify_images(model, paths, labels));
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
