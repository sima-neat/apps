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

// Estimates the depth of every image in a folder with Depth Anything 3 Small.
// Neat resizes, crops, and normalizes each image as the model expects, and runs the model. The
// application saves the image, its depth, and the model's confidence side by side.

#include "neat.h"
#include "sima_examples/config.h"
#include "sima_examples/example_utils.h"
#include "sima_examples/image_folder.h"
#include "utils/visualize.h"

#include <opencv2/imgcodecs.hpp>

#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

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

// BGR images of any size: scaled to cover the model input, its center cut out, and normalized as
// for ImageNet.
neat::Model::Options model_options() {
  neat::Model::Options options;
  options.preprocess.kind = neat::InputKind::Image;
  options.preprocess.color_convert.input_format = neat::PreprocessColorFormat::BGR;
  options.preprocess.resize.mode = neat::ResizeMode::Crop;
  // Antialiased, so an image much larger than the model input does not alias when shrunk.
  options.preprocess.resize.interpolation = neat::ResizeInterpolation::BilinearAntialiased;
  options.preprocess.preset = neat::NormalizePreset::ImageNet;
  return options;
}

neat::Tensor image_tensor(const cv::Mat& bgr) {
  return neat::Tensor::from_cv_mat(bgr, neat::ImageSpec::PixelFormat::BGR);
}

cv::Mat output_map(const neat::Tensor& tensor) {
  return visualize::plane(sima_examples::tensor_to_floats(tensor), tensor.shape);
}

int run_app(const fs::path& config_path) {
  const auto config = sima_examples::Config::load(config_path);
  const auto paths = sima_examples::image_paths(config.string("input.source"));
  const fs::path output_dir = config.string("output.dir");
  fs::create_directories(output_dir);
  const fs::path model_path = fs::absolute(config_path).parent_path() / config.string("model.path");
  neat::Model model(model_path.string(), model_options());

  for (size_t index = 0; index < paths.size(); ++index) {
    const cv::Mat bgr = sima_examples::read_image(paths[index]);
    const neat::TensorList outputs = model.run(neat::TensorList{image_tensor(bgr)});
    if (outputs.size() != 2) {
      throw std::runtime_error("expected depth and depth_conf outputs, got " +
                               std::to_string(outputs.size()) + " tensors");
    }
    const cv::Mat view =
        visualize::depth_view(bgr, output_map(outputs.at(0)), output_map(outputs.at(1)));
    const fs::path out_path = output_dir / (paths[index].stem().string() + ".png");
    if (!cv::imwrite(out_path.string(), view)) {
      throw std::runtime_error("cannot write " + out_path.string());
    }
    std::cout << "[" << index + 1 << "/" << paths.size() << "] " << paths[index].filename().string()
              << " -> " << out_path.filename().string() << "\n";
  }

  std::cout << "Done: " << paths.size() << " images -> " << output_dir.string() << std::endl;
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
