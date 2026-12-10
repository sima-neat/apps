/**
 * @example face-detector.cpp
 * Finds the faces in every image in a folder with RetinaFace, and saves annotated copies.
 * Neat letterboxes each image to the model input, subtracts RetinaFace's BGR mean, and runs the
 * model. The application decodes the faces and their five landmarks on the host.
 *
 * Usage: face-detector [--config <path>]
 */
#include "neat.h"
#include "sima_examples/example_utils.h"
#include "sima_examples/config.h"
#include "sima_examples/image_folder.h"
#include "sima_examples/letterbox.h"
#include "utils/retinaface.h"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

namespace {

using retinaface::Detection;
using retinaface::kInferH;
using retinaface::kInferW;

// RetinaFace's per-channel BGR mean, in pixel values.
constexpr float kBgrMean[3] = {104.0f, 117.0f, 123.0f};
// The gray of the letterbox bars, in pixel values. RetinaFace was given 0 after the mean was
// subtracted, which is about this gray before it.
constexpr int kPadValue = 114;

// The INT8 step of the model's input, 1 / the scale the package quantizes it with.
float quantization_step(const std::string& model_path) {
  simaai::neat::Model probe(model_path);
  const float scale = probe.resolved_preprocess_plan().effective.quantize.scale;
  if (!(scale > 0.0f)) {
    throw std::runtime_error(model_path + ": the package gives no input quantization scale");
  }
  return 1.0f / scale;
}

// The largest image the model accepts: width, height.
using ImageSize = std::pair<int, int>;

// BGR images of any size up to max_size: letterboxed to the model input with gray bars, minus
// RetinaFace's BGR mean, in pixel values. `step` is quantization_step().
simaai::neat::Model::Options model_options(float step, ImageSize max_size) {
  simaai::neat::Model::Options options;
  options.preprocess.kind = simaai::neat::InputKind::Image;
  options.preprocess.color_convert.input_format = simaai::neat::PreprocessColorFormat::BGR;
  options.preprocess.input_max_width = max_size.first;
  options.preprocess.input_max_height = max_size.second;
  // RetinaFace was trained on BGR, so the channels stay in that order. Auto gives RGB for this
  // package.
  options.preprocess.color_convert.output_format = simaai::neat::PreprocessColorFormat::BGR;
  options.preprocess.resize.mode = simaai::neat::ResizeMode::Letterbox;
  options.preprocess.resize.placement = simaai::neat::LetterboxPlacement::Center;
  options.preprocess.resize.pad_value = kPadValue;
  // The mode and the pad do not turn the resize on by themselves.
  options.preprocess.resize.enable = simaai::neat::AutoFlag::On;
  // Fixed source arithmetic subtracts the mean from the pixel values themselves, with no / 255,
  // so the model gets pixel - mean, as RetinaFace was trained. It needs the source
  // multiplier, the package's INT8 step, and an FP32 sampler: BilinearAntialiased.
  options.preprocess.resize.interpolation = simaai::neat::ResizeInterpolation::BilinearAntialiased;
  options.preprocess.rescale_factor = 1.0f;
  options.preprocess.quantization_step = step;
  options.preprocess.floating_conversion = simaai::neat::PreprocFloatingConversion::Legacy;
  // Neat's normalize mean is always in RGB order (Core documents normalization coefficients in
  // semantic RGB order, even for BGR output), so a BGR model's mean is passed reversed:
  // (123, 117, 104). See
  // https://github.com/sima-neat/core/blob/main/docs/develop-apps/advanced-concepts/data-model-contracts/image-transforms.md
  // The fixed arithmetic above is needed as well. On a DevKit the outputs differed from those
  // for pixel - (104, 117, 123) computed on the host by 0.50 on average with the mean in BGR
  // order, 0.25 reversed, 0.019 reversed with the fixed arithmetic, and 0.0 for the host
  // tensor itself.
  options.preprocess.normalize.mean = {kBgrMean[2], kBgrMean[1], kBgrMean[0]};
  options.preprocess.normalize.stddev = {1.0f, 1.0f, 1.0f};
  options.preprocess.normalize.has_explicit_stats = true;
  return options;
}

// Why the model cannot take an image of this size, or "" when it can.
std::string size_problem(int width, int height, ImageSize max_size) {
  if (width > max_size.first || height > max_size.second) {
    return std::to_string(width) + "x" + std::to_string(height) +
           " is larger than inference.input_max_width x inference.input_max_height (" +
           std::to_string(max_size.first) + "x" + std::to_string(max_size.second) + ")";
  }
  return "";
}

static void draw_detections(cv::Mat& bgr, const std::vector<Detection>& dets) {
  for (size_t i = 0; i < dets.size(); ++i) {
    const auto& d = dets[i];
    if (!std::isfinite(d.x1) || !std::isfinite(d.y1) || !std::isfinite(d.x2) ||
        !std::isfinite(d.y2)) {
      throw std::runtime_error("non-finite face detection box at index " + std::to_string(i));
    }
    if (!std::isfinite(d.score)) {
      throw std::runtime_error("non-finite face detection score at index " + std::to_string(i));
    }
    const cv::Point p1(static_cast<int>(std::lround(d.x1)), static_cast<int>(std::lround(d.y1)));
    const cv::Point p2(static_cast<int>(std::lround(d.x2)), static_cast<int>(std::lround(d.y2)));
    cv::rectangle(bgr, p1, p2, cv::Scalar(0, 255, 0), 2);
    cv::putText(bgr, std::to_string(d.score).substr(0, 5), cv::Point(p1.x, std::max(0, p1.y - 5)),
                cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 255, 0), 2);
    if (d.landmarks.has_value()) {
      const auto& lm = *d.landmarks;
      for (int j = 0; j < 10; j += 2) {
        if (!std::isfinite(lm[static_cast<size_t>(j)]) ||
            !std::isfinite(lm[static_cast<size_t>(j + 1)])) {
          throw std::runtime_error("non-finite face landmark at detection index " +
                                   std::to_string(i));
        }
        cv::circle(bgr,
                   cv::Point(static_cast<int>(std::lround(lm[static_cast<size_t>(j)])),
                             static_cast<int>(std::lround(lm[static_cast<size_t>(j + 1)]))),
                   2, cv::Scalar(0, 0, 255), -1);
      }
    }
  }
}

static fs::path config_path_from_args(int argc, char** argv) {
  fs::path config_path = sima_examples::default_config_path(SIMANEAT_APPS_EXAMPLE_SOURCE_DIR);
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--config") {
      if (i + 1 >= argc) {
        throw std::runtime_error("--config requires a path");
      }
      config_path = argv[++i];
    } else if (arg == "--help" || arg == "-h") {
      std::cout << "Usage: " << argv[0] << " [--config <path>]\n";
      std::exit(0);
    } else {
      throw std::runtime_error("unknown argument: " + arg);
    }
  }
  return config_path;
}

} // namespace

int main(int argc, char** argv) {
  std::cout.setf(std::ios::unitbuf);
  std::cerr.setf(std::ios::unitbuf);

  try {
    const fs::path config_path = config_path_from_args(argc, argv);
    const auto config = sima_examples::Config::load(config_path);
    // A relative model.path starts at the config file.
    const std::string model_path =
        (fs::absolute(config_path).parent_path() / config.string("model.path")).string();
    const fs::path output_dir = config.string("output.dir");
    const auto min_score = static_cast<float>(config.number("inference.min_score"));
    const auto nms_iou = static_cast<float>(config.number("inference.nms_iou"));
    const int max_detections = config.integer("inference.max_detections");
    const ImageSize max_size{config.integer("inference.input_max_width"),
                             config.integer("inference.input_max_height")};
    const std::vector<fs::path> image_paths =
        sima_examples::image_paths(config.string("input.source"));
    if (!fs::exists(model_path)) {
      throw std::runtime_error("model does not exist: " + model_path);
    }

    simaai::neat::Model model(model_path, model_options(quantization_step(model_path), max_size));

    std::vector<Detection> dets;

    fs::create_directories(output_dir);
    int processed = 0;
    int failed = 0;
    for (size_t index = 1; index <= image_paths.size(); ++index) {
      const fs::path& image_path = image_paths[index - 1];
      cv::Mat bgr_u8 = cv::imread(image_path.string(), cv::IMREAD_COLOR);
      if (bgr_u8.empty()) {
        throw std::runtime_error("failed to read image: " + image_path.string());
      }
      const std::string problem = size_problem(bgr_u8.cols, bgr_u8.rows, max_size);
      if (!problem.empty()) {
        std::cerr << "[ERR] " << image_path.filename().string() << ": " << problem << "\n";
        ++failed;
        continue;
      }
      const simaai::neat::TensorList out_tensors = model.run(simaai::neat::TensorList{
          simaai::neat::Tensor::from_cv_mat(bgr_u8, simaai::neat::ImageSpec::PixelFormat::BGR)});
      const sima_examples::Letterbox fit =
          sima_examples::letterbox(bgr_u8.cols, bgr_u8.rows, kInferW, kInferH);
      retinaface::decode_outputs(out_tensors, dets, fit, min_score, nms_iou, max_detections);

      cv::Mat overlay = bgr_u8.clone();
      draw_detections(overlay, dets);
      const fs::path output_path = output_dir / (image_path.stem().string() + "_retinaface.png");
      if (!cv::imwrite(output_path.string(), overlay)) {
        throw std::runtime_error("failed to write: " + output_path.string());
      }
      ++processed;
      std::cout << "[" << index << "/" << image_paths.size() << "] "
                << image_path.filename().string() << ": " << dets.size() << " detections -> "
                << output_path.filename().string() << "\n";
    }
    std::cout << "Done: " << processed << " images processed\n";
    return failed > 0 ? 1 : 0;
  } catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 2;
  }
}
