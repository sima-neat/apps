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
#include "sima_examples/letterbox.h"
#include "utils/retinaface.h"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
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

// BGR images of any size within the default capacity: letterboxed to the model input with gray
// bars, minus RetinaFace's BGR mean, in pixel values. `step` is quantization_step().
simaai::neat::Model::Options model_options(float step) {
  simaai::neat::Model::Options options;
  options.preprocess.kind = simaai::neat::InputKind::Image;
  options.preprocess.color_convert.input_format = simaai::neat::PreprocessColorFormat::BGR;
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
  // Core gap: with BGR output, Neat seems to apply the mean in RGB order. On a DevKit the
  // outputs differed from those for pixel - (104, 117, 123) computed on the host by 0.50 on
  // average with the mean in BGR order, 0.25 reversed, and 0.019 reversed with the fixed
  // arithmetic above.
  options.preprocess.normalize.mean = {kBgrMean[2], kBgrMean[1], kBgrMean[0]};
  options.preprocess.normalize.stddev = {1.0f, 1.0f, 1.0f};
  options.preprocess.normalize.has_explicit_stats = true;
  return options;
}

static void draw_detections(cv::Mat& bgr, const std::vector<Detection>& dets, int max_draw) {
  const size_t limit =
      (max_draw > 0) ? std::min(dets.size(), static_cast<size_t>(max_draw)) : dets.size();
  for (size_t i = 0; i < limit; ++i) {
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

struct Config {
  fs::path input_dir;
  std::string model = "models/retinaface_mobilenet25_mod_0_mpk.tar.gz";
  fs::path output_dir;
  float conf = 0.4f;
  float nms = 0.4f;
  int keep_top_k = 750;
  int max_draw = 50;
};

static bool is_image_file(const fs::path& path) {
  std::string ext = path.extension().string();
  std::transform(ext.begin(), ext.end(), ext.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp";
}

static std::vector<fs::path> image_paths_in_dir(const fs::path& input_dir) {
  std::vector<fs::path> images;
  for (const auto& entry : fs::directory_iterator(input_dir)) {
    if (entry.is_regular_file() && is_image_file(entry.path())) {
      images.push_back(entry.path());
    }
  }
  std::sort(images.begin(), images.end());
  return images;
}

static Config load_config(const fs::path& path) {
  const auto raw = sima_examples::Config::load(path);
  Config cfg;
  cfg.model = raw.string_or("model.path", "models/retinaface_mobilenet25_mod_0_mpk.tar.gz");
  cfg.input_dir = raw.string_or("io.input_dir", "assets/datasets/coco");
  cfg.output_dir = raw.string_or("io.output_dir", "sandbox/face-detector");
  cfg.conf = static_cast<float>(raw.double_or("decode.confidence_threshold", 0.4));
  cfg.nms = static_cast<float>(raw.double_or("decode.nms_iou", 0.4));
  cfg.keep_top_k = raw.int_or("decode.keep_top_k", 750);
  cfg.max_draw = raw.int_or("decode.max_draw", 50);
  if (cfg.conf < 0.0f || cfg.conf > 1.0f) {
    throw std::runtime_error("decode.confidence_threshold must be in [0.0, 1.0]");
  }
  if (cfg.nms < 0.0f || cfg.nms > 1.0f) {
    throw std::runtime_error("decode.nms_iou must be in [0.0, 1.0]");
  }
  if (cfg.keep_top_k < 1 || cfg.max_draw < 0) {
    throw std::runtime_error("decode top/max values must be valid");
  }
  return cfg;
}

static Config parse_config(int argc, char** argv) {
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
  return load_config(config_path);
}

} // namespace

int main(int argc, char** argv) {
  std::cout.setf(std::ios::unitbuf);
  std::cerr.setf(std::ios::unitbuf);

  try {
    const Config args = parse_config(argc, argv);
    if (!fs::is_directory(args.input_dir)) {
      throw std::runtime_error("input_dir does not exist: " + args.input_dir.string());
    }
    if (!fs::exists(args.model)) {
      throw std::runtime_error("model does not exist: " + args.model);
    }

    const std::vector<fs::path> image_paths = image_paths_in_dir(args.input_dir);
    if (image_paths.empty()) {
      throw std::runtime_error("no images found in: " + args.input_dir.string());
    }

    simaai::neat::Model model(args.model, model_options(quantization_step(args.model)));

    std::vector<Detection> dets;

    fs::create_directories(args.output_dir);
    int processed = 0;
    for (const fs::path& image_path : image_paths) {
      cv::Mat bgr_u8 = cv::imread(image_path.string(), cv::IMREAD_COLOR);
      if (bgr_u8.empty()) {
        throw std::runtime_error("failed to read image: " + image_path.string());
      }
      const simaai::neat::TensorList out_tensors = model.run(simaai::neat::TensorList{
          simaai::neat::Tensor::from_cv_mat(bgr_u8, simaai::neat::ImageSpec::PixelFormat::BGR)});
      const sima_examples::Letterbox fit =
          sima_examples::letterbox(bgr_u8.cols, bgr_u8.rows, kInferW, kInferH);
      std::cout << "Model produced " << out_tensors.size() << " tensor(s)\n";
      for (size_t i = 0; i < out_tensors.size(); ++i) {
        const auto& t = out_tensors[i];
        std::cout << "  [" << i << "] dtype=" << static_cast<int>(t.dtype) << " shape=[";
        for (size_t d = 0; d < t.shape.size(); ++d) {
          std::cout << t.shape[d] << (d + 1 < t.shape.size() ? "," : "");
        }
        std::cout << "]\n";
      }

      retinaface::decode_outputs(out_tensors, dets, fit, args.conf, args.nms, args.keep_top_k);

      std::cout << "Detections: " << dets.size() << "\n";
      for (size_t i = 0; i < std::min<size_t>(dets.size(), 20); ++i) {
        const auto& d = dets[i];
        std::cout << "  [" << i << "] score=" << d.score << " box=[" << d.x1 << "," << d.y1 << ","
                  << d.x2 << "," << d.y2 << "]\n";
      }

      cv::Mat overlay = bgr_u8.clone();
      draw_detections(overlay, dets, args.max_draw);
      const fs::path output_path =
          args.output_dir / (image_path.stem().string() + "_retinaface.png");
      if (!cv::imwrite(output_path.string(), overlay)) {
        throw std::runtime_error("failed to write: " + output_path.string());
      }
      ++processed;
      std::cout << "[" << processed << "/" << image_paths.size() << "] "
                << image_path.filename().string() << ": " << dets.size() << " detections -> "
                << output_path.filename().string() << "\n";
    }
    std::cout << "Done: " << processed << " images processed\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 2;
  }
}
