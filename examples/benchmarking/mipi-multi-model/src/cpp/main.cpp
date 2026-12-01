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

// Runs one detection, segmentation, pose, classification, or depth model on a MIPI camera.
// Insight receives the camera's video and, for every detection, segmentation, or pose result, its
// boxes, outlines, or skeletons. Classification and depth results are printed.

#include "neat.h"
#include "sima_examples/config.h"
#include "sima_examples/detection_egress.h"
#include "sima_examples/example_utils.h"
#include "sima_examples/labels.h"
#include "sima_examples/pose_egress.h"
#include "sima_examples/pull_status.h"
#include "sima_examples/segmentation_egress.h"
#include "sima_examples/stop_signals.h"
#include "utils/results.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;
namespace neat = simaai::neat;
namespace groups = simaai::neat::nodes::groups;
namespace detection_egress = sima_examples::detection_egress;
namespace pose_egress = sima_examples::pose_egress;
namespace segmentation_egress = sima_examples::segmentation_egress;

namespace {

constexpr const char* kDetection = "object-detection";
constexpr const char* kSegmentation = "segmentation";
constexpr const char* kPose = "pose-estimation";
constexpr const char* kClassification = "classification";
constexpr const char* kDepth = "depth";
// Each ID's box decode, none for a model whose output the host reads, and its result type.
struct ModelKind {
  std::optional<neat::BoxDecodeType> decode_type;
  std::string result_type;
};
const std::map<std::string, ModelKind> kModelIds = {
    {"yolo26", {neat::BoxDecodeType::YoloV26, kDetection}},
    {"yolo26-seg", {neat::BoxDecodeType::YoloV26Seg, kSegmentation}},
    {"yolo26-pose", {neat::BoxDecodeType::YoloV26Pose, kPose}},
    {"ssd-mobilenet-v2", {neat::BoxDecodeType::Ssd, kDetection}},
    {"resnet-50", {std::nullopt, kClassification}},
    {"midas-small", {std::nullopt, kDepth}},
};
// SSD-MobileNet V2 scores the 91 COCO class IDs, whichever label file the config names.
constexpr int kSsdClasses = 91;
const std::map<std::string, std::string> kDataKeys = {{kSegmentation, "segments"},
                                                      {kPose, "poses"}};
// Printed, not sent: Insight has no depth message, and this example sends no classification
// message but prints the top class.
const std::map<std::string, std::string (*)(const std::vector<float>&)> kResultLines = {
    {kClassification, results::classification_line},
    {kDepth, results::depth_line},
};
constexpr std::chrono::seconds kPrintInterval{1};
// How long the app waits for a result, from the start and between results, before it stops with
// an error; the first result also waits for Core to build the pipeline on the first frame.
constexpr std::chrono::seconds kResultDeadline{30};
constexpr int kPullTimeoutMs = 100;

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

// The camera's NV12 frames in, prepared as each model was trained; for a detector, boxes out of
// Core's box decode.
neat::Model::Options model_options(const sima_examples::Config& config,
                                   std::optional<neat::BoxDecodeType> decode_type,
                                   const std::string& result_type,
                                   const neat::CameraInputOptions& camera, int max_detections) {
  neat::Model::Options options;
  options.preprocess.kind = neat::InputKind::Image;
  options.preprocess.enable = neat::AutoFlag::On;
  options.preprocess.color_convert.input_format = neat::PreprocessColorFormat::NV12;
  // Lets camera modes above Core's 1920x1080 default in.
  options.preprocess.input_max_width = static_cast<int>(camera.width);
  options.preprocess.input_max_height = static_cast<int>(camera.height);
  if (result_type == kClassification) {
    // ResNet-50's ImageNet evaluation: shorter side to 256, then the centered model input.
    options.preprocess.resize.mode = neat::ResizeMode::Crop;
    options.preprocess.resize.shorter_side = 256;
    // Antialiased, like the Pillow resize the model was evaluated with.
    options.preprocess.resize.interpolation = neat::ResizeInterpolation::BilinearAntialiased;
    options.preprocess.preset = neat::NormalizePreset::ImageNet;
    return options;
  }
  if (result_type == kDepth) {
    // MiDaS takes the whole frame resized to its square input, with ImageNet's statistics.
    options.preprocess.resize.enable = neat::AutoFlag::On;
    options.preprocess.resize.mode = neat::ResizeMode::Stretch;
    options.preprocess.preset = neat::NormalizePreset::ImageNet;
    return options;
  }
  if (decode_type == neat::BoxDecodeType::Ssd) {
    // The SSD decoder needs a Stretch resize; Core's default is Letterbox.
    options.preprocess.resize.enable = neat::AutoFlag::On;
    options.preprocess.resize.mode = neat::ResizeMode::Stretch;
    // TensorFlow's SSD-MobileNet V2 was trained on pixels scaled to -1 to 1: mean 0.5 and
    // stddev 0.5 per channel, on pixels scaled to 0-1.
    options.preprocess.normalize.mean = {0.5f, 0.5f, 0.5f};
    options.preprocess.normalize.stddev = {0.5f, 0.5f, 0.5f};
    options.preprocess.normalize.has_explicit_stats = true;
    options.preprocess.color_convert.output_format = neat::PreprocessColorFormat::RGB;
    options.num_classes = kSsdClasses;
  } else {
    options.preprocess.preset = neat::NormalizePreset::COCO_YOLO;
  }
  // The pose head scores one class, person, while the package declares the 80 COCO classes.
  if (decode_type == neat::BoxDecodeType::YoloV26Pose) {
    options.num_classes = 1;
  }
  options.decode_type = *decode_type;
  options.score_threshold = static_cast<float>(config.number("inference.min_score"));
  options.nms_iou_threshold = static_cast<float>(config.number("inference.nms_iou"));
  options.top_k = max_detections;
  return options;
}

// One of the camera's modes: width, height, and frame rate.
neat::CameraInputOptions camera_options(const sima_examples::Config& config) {
  neat::CameraInputOptions options;
  options.width = static_cast<std::uint32_t>(config.integer("input.width"));
  options.height = static_cast<std::uint32_t>(config.integer("input.height"));
  options.framerate_num = static_cast<std::uint32_t>(config.integer("input.fps"));
  return options;
}

// Camera frames -> model -> "results" output.
neat::Graph model_graph(const neat::Model& model, const std::string& camera_buffer) {
  // The model's first stage finds the camera's frames by the camera's buffer name.
  neat::Model::RouteOptions route;
  route.upstream_name = camera_buffer;
  route.buffer_name = camera_buffer;
  neat::Graph graph = model.graph(route);
  graph.add(neat::nodes::Output("results"));
  return graph;
}

// Pass the model the newest frame, so a slow model cannot hold back the camera.
neat::GraphLinkOptions model_link() {
  neat::GraphLinkOptions link;
  link.policy = neat::GraphLinkPolicy::RealtimeLatestByStream;
  return link;
}

// Encode the camera's frames as H.264 for Insight, at the camera's frame rate.
groups::VideoSenderOptions video_options(const sima_examples::Config& config,
                                         const neat::CameraInputOptions& camera) {
  neat::SimaEncodeOptions encode;
  encode.fps = static_cast<int>(camera.framerate_num);
  auto options = groups::VideoSenderOptions::FromRaw(encode);
  options.host = config.string("output.insight.host");
  options.video_port_base = config.integer("output.insight.video_port_base");
  return options;
}

neat::MetadataSenderOptions metadata_options(const sima_examples::Config& config) {
  neat::MetadataSenderOptions options;
  options.host = config.string("output.insight.host");
  options.metadata_port_base = config.integer("output.insight.metadata_port_base");
  return options;
}

neat::RunOptions run_options() {
  neat::RunOptions options;
  options.preset = neat::RunPreset::Realtime;
  // Each result is read and released before the next pull, so it stays in its runtime buffer.
  options.output_memory = neat::OutputMemory::ZeroCopy;
  return options;
}

// The `segments` or `poses` entries of one result. A frame with nothing found decodes to tensors
// with zero rows.
std::vector<segmentation_egress::Entry> result_entries(const neat::TensorList& tensors,
                                                       const std::string& result_type,
                                                       const std::vector<std::string>& labels,
                                                       const neat::CameraInputOptions& camera,
                                                       int max_detections) {
  const int width = static_cast<int>(camera.width);
  const int height = static_cast<int>(camera.height);
  std::vector<segmentation_egress::Entry> entries;
  if (result_type == kSegmentation) {
    for (const auto& item :
         neat::decode_segmentation(tensors, width, height, max_detections, /*strict=*/true)) {
      const auto segments = segmentation_egress::decoded_segments(item, labels, width, height);
      entries.insert(entries.end(), segments.begin(), segments.end());
    }
    return entries;
  }
  for (const auto& item :
       neat::decode_pose(tensors, width, height, max_detections, /*strict=*/true)) {
    const auto poses = pose_egress::decoded_poses(item);
    entries.insert(entries.end(), poses.begin(), poses.end());
  }
  return entries;
}

// Send one result to Insight; return the entries the metadata budget left out.
int send_result(const neat::MetadataSender& metadata_sender, const neat::Sample& sample,
                const std::string& result_type, const std::vector<std::string>& labels,
                const neat::CameraInputOptions& camera, int max_detections) {
  const int width = static_cast<int>(camera.width);
  const int height = static_cast<int>(camera.height);
  const neat::TensorList tensors = neat::tensors_from_sample(sample);
  // A nonblocking send drops the message while the socket buffer is full; the drops are
  // counted in the sender's stats and reported when the run ends. Any other failure throws.
  std::string send_error;
  if (result_type == kDetection) {
    const auto boxes =
        neat::decode_bbox_tensor(tensors.front(), width, height, max_detections, /*strict=*/true)
            .boxes;
    if (!metadata_sender.send_raw_json(
            detection_egress::serialize(boxes, labels, width, height,
                                        detection_egress::frame_metadata(sample, 0)),
            &send_error) &&
        !send_error.empty()) {
      throw std::runtime_error("metadata send failed: " + send_error);
    }
    return 0;
  }
  const auto [data, left_out] = segmentation_egress::data_json(
      kDataKeys.at(result_type),
      result_entries(tensors, result_type, labels, camera, max_detections));
  if (!metadata_sender.send_metadata(
          result_type, data, sample.pts_ns >= 0 ? sample.pts_ns / 1'000'000 : -1,
          sample.frame_id >= 0 ? std::to_string(sample.frame_id) : "", &send_error) &&
      !send_error.empty()) {
    throw std::runtime_error("metadata send failed: " + send_error);
  }
  return left_out;
}

// Send every result to Insight, or print one at most every kPrintInterval, until `frames` (0: no
// limit) or a stop signal. Returns the results and the entries the budget left out.
std::pair<int, int> send_results(neat::Run& run, const neat::MetadataSender& metadata_sender,
                                 const std::string& result_type,
                                 const std::vector<std::string>& labels,
                                 const neat::CameraInputOptions& camera, int max_detections,
                                 int frames, const std::atomic<bool>& stop) {
  int processed = 0;
  int left_out = 0;
  std::chrono::steady_clock::time_point next_print;
  auto deadline = std::chrono::steady_clock::now() + kResultDeadline;
  while (!stop && (frames == 0 || processed < frames)) {
    neat::Sample sample;
    neat::PullError error;
    if (!sima_examples::pull_status_has_sample(run.pull("results", kPullTimeoutMs, sample, &error),
                                               "results", error, run.last_error())) {
      if (std::chrono::steady_clock::now() > deadline) {
        throw std::runtime_error("no result from the camera for " +
                                 std::to_string(kResultDeadline.count()) + " s");
      }
      continue;
    }
    deadline = std::chrono::steady_clock::now() + kResultDeadline;
    if (kResultLines.contains(result_type)) {
      if (std::chrono::steady_clock::now() >= next_print) {
        std::cout << kResultLines.at(result_type)(
                         sima_examples::tensor_to_floats(neat::tensors_from_sample(sample).front()))
                  << std::endl;
        next_print = std::chrono::steady_clock::now() + kPrintInterval;
      }
    } else {
      left_out += send_result(metadata_sender, sample, result_type, labels, camera, max_detections);
    }
    ++processed;
  }
  return {processed, left_out};
}

int run_app(const fs::path& config_path) {
  const auto config = sima_examples::Config::load(config_path);
  const std::string model_id = config.string("model.id");
  const auto& [decode_type, result_type] = config.choice("model.id", kModelIds);
  const neat::CameraInputOptions camera = camera_options(config);
  // The detectors' class IDs index the labels directly; the other results carry no label.
  const auto labels = result_type == kDetection || result_type == kSegmentation
                          ? sima_examples::load_labels(config.string("model.labels"))
                          : std::vector<std::string>{};
  // Used by both the model and the decode of its results; classification and depth decode none.
  const int max_detections = decode_type ? config.integer("inference.max_detections") : 0;
  const fs::path model_path = fs::absolute(config_path).parent_path() / config.string("model.path");
  neat::Model model(model_path.string(),
                    model_options(config, decode_type, result_type, camera, max_detections));

  neat::Graph source("camera");
  source.add(neat::nodes::CameraInput(camera));
  neat::Graph graph;
  graph.connect(source, model_graph(model, camera.buffer_name), model_link());
  // A plain link sends Insight every frame the camera delivers, so each result has its frame.
  graph.connect(source, groups::VideoSender(video_options(config, camera)));
  std::string metadata_error;
  neat::MetadataSender metadata_sender(metadata_options(config), &metadata_error);
  sima_examples::require(metadata_sender.ok(), metadata_error);
  std::cout << "mipi-multi-model " << model_id << ": MIPI camera (" << camera.width << "x"
            << camera.height << "@" << camera.framerate_num << ") -> Insight "
            << config.string("output.insight.host")
            << " video=" << config.integer("output.insight.video_port_base")
            << " metadata=" << config.integer("output.insight.metadata_port_base") << "\n";

  const std::atomic<bool>& stop = sima_examples::stop_on_signals();
  // The Run's destructor closes it when send_results throws.
  neat::Run run = graph.build(run_options());
  const auto [processed, left_out] =
      send_results(run, metadata_sender, result_type, labels, camera, max_detections,
                   config.integer("inference.frames"), stop);
  run.close();

  // Core candidate (apps#673): stdout may not be flushed at exit, so std::endl does it.
  if (kResultLines.contains(result_type)) {
    std::cout << "mipi-multi-model " << model_id << ": processed " << processed << " results"
              << std::endl;
  } else {
    std::cout << "mipi-multi-model " << model_id << ": sent " << processed << " results to Insight"
              << std::endl;
  }
  if (left_out > 0) {
    std::cout << left_out << " " << kDataKeys.at(result_type) << " over the metadata budget"
              << std::endl;
  }
  const auto failures = metadata_sender.stats().send_failures;
  if (failures > 0) {
    std::cout << failures << " metadata messages dropped" << std::endl;
  }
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
