/**
 * @example pointpillars-lidar-detector.cpp
 * Finds cars, pedestrians, and cyclists in every LiDAR point cloud in a folder with PointPillars,
 * and saves each frame's 3D boxes as JSON and a bird's-eye-view PNG.
 * SimaVoxelize groups the points into pillars on the CPU, the pillar feature network encodes
 * them on the MLA, the application scatters the features onto the bird's-eye-view canvas, the
 * backbone runs on the MLA, and the application decodes the boxes and removes overlaps.
 *
 * Usage: pointpillars-lidar-detector [--config <path>]
 */
#include "neat.h"
#include "sima_examples/config.h"
#include "sima_examples/labels.h"
#include "sima_examples/stop_signals.h"
#include "utils/anchor_head.h"
#include "utils/bev_image.h"
#include "utils/pillars.h"

#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace neat = simaai::neat;
namespace pp = pointpillars;
using Clock = std::chrono::steady_clock;

namespace {

// Points one frame may hold: a full scan of a 64-beam LiDAR fits.
constexpr int kPointCapacity = 262144;

fs::path parse_args(int argc, char** argv) {
  fs::path config_path = sima_examples::default_config_path(SIMANEAT_APPS_EXAMPLE_SOURCE_DIR);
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

// The .bin files directly in folder, in file-name order.
std::vector<fs::path> point_cloud_paths(const fs::path& folder) {
  if (!fs::is_directory(folder)) {
    throw std::runtime_error("point-cloud folder does not exist: " + folder.string());
  }
  std::vector<fs::path> paths;
  for (const auto& entry : fs::directory_iterator(folder)) {
    if (entry.is_regular_file() && entry.path().extension() == ".bin") {
      paths.push_back(entry.path());
    }
  }
  if (paths.empty()) {
    throw std::runtime_error("no .bin files in " + folder.string());
  }
  std::sort(paths.begin(), paths.end());
  return paths;
}

// Reads a KITTI .bin file, float32 x, y, z, and intensity per point, straight into points, and
// returns its point count. SimaVoxelize calls the fourth channel the sweep time offset and passes
// it on to the features unchanged, so the intensity reaches the channel PointPillars learned it in.
std::size_t read_points(const fs::path& path, neat::Tensor& points, neat::Tensor& point_count) {
  constexpr std::size_t point_bytes = 4 * sizeof(float);
  const std::uintmax_t bytes = fs::file_size(path);
  if (bytes == 0 || bytes % point_bytes != 0) {
    throw std::runtime_error(path.string() + ": " + std::to_string(bytes) +
                             " bytes is not a whole number of float32 x, y, z, intensity points");
  }
  const std::size_t count = static_cast<std::size_t>(bytes / point_bytes);
  if (count > static_cast<std::size_t>(kPointCapacity)) {
    throw std::runtime_error(path.string() + ": " + std::to_string(count) +
                             " points, more than the " + std::to_string(kPointCapacity) +
                             " one frame may hold");
  }
  {
    const neat::Mapping data = points.map_write();
    std::ifstream file(path, std::ios::binary);
    if (!file.read(static_cast<char*>(data.data), static_cast<std::streamsize>(bytes))) {
      throw std::runtime_error("cannot read " + path.string());
    }
  }
  const neat::Mapping count_data = point_count.map_write();
  *static_cast<int32_t*>(count_data.data) = static_cast<int32_t>(count);
  return count;
}

// The pillars the pillar feature network was compiled for, decorated as BF16.
neat::SimaVoxelizeOptions voxelize_options() {
  neat::SimaVoxelizeOptions options;
  options.voxel_size = pp::kVoxelSize;
  options.point_cloud_range = pp::kRange;
  options.output_dtype = neat::TensorDType::BFloat16;
  options.max_pillars = pp::kMaxPillars;
  options.max_points_per_pillar = pp::kMaxPointsPerPillar;
  return options;
}

// One sample carries both tensors SimaVoxelize reads: the points and their count.
neat::Graph voxelize_graph() {
  neat::InputOptions input;
  input.payload_type = neat::PayloadType::Tensor;
  input.caps_override = "application/vnd.simaai.tensor, representation=(string)tensor-set, "
                        "storage=(string)tensorbuffer";
  neat::Graph graph("voxelize");
  graph.add(neat::nodes::Input(input));
  graph.add(neat::nodes::SimaVoxelize(voxelize_options()));
  // In DSP memory, the pillar feature network's Input takes the pillars without a copy.
  neat::OutputOptions output;
  output.placement = neat::OutputPlacement::DSP;
  graph.add(neat::nodes::Output(output));
  return graph;
}

neat::Graph model_graph(neat::Model& model) {
  neat::InputOptions input;
  input.payload_type = neat::PayloadType::Tensor;
  input.format = "BF16";
  neat::Graph graph;
  graph.add(neat::nodes::Input(input));
  graph.add(model.inference());
  graph.add(neat::nodes::Output());
  return graph;
}

neat::RunOptions run_options() {
  neat::RunOptions options;
  options.output_memory = neat::OutputMemory::ZeroCopy;
  return options;
}

// A zeroed BF16 tensor that the application refills every frame.
neat::Tensor bf16_tensor(const std::vector<int64_t>& shape) {
  std::size_t elements = 1;
  for (const int64_t size : shape) {
    elements *= static_cast<std::size_t>(size);
  }
  // Core gap: Tensor::from_vector has no BF16 overload, so the tensor starts as uint16 bits.
  neat::Tensor tensor = neat::Tensor::from_vector(std::vector<uint16_t>(elements), shape);
  tensor.dtype = neat::TensorDType::BFloat16;
  return tensor;
}

int pillar_count(const neat::Tensor& count) {
  const neat::Mapping data = count.map_read();
  return *static_cast<const int32_t*>(data.data);
}

// Writes each pillar's 64 features to its cell of the canvas, and clears the previous frame's.
void scatter_features(const neat::Tensor& features, const neat::Tensor& coordinates, int pillars,
                      std::vector<int32_t>& cells, neat::Tensor& canvas) {
  const neat::Mapping feature_data = features.map_read();
  const neat::Mapping coordinate_data = coordinates.map_read();
  const neat::Mapping canvas_data = canvas.map_write();
  pp::scatter(static_cast<const uint8_t*>(feature_data.data),
              static_cast<std::size_t>(features.strides_bytes[1]),
              static_cast<const int32_t*>(coordinate_data.data), pillars, cells,
              static_cast<uint16_t*>(canvas_data.data));
}

// One head output read in place: a 248 x 216 grid of cells with no padding between rows, each
// holding at least the head's channels. The tensor's own stride steps from cell to cell.
pp::HeadView head_view(const neat::Tensor& head, const neat::Mapping& data, int channels) {
  if (head.shape.size() != 4 || head.shape[1] != pp::kHeadRows || head.shape[2] != pp::kHeadCols ||
      head.shape[3] < channels || head.strides_bytes.size() != 4 ||
      head.strides_bytes[1] != pp::kHeadCols * head.strides_bytes[2]) {
    throw std::runtime_error("a backbone output is " + head.debug_string() + ", not a head of " +
                             std::to_string(channels) + " channels");
  }
  return {static_cast<const uint8_t*>(data.data), static_cast<std::size_t>(head.strides_bytes[2])};
}

// The boxes of the backbone's class, box, and direction heads, after rotated NMS.
std::vector<pp::Box> detect_boxes(const neat::TensorList& heads, float min_logit, float nms_iou,
                                  int max_detections) {
  if (heads.size() != 3) {
    throw std::runtime_error("the backbone package returns " + std::to_string(heads.size()) +
                             " outputs, not the class, box, and direction heads");
  }
  const neat::Mapping cls = heads[0].map_read();
  const neat::Mapping box = heads[1].map_read();
  const neat::Mapping dir = heads[2].map_read();
  return pp::nms(pp::decode_boxes(head_view(heads[0], cls, pp::kClassChannels),
                                  head_view(heads[1], box, pp::kBoxChannels),
                                  head_view(heads[2], dir, pp::kDirectionChannels), min_logit),
                 nms_iou, max_detections);
}

nlohmann::json detections_json(const std::string& frame, std::size_t points, int pillars,
                               const std::vector<pp::Box>& boxes,
                               const std::vector<std::string>& labels) {
  const auto rounded = [](float value) {
    return std::round(static_cast<double>(value) * 1e4) / 1e4;
  };
  nlohmann::json detections = nlohmann::json::array();
  for (const pp::Box& b : boxes) {
    detections.push_back({{"label", labels.at(static_cast<std::size_t>(b.label))},
                          {"score", rounded(b.score)},
                          {"box_xyz_lwh_yaw",
                           {rounded(b.x), rounded(b.y), rounded(b.z), rounded(b.length),
                            rounded(b.width), rounded(b.height), rounded(b.yaw)}}});
  }
  return {{"frame", frame}, {"points", points}, {"pillars", pillars}, {"detections", detections}};
}

void write_json(const fs::path& path, const nlohmann::json& json) {
  std::ofstream file(path);
  file << json.dump(1) << "\n";
  if (!file) {
    throw std::runtime_error("failed to write: " + path.string());
  }
}

double ms_since(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

int run_app(const fs::path& config_path) {
  const auto config = sima_examples::Config::load(config_path);
  const fs::path config_dir = fs::absolute(config_path).parent_path();
  std::map<std::string, sima_examples::Config> models;
  for (const auto& entry : config.mapping_list("model")) {
    models.emplace(entry.string("id"), entry);
  }
  const auto& pfn_entry = sima_examples::lookup("model.id", "pfn", models);
  const auto& backbone_entry = sima_examples::lookup("model.id", "backbone", models);
  const std::string labels_path = backbone_entry.string("labels");
  const std::vector<std::string> labels = sima_examples::load_labels(labels_path);
  if (labels.size() != static_cast<std::size_t>(pp::kNumClasses)) {
    throw std::runtime_error(labels_path + " has " + std::to_string(labels.size()) +
                             " class names, not the backbone's " + std::to_string(pp::kNumClasses));
  }
  const auto min_score = static_cast<float>(config.number("inference.min_score"));
  const auto nms_iou = static_cast<float>(config.number("inference.nms_iou"));
  const int max_detections = config.integer("inference.max_detections");
  if (!(min_score > 0.0F && min_score < 1.0F)) {
    throw std::runtime_error("inference.min_score must be above 0 and below 1");
  }
  if (!(nms_iou >= 0.0F && nms_iou <= 1.0F)) {
    throw std::runtime_error("inference.nms_iou must be from 0 to 1");
  }
  if (max_detections < 1) {
    throw std::runtime_error("inference.max_detections must be at least 1");
  }
  const float min_logit = pp::min_logit(min_score);
  const std::vector<fs::path> frames = point_cloud_paths(config.string("input.source"));
  const fs::path output_dir = config.string("output.dir");
  fs::create_directories(output_dir);

  neat::Model pfn((config_dir / pfn_entry.string("path")).string());
  neat::Model backbone((config_dir / backbone_entry.string("path")).string());

  neat::Tensor points = neat::Tensor::from_vector(
      std::vector<float>(static_cast<std::size_t>(kPointCapacity) * 4), {kPointCapacity, 4});
  neat::Tensor point_count = neat::Tensor::from_vector(std::vector<int32_t>{0}, {1});
  neat::Tensor canvas = bf16_tensor({1, pp::kGridRows, pp::kGridCols, pp::kPillarFeatures});
  neat::Run voxelize_run =
      voxelize_graph().build(neat::TensorList{points, point_count}, run_options());
  // The pillar feature network takes SimaVoxelize's pillars as they come, so its run is built
  // from them: here, the pillars of no points.
  neat::Run pfn_run = model_graph(pfn).build(
      neat::TensorList{voxelize_run.run(neat::TensorList{points, point_count})[0]}, run_options());
  neat::Run backbone_run = model_graph(backbone).build(neat::TensorList{canvas}, run_options());

  std::atomic<bool>& stop = sima_examples::stop_on_signals();
  std::vector<int32_t> canvas_cells;
  double total_ms = 0.0;
  std::size_t processed = 0;
  for (std::size_t index = 0; index < frames.size() && !stop; ++index) {
    const fs::path& frame_path = frames[index];
    const std::size_t cloud_points = read_points(frame_path, points, point_count);

    const auto start = Clock::now();
    const neat::TensorList voxels = voxelize_run.run(neat::TensorList{points, point_count});
    const int pillars = pillar_count(voxels[2]);
    const double voxelize_ms = ms_since(start);

    auto step = Clock::now();
    const neat::TensorList features = pfn_run.run(neat::TensorList{voxels[0]});
    const double pfn_ms = ms_since(step);

    step = Clock::now();
    scatter_features(features[0], voxels[1], pillars, canvas_cells, canvas);
    const double scatter_ms = ms_since(step);

    step = Clock::now();
    const neat::TensorList heads = backbone_run.run(neat::TensorList{canvas});
    const double backbone_ms = ms_since(step);

    step = Clock::now();
    const std::vector<pp::Box> boxes = detect_boxes(heads, min_logit, nms_iou, max_detections);
    const double decode_ms = ms_since(step);
    const double frame_ms = ms_since(start);
    total_ms += frame_ms;
    ++processed;

    const std::string frame = frame_path.stem().string();
    write_json(output_dir / (frame + ".json"),
               detections_json(frame, cloud_points, pillars, boxes, labels));
    const fs::path image_path = output_dir / (frame + ".png");
    const std::string title = "frame " + frame + "  boxes " + std::to_string(boxes.size());
    {
      const neat::Mapping cloud = points.map_read();
      if (!cv::imwrite(image_path.string(), pp::bev_image(static_cast<const float*>(cloud.data),
                                                          cloud_points, boxes, labels, title))) {
        throw std::runtime_error("failed to write: " + image_path.string());
      }
    }

    char timing[160];
    std::snprintf(timing, sizeof(timing),
                  "points to boxes %.1f ms (voxelize %.1f, pfn %.1f, scatter %.1f, backbone "
                  "%.1f, decode %.1f)",
                  frame_ms, voxelize_ms, pfn_ms, scatter_ms, backbone_ms, decode_ms);
    std::cout << "[" << index + 1 << "/" << frames.size() << "] " << frame_path.filename().string()
              << ": " << boxes.size() << " boxes, " << pillars << " pillars, " << timing
              << std::endl;
  }
  voxelize_run.close();
  pfn_run.close();
  backbone_run.close();

  char mean[64];
  std::snprintf(mean, sizeof(mean), "%.1f", processed > 0 ? total_ms / processed : 0.0);
  std::cout << "Done: " << processed << " point clouds, mean points to boxes " << mean << " ms"
            << std::endl;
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
