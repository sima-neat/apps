/**
 * @example pointpillars-lidar-detector.cpp
 * Finds cars, pedestrians, and cyclists in every LiDAR point cloud in a folder with PointPillars,
 * and saves each frame's 3D boxes as JSON and a bird's-eye-view PNG.
 * SimaVoxelize groups the points into pillars on the CPU, the pillar feature network encodes
 * them on the MLA, the application scatters the features onto the bird's-eye-view canvas, the
 * backbone runs on the MLA, and the application decodes the boxes.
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

// A KITTI .bin file: float32 x, y, z, and intensity per point.
std::vector<float> read_points(const fs::path& path) {
  constexpr std::size_t point_bytes = 4 * sizeof(float);
  const std::uintmax_t bytes = fs::file_size(path);
  if (bytes == 0 || bytes % point_bytes != 0) {
    throw std::runtime_error(path.string() + ": " + std::to_string(bytes) +
                             " bytes is not a whole number of float32 x, y, z, intensity points");
  }
  if (bytes / point_bytes > static_cast<std::uintmax_t>(kPointCapacity)) {
    throw std::runtime_error(path.string() + ": " + std::to_string(bytes / point_bytes) +
                             " points, more than the " + std::to_string(kPointCapacity) +
                             " one frame may hold");
  }
  std::vector<float> points(static_cast<std::size_t>(bytes / sizeof(float)));
  std::ifstream file(path, std::ios::binary);
  if (!file.read(reinterpret_cast<char*>(points.data()), static_cast<std::streamsize>(bytes))) {
    throw std::runtime_error("cannot read " + path.string());
  }
  return points;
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
  graph.add(neat::nodes::Output());
  return graph;
}

// Only the package's MLA stage, which takes and returns BF16 tensors, so the application skips
// the package's FP32 casts.
neat::Model::Options mla_only_options() {
  neat::Model::Options options;
  options.inference_terminal.mla_only = true;
  return options;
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

void write_points(const std::vector<float>& cloud, neat::Tensor& points,
                  neat::Tensor& point_count) {
  const neat::Mapping point_data = points.map_write();
  std::memcpy(point_data.data, cloud.data(), cloud.size() * sizeof(float));
  const neat::Mapping count_data = point_count.map_write();
  *static_cast<int32_t*>(count_data.data) = static_cast<int32_t>(cloud.size() / 4);
}

int pillar_count(const neat::Tensor& count) {
  const neat::Mapping data = count.map_read();
  return *static_cast<const int32_t*>(data.data);
}

// Core gap: a device Input refuses the CPU tensors that SimaVoxelize returns on the CPU, so the
// rows of this frame's pillars are copied into the pillar feature network's input tensor. Rows
// that only the previous frame filled are cleared.
void copy_pillars(const neat::Tensor& decorated, int pillars, int previous_pillars,
                  neat::Tensor& pfn_input) {
  constexpr std::size_t row_bytes =
      static_cast<std::size_t>(pp::kMaxPointsPerPillar) * pp::kPointFeatures * sizeof(uint16_t);
  const neat::Mapping source = decorated.map_read();
  const neat::Mapping target = pfn_input.map_write();
  auto* rows = static_cast<uint8_t*>(target.data);
  std::memcpy(rows, source.data, static_cast<std::size_t>(pillars) * row_bytes);
  if (previous_pillars > pillars) {
    std::memset(rows + static_cast<std::size_t>(pillars) * row_bytes, 0,
                static_cast<std::size_t>(previous_pillars - pillars) * row_bytes);
  }
}

// The backbone output with this many channels, as the MLA pads them: class scores 18 to 24,
// boxes 42 to 48, and directions 12 to 16.
const neat::Tensor& head(const neat::TensorList& heads, int padded_channels) {
  for (const neat::Tensor& tensor : heads) {
    if (tensor.shape.size() == 4 && tensor.shape[3] == padded_channels) {
      return tensor;
    }
  }
  throw std::runtime_error("the backbone package has no output with " +
                           std::to_string(padded_channels) + " channels");
}

pp::HeadView head_view(const neat::Tensor& head, const neat::Mapping& data) {
  return {static_cast<const uint8_t*>(data.data), static_cast<std::size_t>(head.strides_bytes[2])};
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
  const std::vector<std::string> labels =
      sima_examples::load_labels(backbone_entry.string("labels"));
  const pp::ScoreThreshold threshold =
      pp::score_threshold(static_cast<float>(config.number("inference.min_score")));
  const auto nms_iou = static_cast<float>(config.number("inference.nms_iou"));
  const int max_detections = config.integer("inference.max_detections");
  const std::vector<fs::path> frames = point_cloud_paths(config.string("input.source"));
  const fs::path output_dir = config.string("output.dir");
  fs::create_directories(output_dir);

  neat::Model pfn((config_dir / pfn_entry.string("path")).string(), mla_only_options());
  neat::Model backbone((config_dir / backbone_entry.string("path")).string(), mla_only_options());

  neat::Tensor points = neat::Tensor::from_vector(
      std::vector<float>(static_cast<std::size_t>(kPointCapacity) * 4), {kPointCapacity, 4});
  neat::Tensor point_count = neat::Tensor::from_vector(std::vector<int32_t>{0}, {1});
  neat::Tensor pfn_input =
      bf16_tensor({1, pp::kMaxPillars, pp::kMaxPointsPerPillar, pp::kPointFeatures});
  neat::Tensor canvas = bf16_tensor({1, pp::kGridRows, pp::kGridCols, pp::kPillarFeatures});
  neat::Run voxelize_run =
      voxelize_graph().build(neat::TensorList{points, point_count}, run_options());
  neat::Run pfn_run = model_graph(pfn).build(neat::TensorList{pfn_input}, run_options());
  neat::Run backbone_run = model_graph(backbone).build(neat::TensorList{canvas}, run_options());

  std::atomic<bool>& stop = sima_examples::stop_on_signals();
  int previous_pillars = 0;
  std::vector<int32_t> canvas_cells;
  double total_ms = 0.0;
  std::size_t processed = 0;
  for (std::size_t index = 0; index < frames.size() && !stop; ++index) {
    const fs::path& frame_path = frames[index];
    const std::vector<float> cloud = read_points(frame_path);

    const auto start = Clock::now();
    write_points(cloud, points, point_count);
    const neat::TensorList voxels = voxelize_run.run(neat::TensorList{points, point_count});
    const int pillars = pillar_count(voxels[2]);
    copy_pillars(voxels[0], pillars, previous_pillars, pfn_input);
    previous_pillars = pillars;
    const double voxelize_ms = ms_since(start);

    auto step = Clock::now();
    const neat::TensorList features = pfn_run.run(neat::TensorList{pfn_input});
    const double pfn_ms = ms_since(step);

    step = Clock::now();
    {
      const neat::Mapping feature_data = features[0].map_read();
      const neat::Mapping coordinates = voxels[1].map_read();
      const neat::Mapping canvas_data = canvas.map_write();
      pp::scatter(static_cast<const uint8_t*>(feature_data.data),
                  static_cast<std::size_t>(features[0].strides_bytes[1]),
                  static_cast<const int32_t*>(coordinates.data), pillars, canvas_cells,
                  static_cast<uint16_t*>(canvas_data.data));
    }
    const double scatter_ms = ms_since(step);

    step = Clock::now();
    const neat::TensorList heads = backbone_run.run(neat::TensorList{canvas});
    const double backbone_ms = ms_since(step);

    step = Clock::now();
    std::vector<pp::Box> boxes;
    {
      const neat::Tensor& cls = head(heads, 24);
      const neat::Tensor& box = head(heads, 48);
      const neat::Tensor& dir = head(heads, 16);
      const neat::Mapping cls_data = cls.map_read();
      const neat::Mapping box_data = box.map_read();
      const neat::Mapping dir_data = dir.map_read();
      boxes = pp::nms(pp::decode_boxes(head_view(cls, cls_data), head_view(box, box_data),
                                       head_view(dir, dir_data), threshold),
                      nms_iou, max_detections);
    }
    const double decode_ms = ms_since(step);
    const double frame_ms = ms_since(start);
    total_ms += frame_ms;
    ++processed;

    const std::string frame = frame_path.stem().string();
    write_json(output_dir / (frame + ".json"),
               detections_json(frame, cloud.size() / 4, pillars, boxes, labels));
    const fs::path image_path = output_dir / (frame + ".png");
    const std::string title = "frame " + frame + "  boxes " + std::to_string(boxes.size());
    if (!cv::imwrite(image_path.string(), pp::bev_image(cloud, boxes, labels, title))) {
      throw std::runtime_error("failed to write: " + image_path.string());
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
