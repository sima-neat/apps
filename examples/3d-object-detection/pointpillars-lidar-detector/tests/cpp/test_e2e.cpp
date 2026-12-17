// E2E test for pointpillars-lidar-detector: runs the binary with both PointPillars packages on a
// folder of point clouds and checks its boxes against the original model's.
//
// SIMANEAT_APPS_TEST_POINT_CLOUD_DIR names a folder of KITTI .bin files that also holds
// reference_detections.json, as {"frames": {"<frame>": [{"label", "score", "box_xyz_lwh_yaw"}]}}.
// The reference is the original FP32 model in PyTorch: OpenPCDet
// 233f849829b6ac19afb8af8837a0246890908755, tools/cfgs/kitti_models/pointpillar.yaml, with
// OpenPCDet's pointpillar_7728.pth checkpoint, on the same .bin files, decoded as OpenPCDet does
// with score 0.1 and NMS 0.01. The PR that added this test used data/000000.bin to 000009.bin of
// NVIDIA-AI-IOT/CUDA-PointPillars ce7e2bd694c90207435c8751d61cdb38d48a9f4c, which are already
// cropped to the camera's view. The KITTI license keeps the frames and the reference out of this
// repository. The packages are found under SIMANEAT_APPS_TEST_MODELS_DIR (default models/) at the
// shipped config's paths below models/.
#include "sima_examples/labels.h"
#include "sima_examples/testing/test_config.h"
#include "sima_examples/testing/test_process.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>
#include <string>
#include <tuple>
#include <vector>

namespace fs = std::filesystem;
using namespace sima_examples::testing;

namespace {

constexpr const char* kExampleName = "pointpillars-lidar-detector";
// A box of the run agrees with a reference box of the same frame and class when its centre, its
// length, width, and height, and its yaw are this close. On 10 KITTI scans the largest
// differences were 0.028 m, 0.022 m, and 0.0054 rad.
constexpr double kMaxCentreDistanceM = 0.05;
constexpr double kMaxSizeDifferenceM = 0.05;
constexpr double kMaxYawDifference = 0.05;
// Share of the reference boxes at min_score or above that must match. BF16 moves scores by up to
// about 0.02, so a reference box just above min_score can fall just below it.
constexpr double kMinMatchedShare = 0.95;
nlohmann::json read_json(const fs::path& path) {
  std::ifstream file(path);
  return nlohmann::json::parse(file);
}

double centre_distance(const nlohmann::json& a, const nlohmann::json& b) {
  const auto& p = a.at("box_xyz_lwh_yaw");
  const auto& q = b.at("box_xyz_lwh_yaw");
  return std::hypot(p[0].get<double>() - q[0].get<double>(),
                    p[1].get<double>() - q[1].get<double>(),
                    p[2].get<double>() - q[2].get<double>());
}

// The same class, and a centre, size, and yaw within the limits above. Yaw is compared modulo 2 pi.
bool boxes_agree(const nlohmann::json& a, const nlohmann::json& b) {
  if (a.at("label") != b.at("label") || centre_distance(a, b) > kMaxCentreDistanceM) {
    return false;
  }
  const auto& p = a.at("box_xyz_lwh_yaw");
  const auto& q = b.at("box_xyz_lwh_yaw");
  for (std::size_t k = 3; k < 6; ++k) {
    if (std::fabs(p[k].get<double>() - q[k].get<double>()) > kMaxSizeDifferenceM) {
      return false;
    }
  }
  constexpr double two_pi = 6.283185307179586;
  const double yaw = std::fmod(std::fabs(p[6].get<double>() - q[6].get<double>()), two_pi);
  return std::min(yaw, two_pi - yaw) <= kMaxYawDifference;
}

// Problems with one frame's detections that the example decides: labels, scores, count, sizes.
std::vector<std::string> detection_problems(const std::string& frame, const nlohmann::json& result,
                                            const std::set<std::string>& labels, double min_score,
                                            int max_detections) {
  std::vector<std::string> problems;
  const auto& detections = result.at("detections");
  if (static_cast<int>(detections.size()) > max_detections) {
    problems.push_back(frame + ": " + std::to_string(detections.size()) +
                       " boxes, more than inference.max_detections");
  }
  double previous_score = 1.0;
  for (const auto& d : detections) {
    const auto label = d.at("label").get<std::string>();
    const double score = d.at("score").get<double>();
    const auto& box = d.at("box_xyz_lwh_yaw");
    if (labels.count(label) == 0) {
      problems.push_back(frame + ": label " + label + " is not in the label file");
    }
    // The JSON rounds scores to 4 decimals.
    if (score < min_score - 5e-5 || score > previous_score) {
      problems.push_back(frame + ": score " + std::to_string(score) +
                         " is below min_score or out of order");
    }
    previous_score = score;
    if (box.size() != 7 ||
        !(box[3].get<double>() > 0 && box[4].get<double>() > 0 && box[5].get<double>() > 0)) {
      problems.push_back(frame + ": a box has no positive length, width, and height");
    }
  }
  return problems;
}

// Reference boxes at min_score or above, how many of them a box of the run agrees with, one to
// one and closest centres first, and the problems: missing results, and boxes of the run that no
// reference box at any score agrees with.
struct ReferenceMatch {
  int wanted = 0;
  int matched = 0;
  std::vector<std::string> problems;
};

ReferenceMatch match_reference(const nlohmann::json& reference, const fs::path& out_dir,
                               double min_score) {
  ReferenceMatch match;
  for (const auto& [frame, boxes] : reference.at("frames").items()) {
    std::vector<nlohmann::json> want;
    for (const auto& b : boxes) {
      if (b.at("score").get<double>() >= min_score) {
        want.push_back(b);
      }
    }
    match.wanted += static_cast<int>(want.size());
    const fs::path result_path = out_dir / (frame + ".json");
    if (!fs::exists(result_path)) {
      match.problems.push_back("no result for reference frame " + frame);
      continue;
    }
    const nlohmann::json result = read_json(result_path);
    const auto& got = result.at("detections");
    for (const auto& g : got) {
      if (std::none_of(boxes.begin(), boxes.end(),
                       [&](const nlohmann::json& r) { return boxes_agree(r, g); })) {
        match.problems.push_back(frame + ": " + g.at("label").get<std::string>() + " at score " +
                                 std::to_string(g.at("score").get<double>()) +
                                 " agrees with no box of the original model");
      }
    }
    std::vector<std::tuple<double, std::size_t, std::size_t>> pairs;
    for (std::size_t i = 0; i < want.size(); ++i) {
      for (std::size_t j = 0; j < got.size(); ++j) {
        if (boxes_agree(want[i], got[j])) {
          pairs.emplace_back(centre_distance(want[i], got[j]), i, j);
        }
      }
    }
    std::sort(pairs.begin(), pairs.end());
    std::set<std::size_t> used_want;
    std::set<std::size_t> used_got;
    for (const auto& [distance, i, j] : pairs) {
      if (used_want.count(i) == 0 && used_got.count(j) == 0) {
        used_want.insert(i);
        used_got.insert(j);
      }
    }
    match.matched += static_cast<int>(used_want.size());
    for (std::size_t i = 0; i < want.size(); ++i) {
      if (used_want.count(i) == 0) {
        std::cout << "[INFO] " << frame << ": reference " << want[i].at("label").get<std::string>()
                  << " at score " << want[i].at("score").get<double>() << " not matched\n";
      }
    }
  }
  return match;
}

} // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "[ERR] usage: " << argv[0] << " <example-binary>\n";
    return 2;
  }
  const std::string binary = argv[1];

  const char* models_raw = env_or_null("SIMANEAT_APPS_TEST_MODELS_DIR");
  const fs::path models_dir = fs::absolute(models_raw != nullptr ? models_raw : "models");
  // Each shipped model entry, with its package moved from the shipped models/ to models_dir.
  const auto& shipped = example_common_config(kExampleName);
  std::vector<ConfigScalars> model_entries;
  std::string labels_path;
  for (const auto& entry : shipped.mapping_list("model")) {
    const std::string path = entry.string("path");
    const std::size_t models_at = path.find("models/");
    const fs::path package =
        models_at == std::string::npos ? fs::path(path) : models_dir / path.substr(models_at + 7);
    if (!fs::exists(package)) {
      return skip_or_fail("PointPillars package not found: " + package.string());
    }
    ConfigScalars scalars = {{"id", entry.string("id")}, {"path", package.string()}};
    if (const auto labels = entry.string_value("labels")) {
      labels_path = *labels;
      scalars["labels"] = labels_path;
    }
    model_entries.push_back(scalars);
  }
  const fs::path cloud_dir = env_or_skip(
      "SIMANEAT_APPS_TEST_POINT_CLOUD_DIR",
      "folder of KITTI .bin point clouds with the original model's reference_detections.json");
  const fs::path reference_path = cloud_dir / "reference_detections.json";
  if (!fs::exists(reference_path)) {
    std::cerr << "[FAIL] " << reference_path << " does not exist\n";
    return 1;
  }
  int clouds = 0;
  for (const auto& entry : fs::directory_iterator(cloud_dir)) {
    clouds += entry.path().extension() == ".bin" ? 1 : 0;
  }

  const std::string out_dir = create_test_output_dir(kExampleName, "test_reference_frames");
  if (out_dir.empty()) {
    return 1;
  }
  const fs::path config_path = fs::path(out_dir).parent_path() / "config.yaml";
  write_e2e_config(kExampleName, config_path,
                   {{"input.source", fs::absolute(cloud_dir).string()}, {"output.dir", out_dir}},
                   {}, {{"model", model_entries}});

  const int timeout_ms = env_int_or_default("SIMANEAT_APPS_TEST_TIMEOUT_MS", 120000);
  const ProcessResult run = spawn_and_wait(binary, {"--config", config_path.string()}, timeout_ms);
  std::vector<std::string> problems;
  if (run.exit_code != 0) {
    std::cerr << "[FAIL] exit code " << run.exit_code << "\nstderr:\n" << run.stderr_text << "\n";
    return 1;
  }

  const double min_score = shipped.number("inference.min_score");
  const int max_detections = shipped.integer("inference.max_detections");
  const auto label_list = sima_examples::load_labels(labels_path);
  const std::set<std::string> labels(label_list.begin(), label_list.end());

  const std::string image_problem = saved_frames_problem(out_dir, clouds);
  if (!image_problem.empty()) {
    problems.push_back(image_problem);
  }
  int results = 0;
  for (const auto& entry : fs::directory_iterator(out_dir)) {
    if (entry.path().extension() != ".json") {
      continue;
    }
    ++results;
    const auto frame_problems = detection_problems(
        entry.path().stem().string(), read_json(entry.path()), labels, min_score, max_detections);
    problems.insert(problems.end(), frame_problems.begin(), frame_problems.end());
  }
  if (results != clouds) {
    problems.push_back(std::to_string(results) + " JSON results for " + std::to_string(clouds) +
                       " point clouds");
  }

  const ReferenceMatch match = match_reference(read_json(reference_path), out_dir, min_score);
  problems.insert(problems.end(), match.problems.begin(), match.problems.end());
  std::cout << "[INFO] " << match.matched << " of " << match.wanted
            << " reference boxes at score >= " << min_score
            << " agree with a box of the run in class, centre, size, and yaw\n";
  if (match.wanted == 0 ||
      match.matched < static_cast<int>(std::ceil(kMinMatchedShare * match.wanted))) {
    problems.push_back("matched " + std::to_string(match.matched) + " of " +
                       std::to_string(match.wanted) + " reference boxes, fewer than " +
                       std::to_string(static_cast<int>(kMinMatchedShare * 100)) + "%");
  }

  for (const std::string& problem : problems) {
    std::cerr << "[FAIL] " << problem << "\n";
  }
  remove_dir(out_dir);
  if (!problems.empty()) {
    return 1;
  }
  std::cout << "[OK] pointpillars-lidar-detector matched the reference on " << clouds
            << " point clouds\n";
  return 0;
}
