// The pose estimator's tests, as tests/python/test_unit.py.

#include "sima_examples/config.h"
#include "sima_examples/pose_egress.h"
#include "sima_examples/testing/test_checks.h"

#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;

using sima_examples::testing::expect_true;

namespace {

const fs::path kExampleDir = "examples/pose-estimation/multi-stream-pose-estimator";
// MetadataSender rejects a message above 65507 bytes, and Core's envelope around `data` takes the
// rest.
constexpr std::size_t kDataByteLimit = 65507 - 1024;

// The checks the application leaves to its config: the values it reads are usable.
bool test_shipped_config_is_usable() {
  const fs::path common_dir = kExampleDir / "src/common";
  const auto config = sima_examples::Config::load(common_dir / "config.yaml");
  const std::string codec = config.string("input.codec");
  const auto sources = config.string_list("input.source");
  bool ok = expect_true(!sources.empty() && sources.size() <= 4U,
                        "the shipped config lists one to four streams");
  ok &= expect_true(codec == "h264" || codec == "h265", "the shipped codec is supported");
  const fs::path model_path = common_dir / config.string("model.path");
  ok &= expect_true(model_path.filename() == "yolo26m_pose_w8a8_mpk.tar.gz",
                    "model.path names the yolo26m_pose w8a8 package");
  // The packaged path reaches prebuilt-apps/models from the config file.
  const std::string reached = fs::absolute(model_path).lexically_normal().string();
  const std::string models = fs::absolute("models").lexically_normal().string() + "/";
  ok &=
      expect_true(reached.rfind(models, 0) == 0, "model.path reaches models/ from the config file");
  ok &= expect_true(config.integer("input.width") >= 0 && config.integer("input.height") >= 0 &&
                        config.integer("input.fps") >= 0 &&
                        config.integer("input.rtsp.latency_ms") >= 0 &&
                        config.integer("inference.frames") >= 0,
                    "the shipped sizes, latency, and frame count are in range");
  ok &= expect_true(config.integer("inference.max_detections") > 0 &&
                        config.integer("inference.max_detections") <= 50,
                    "the shipped pose count is from 1 to 50");
  for (const std::string key : {"inference.min_score", "inference.nms_iou"}) {
    ok &= expect_true(config.number(key) >= 0.0 && config.number(key) <= 1.0,
                      key + " is from 0 to 1");
  }
  ok &= expect_true(config.integer("inference.max_inflight_per_stream") > 0 &&
                        config.integer("inference.max_inflight_total") > 0,
                    "the shipped inflight limits are positive");
  for (const std::string key :
       {"output.insight.video_port_base", "output.insight.metadata_port_base"}) {
    ok &= expect_true(config.integer(key) >= 1 && config.integer(key) <= 65535, key + " is a port");
  }
  // Core sends to 127.0.0.1 when the host is empty.
  ok &=
      expect_true(!config.string("output.insight.host").empty(), "the shipped Insight host is set");
  // Read for their type only: true and false are both valid.
  (void)config.boolean("input.rtsp.tcp");
  (void)config.boolean("output.video_enabled");
  return ok;
}

// inference.max_detections poses with four-digit coordinates fit one message.
bool test_the_most_poses_a_frame_keeps_fit_one_metadata_message() {
  const auto config = sima_examples::Config::load(kExampleDir / "src/common/config.yaml");
  const auto rows = static_cast<std::size_t>(config.integer("inference.max_detections"));
  std::vector<float> boxes;
  std::vector<float> keypoints;
  for (std::size_t i = 0; i < rows; ++i) {
    boxes.insert(boxes.end(), {-1000.5f, -1000.5f, 3839.5f, 2159.5f, 0.123f, 0.0f});
    for (int k = 0; k < 17; ++k) {
      keypoints.insert(keypoints.end(), {-1000.5f, -1000.5f, 0.123f});
    }
  }
  const std::string data = sima_examples::pose_egress::Entry{
      {"poses",
       sima_examples::pose_egress::poses(
           boxes, keypoints)}}.dump();
  return expect_true(data.size() <= kDataByteLimit,
                     "the poses fit one message: " + std::to_string(data.size()) + " bytes");
}

} // namespace

int main() {
  bool ok = test_shipped_config_is_usable();
  ok &= test_the_most_poses_a_frame_keeps_fit_one_metadata_message();
  return ok ? 0 : 1;
}
