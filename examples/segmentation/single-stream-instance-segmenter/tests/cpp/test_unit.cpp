// The unit test of tests/python/test_unit.py: the checks the application leaves to its config.
// The segments it sends are tested with the shared library, in the multi-stream multi-model
// example's unit test.

#include "sima_examples/config.h"
#include "sima_examples/labels.h"
#include "sima_examples/testing/test_checks.h"
#include "sima_examples/testing/test_config.h"

#include <filesystem>
#include <iostream>
#include <set>
#include <string>

namespace fs = std::filesystem;

using sima_examples::testing::expect_true;

namespace {

// The values the application reads from the shipped config are usable.
bool test_shipped_config_is_usable() {
  const fs::path common_dir = "examples/segmentation/single-stream-instance-segmenter/src/common";
  const auto config = sima_examples::testing::shipped_config(common_dir / "config.yaml");
  const fs::path model_path = common_dir / config.string("model.path");
  bool ok = expect_true(model_path.filename() == "yolo26m_seg_w16a16_mpk.tar.gz",
                        "model.path names the default package");
  // The packaged path reaches prebuilt-apps/models from the config file.
  const std::string resolved = fs::absolute(model_path).lexically_normal().string();
  ok &= expect_true(resolved.starts_with(fs::absolute("models").string() + "/"),
                    "model.path reaches the models folder: " + resolved);
  // The model's 80 class IDs index the labels directly.
  ok &= expect_true(sima_examples::load_labels(config.string("model.labels")).size() == 80U,
                    "model.labels lists the 80 COCO classes");
  ok &= expect_true(config.string("input.source").starts_with("rtsp://"),
                    "input.source is an RTSP URL");
  ok &= expect_true(
      std::set<std::string>{"h264", "h265", "mjpeg"}.count(config.string("input.codec")) == 1U,
      "input.codec is h264, h265, or mjpeg");
  for (const std::string key :
       {"input.width", "input.height", "input.fps", "input.rtsp.latency_ms", "inference.frames"}) {
    ok &= expect_true(config.integer(key) >= 0, key + " is not negative");
  }
  ok &= expect_true(config.integer("inference.max_detections") > 0,
                    "inference.max_detections is positive");
  for (const std::string key : {"inference.min_score", "inference.nms_iou"}) {
    ok &= expect_true(config.number(key) >= 0.0 && config.number(key) <= 1.0,
                      key + " is from 0 to 1");
  }
  for (const std::string key :
       {"output.insight.video_port_base", "output.insight.metadata_port_base"}) {
    ok &= expect_true(config.integer(key) >= 1 && config.integer(key) <= 65535,
                      key + " is a UDP port");
  }
  ok &= expect_true(!config.string("output.insight.host").empty(), "output.insight.host is set");
  // Read for its type only: true and false are both valid.
  (void)config.boolean("input.rtsp.tcp");
  return ok;
}

} // namespace

int main() {
  const bool ok = test_shipped_config_is_usable();
  std::cout << (ok ? "[OK] single-stream-instance-segmenter unit tests\n"
                   : "[FAIL] single-stream-instance-segmenter unit tests\n");
  return ok ? 0 : 1;
}
