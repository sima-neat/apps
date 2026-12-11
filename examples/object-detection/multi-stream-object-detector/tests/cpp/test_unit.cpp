// Unit tests for the multi-stream object detector. tests/python/test_unit.py runs the same checks
// in Python.
#include "sima_examples/config.h"
#include "sima_examples/labels.h"
#include "sima_examples/testing/test_checks.h"
#include "sima_examples/testing/test_config.h"

#include <filesystem>
#include <string>

namespace fs = std::filesystem;

using sima_examples::testing::expect_true;

namespace {

const fs::path kExampleDir = "examples/object-detection/multi-stream-object-detector";

// The checks the application leaves to its config: the values it reads are usable.
bool test_shipped_config_names_a_supported_model_input_and_labels() {
  const fs::path common_dir = kExampleDir / "src" / "common";
  const auto config = sima_examples::testing::shipped_config(common_dir / "config.yaml");
  const std::string codec = config.string("input.codec");
  // The README's download command unpacks the package here, under prebuilt-apps/models.
  bool ok = expect_true(
      (fs::absolute(common_dir) / config.string("model.path")).lexically_normal() ==
          (fs::absolute("models") / "yolo26m/w8a8/yolo26m_w8a8_mpk.tar.gz").lexically_normal(),
      "model.path starts at the config file and reaches the YOLO26m package");
  // YOLO26 scores the 80 COCO classes.
  ok &= expect_true(sima_examples::load_labels(config.string("model.labels")).size() == 80,
                    "model.labels lists the 80 COCO classes");
  ok &= expect_true(!config.string_list("input.source").empty(), "the config lists a stream");
  ok &= expect_true(codec == "h264" || codec == "h265", "the shipped codec is supported");
  // agents/coding-style.md: an RTSP config leaves the frame size to the probe.
  ok &= expect_true(config.integer("input.width") == 0 && config.integer("input.height") == 0,
                    "the probe reads the frame size");
  ok &= expect_true(config.integer("input.fps") >= 0 &&
                        config.integer("input.rtsp.latency_ms") >= 0 &&
                        config.integer("inference.frames") >= 0,
                    "frame rate, latency, and frame limit are not negative");
  // Scores are at most 1, so a threshold of 1 or more keeps no box.
  ok &= expect_true(config.integer("inference.max_detections") > 0 &&
                        config.number("inference.min_score") >= 0.0 &&
                        config.number("inference.min_score") < 1.0 &&
                        config.number("inference.nms_iou") >= 0.0 &&
                        config.number("inference.nms_iou") <= 1.0,
                    "the detection limits are usable");
  for (const char* key : {"output.insight.video_port_base", "output.insight.metadata_port_base"}) {
    ok &= expect_true(config.integer(key) >= 1 && config.integer(key) <= 65535,
                      std::string(key) + " is a UDP port");
  }
  // Core sends to 127.0.0.1 when the host is empty.
  ok &= expect_true(!config.string("output.insight.host").empty(), "the Insight host is set");
  return ok;
}

} // namespace

int main() {
  return test_shipped_config_names_a_supported_model_input_and_labels() ? 0 : 1;
}
