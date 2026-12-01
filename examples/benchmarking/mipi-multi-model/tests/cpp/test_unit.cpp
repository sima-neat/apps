// Unit tests for the MIPI multi-model example. The metadata it sends is tested with the shared
// library, in the multi-stream multi-model example's unit test. tests/python/test_unit.py runs the
// same tests in Python.

#include "../../src/cpp/utils/results.h"
#include "sima_examples/config.h"
#include "sima_examples/labels.h"
#include "sima_examples/testing/test_checks.h"

#include <filesystem>
#include <string>

namespace fs = std::filesystem;

using sima_examples::testing::expect_true;

namespace {

// The checks the application leaves to its config: the values it reads are usable.
bool test_shipped_config_names_a_supported_model_camera_mode_and_labels() {
  const fs::path common_dir = "examples/benchmarking/mipi-multi-model/src/common";
  const auto config = sima_examples::Config::load(common_dir / "config.yaml");
  bool ok = expect_true(config.string("model.id") == "yolo26", "the shipped model is yolo26");
  const fs::path model_path = common_dir / config.string("model.path");
  ok &= expect_true(model_path.filename() == "yolo26n_w8a8_mpk.tar.gz",
                    "model.path names the yolo26n package");
  // The packaged path reaches prebuilt-apps/models from the config file.
  const std::string resolved = fs::absolute(model_path).lexically_normal().string();
  ok &= expect_true(resolved.starts_with(fs::absolute("models").string() + "/"),
                    "model.path reaches the models folder: " + resolved);
  // The model's 80 class IDs index the labels directly.
  ok &= expect_true(sima_examples::load_labels(config.string("model.labels")).size() == 80U,
                    "model.labels lists the 80 COCO classes");
  for (const std::string key :
       {"input.width", "input.height", "input.fps", "inference.max_detections"}) {
    ok &= expect_true(config.integer(key) > 0, key + " is positive");
  }
  ok &= expect_true(config.integer("inference.frames") >= 0, "inference.frames is not negative");
  // Core's box decode rejects a score threshold of 1 when it builds the model.
  ok &= expect_true(config.number("inference.min_score") >= 0.0 &&
                        config.number("inference.min_score") < 1.0,
                    "inference.min_score is from 0 to below 1");
  ok &= expect_true(config.number("inference.nms_iou") >= 0.0 &&
                        config.number("inference.nms_iou") <= 1.0,
                    "inference.nms_iou is from 0 to 1");
  for (const std::string key :
       {"output.insight.video_port_base", "output.insight.metadata_port_base"}) {
    ok &= expect_true(config.integer(key) >= 1 && config.integer(key) <= 65535,
                      key + " is a UDP port");
  }
  ok &= expect_true(!config.string("output.insight.host").empty(), "output.insight.host is set");
  return ok;
}

bool test_classification_line_names_the_best_class_and_its_score() {
  const std::string line = results::classification_line({0.1F, 0.7F, 0.2F});
  return expect_true(line == "class_id=1 score=0.700", "classification line: " + line);
}

bool test_depth_line_gives_the_smallest_and_largest_value() {
  const std::string line = results::depth_line({2.0F, 0.5F, 3.125F, 1.0F});
  return expect_true(line == "depth min=0.500 max=3.125", "depth line: " + line);
}

} // namespace

int main() {
  bool ok = true;
  ok &= test_shipped_config_names_a_supported_model_camera_mode_and_labels();
  ok &= test_classification_line_names_the_best_class_and_its_score();
  ok &= test_depth_line_gives_the_smallest_and_largest_value();
  return ok ? 0 : 1;
}
