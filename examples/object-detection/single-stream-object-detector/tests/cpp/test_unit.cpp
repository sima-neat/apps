// Unit tests for the single-stream object detector: the checks the application leaves to its
// config. tests/python/test_unit.py runs the same checks against main.py's tables. This example
// also holds the tests of the shared C++ Config::choice, its type errors, and require_set, since
// support/ has no C++ test program.

#include "sima_examples/config.h"
#include "sima_examples/labels.h"
#include "sima_examples/testing/test_checks.h"

#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

using sima_examples::testing::expect_true;

namespace {

// The checks the application leaves to its config: the values it reads are usable.
bool test_shipped_config_names_a_supported_input_model_and_labels() {
  const fs::path common_dir = "examples/object-detection/single-stream-object-detector/src/common";
  const auto config = sima_examples::Config::load(common_dir / "config.yaml");
  const std::string type = config.string("input.type");
  const std::string codec = config.string("input.codec");
  bool ok = expect_true(type == "rtsp" || type == "http" || type == "usb",
                        "the shipped input type is supported");
  ok &= expect_true(codec == "h264" || codec == "h265" || codec == "mjpeg",
                    "the shipped codec is supported");
  ok &= expect_true(fs::path(config.string("model.path")).filename() == "yolo26m_w16a16_mpk.tar.gz",
                    "model.path names the YOLO26m package");
  // YOLO26's class IDs index the 80 COCO labels.
  ok &= expect_true(sima_examples::load_labels(config.string("model.labels")).size() == 80U,
                    "model.labels lists the 80 COCO classes");
  ok &= expect_true(
      config.integer("input.width") >= 0 && config.integer("input.height") >= 0 &&
          config.integer("input.fps") >= 0 && config.integer("input.rtsp.latency_ms") >= 0 &&
          config.integer("inference.frames") >= 0 && config.integer("inference.max_detections") > 0,
      "the shipped sizes, latency, and frame counts are in range");
  ok &= expect_true(
      config.number("inference.min_score") >= 0.0 && config.number("inference.min_score") <= 1.0 &&
          config.number("inference.nms_iou") >= 0.0 && config.number("inference.nms_iou") <= 1.0,
      "the shipped score and IoU thresholds are from 0 to 1");
  for (const std::string key :
       {"output.insight.video_port_base", "output.insight.metadata_port_base"}) {
    ok &= expect_true(config.integer(key) >= 1 && config.integer(key) <= 65535, key + " is a port");
  }
  // Core sends to 127.0.0.1 when the host is empty.
  ok &=
      expect_true(!config.string("output.insight.host").empty() && config.boolean("input.rtsp.tcp"),
                  "the shipped Insight host is set and RTSP runs over TCP");
  return ok;
}

// An unknown table value names the key, the value, and the choices, as in Python.
bool test_choice_names_the_key_and_the_value() {
  const fs::path path = fs::temp_directory_path() / "single-stream-choice-test.yaml";
  std::ofstream(path) << "input:\n  codec: h265\n  type: vp8\n";
  const auto config = sima_examples::Config::load(path);
  const std::map<std::string, int> codecs = {{"h264", 1}, {"h265", 2}, {"mjpeg", 3}};
  bool ok = expect_true(config.choice("input.codec", codecs) == 2, "choice returns the entry");
  std::string error;
  try {
    (void)config.choice("input.type", codecs);
  } catch (const std::runtime_error& thrown) {
    error = thrown.what();
  }
  fs::remove(path);
  ok &= expect_true(error == "input.type: unknown value 'vp8' (expected h264, h265, mjpeg)",
                    "an unknown value names the key, the value, and the choices: " + error);
  return ok;
}

// A value of the wrong type names the key and the value, as in Python, also when the standard
// conversion rejects it outright.
bool test_wrong_type_names_the_key_and_the_value() {
  const fs::path path = fs::temp_directory_path() / "single-stream-type-test.yaml";
  std::ofstream(path) << "input:\n  width: wide\n  height: 720x\n  fps: 99999999999\n"
                         "inference:\n  min_score: high\n"
                         "rtsp:\n  tcp: yes\n";
  const auto config = sima_examples::Config::load(path);
  const auto error = [&](const std::function<void()>& read) {
    try {
      read();
    } catch (const std::runtime_error& thrown) {
      return std::string(thrown.what());
    }
    return std::string("no error");
  };
  const std::vector<std::pair<std::string, std::string>> cases = {
      {error([&] { (void)config.integer("input.width"); }),
       "input.width must be an integer, got 'wide'"},
      {error([&] { (void)config.integer("input.height"); }),
       "input.height must be an integer, got '720x'"},
      {error([&] { (void)config.integer("input.fps"); }),
       "input.fps must be an integer, got '99999999999'"},
      {error([&] { (void)config.number("inference.min_score"); }),
       "inference.min_score must be a number, got 'high'"},
      {error([&] { (void)config.boolean("rtsp.tcp"); }),
       "rtsp.tcp must be true or false, got 'yes'"},
  };
  fs::remove(path);
  bool ok = true;
  for (const auto& [actual, expected] : cases) {
    ok &= expect_true(actual == expected, "the error names the key and the value: " + actual);
  }
  return ok;
}

// Placeholders in a scalar, a list item, a longer value, and a list-of-mappings field.
const std::string kUnset =
    "model:\n  path: <model-path>   # Example: models/<model-pack>.tar.gz\n"
    "  labels: coco.txt\n"
    "input:\n  source:\n    - rtsp://cam/1\n    - <rtsp-url-2>\n"
    "  url: rtsp://<rtsp-source-ip>:<port>/<stream-name>\n"
    "tracking:\n  - class: person\n  - class: <class-name>\n";

// The message require_set(unread) throws, or "" when it does not throw.
std::string unset_error(const std::string& text, const fs::path& path,
                        const std::vector<std::string>& unread = {}) {
  std::ofstream(path) << text;
  const auto config = sima_examples::Config::load(path);
  std::string error;
  try {
    config.require_set(unread);
  } catch (const std::runtime_error& thrown) {
    error = thrown.what();
  }
  fs::remove(path);
  return error;
}

// One error lists every value that holds a placeholder, and the file, as in Python. load and the
// getters keep the value, so tests read a shipped config.
bool test_require_set_lists_every_unset_value_and_the_file() {
  const fs::path path = fs::temp_directory_path() / "single-stream-unset-test.yaml";
  std::ofstream(path) << kUnset;
  bool ok = expect_true(sima_examples::Config::load(path).string("model.path") == "<model-path>",
                        "load keeps the placeholder");
  const std::string error = unset_error(kUnset, path);
  for (const std::string key : {"model.path", "input.source[1]", "input.url", "tracking[1].class"}) {
    ok &= expect_true(error.find(key) != std::string::npos, "the error names " + key);
  }
  ok &= expect_true(error.find(path.string()) != std::string::npos, "the error names the file");
  for (const std::string key : {"model.labels", "input.source[0]", "tracking[0].class"}) {
    ok &= expect_true(error.find(key) == std::string::npos, "a set value is not listed: " + key);
  }
  return ok;
}

// A placeholder only in a comment, or a value with a '<' that is not one, is set.
bool test_require_set_passes_when_only_comments_hold_placeholders() {
  const fs::path path = fs::temp_directory_path() / "single-stream-set-test.yaml";
  const std::string error =
      unset_error("model:\n  path: m.tar.gz   # Example: models/<model-pack>.tar.gz\n"
                  "app:\n  rule: a<b and C<D>\n  count: 3\n",
                  path);
  return expect_true(error.empty(), "a set config passes: " + error);
}

// The keys a mode leaves unread do not count, as in Python.
bool test_require_set_skips_the_keys_a_mode_leaves_unread() {
  const fs::path path = fs::temp_directory_path() / "single-stream-unread-test.yaml";
  bool ok = expect_true(unset_error(kUnset, path, {"model", "input", "tracking"}).empty(),
                        "unread keys pass");
  const std::string error = unset_error(kUnset, path, {"model", "input.source"});
  ok &= expect_true(error.find("input.url") != std::string::npos &&
                        error.find("model.path") == std::string::npos,
                    "only the read keys are listed: " + error);
  return ok;
}

} // namespace

int main() {
  bool ok = test_shipped_config_names_a_supported_input_model_and_labels();
  ok &= test_choice_names_the_key_and_the_value();
  ok &= test_wrong_type_names_the_key_and_the_value();
  ok &= test_require_set_lists_every_unset_value_and_the_file();
  ok &= test_require_set_passes_when_only_comments_hold_placeholders();
  ok &= test_require_set_skips_the_keys_a_mode_leaves_unread();
  return ok ? 0 : 1;
}
