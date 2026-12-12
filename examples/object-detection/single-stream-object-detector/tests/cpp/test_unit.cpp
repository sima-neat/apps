// Unit tests for the single-stream object detector: the checks the application leaves to its
// config. tests/python/test_unit.py runs the same checks against main.py's tables. This example
// also holds the tests of the shared C++ Config::choice, its type and unset-value errors, and
// shipped_config, since support/ has no C++ test program.

#include "sima_examples/config.h"
#include "sima_examples/labels.h"
#include "sima_examples/testing/test_checks.h"
#include "sima_examples/testing/test_config.h"
#include "sima_examples/testing/test_process.h"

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
  const auto config = sima_examples::testing::shipped_config(common_dir / "config.yaml");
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

// Placeholders in a scalar, an integer key, a list item, a longer value, a list-of-mappings
// field, a key the test does not read, and a comment, as in tests/scripts/test_config.py.
const std::string kUnset =
    "model:\n  path: <model-path>   # Example: models/<model-pack>.tar.gz\n"
    "  labels: coco.txt\n"
    "input:\n  fps: <fps>\n  source:\n    - rtsp://cam/1\n    - <rtsp-url-2>\n"
    "  url: rtsp://<rtsp-source-ip>:<port>/<stream-name>\n"
    "tracking:\n  - class: person\n  - class: <class-name>\n"
    "output:\n  host: <insight-host-ip>\n";

// A config.yaml path in the test's own scratch directory.
fs::path scratch_config(const std::string& test_name) {
  return fs::path(sima_examples::testing::create_test_scratch_dir("single-stream-object-detector",
                                                                  test_name)) /
         "config.yaml";
}

// The message `read` throws on kUnset, or "" when it does not throw.
std::string unset_error(const std::function<void(const sima_examples::Config&)>& read,
                        const fs::path& path) {
  std::ofstream(path) << kUnset;
  const auto config = sima_examples::Config::load(path);
  fs::remove(path);
  try {
    read(config);
  } catch (const std::runtime_error& thrown) {
    return thrown.what();
  }
  return "";
}

// A getter that reads a placeholder lists it first, then every other one, then the file. The
// text is the one tests/scripts/test_config.py expects from Python.
bool test_a_read_placeholder_lists_every_unset_value_and_the_file() {
  const fs::path dir = sima_examples::testing::create_test_scratch_dir(
      "single-stream-object-detector", "test_a_read_placeholder_lists_every_unset_value");
  const fs::path path = fs::path(dir) / "config.yaml";
  const std::string error =
      unset_error([](const auto& config) { (void)config.string("input.url"); }, path);
  sima_examples::testing::remove_dir(dir.string());
  const std::string expected = "config.yaml has unset values:\n"
                               "  input.url = rtsp://<rtsp-source-ip>:<port>/<stream-name>\n"
                               "  model.path = <model-path>\n"
                               "  input.fps = <fps>\n"
                               "  input.source[1] = <rtsp-url-2>\n"
                               "  tracking[1].class = <class-name>\n"
                               "  output.host = <insight-host-ip>\n"
                               "Set them in " +
                               path.string() + ".";
  return expect_true(error == expected, "the unset error matches Python's: " + error);
}

// Each getter lists the placeholder it reads first, then the rest of the file: a scalar, an
// integer key, an optional getter, a list item, a scalar and an optional read of a list, and a
// list-of-mappings field.
bool test_each_getter_lists_the_placeholder_it_reads_first() {
  using Read = std::function<void(const sima_examples::Config&)>;
  const std::vector<std::pair<Read, std::string>> cases = {
      {[](const auto& config) { (void)config.string("model.path"); }, "model.path = <model-path>"},
      {[](const auto& config) { (void)config.integer("input.fps"); }, "input.fps = <fps>"},
      {[](const auto& config) { (void)config.string_or("input.fps", ""); }, "input.fps = <fps>"},
      {[](const auto& config) { (void)config.string_list("input.source"); },
       "input.source[1] = <rtsp-url-2>"},
      {[](const auto& config) { (void)config.string("input.source"); },
       "input.source[1] = <rtsp-url-2>"},
      {[](const auto& config) { (void)config.string_or("input.source", ""); },
       "input.source[1] = <rtsp-url-2>"},
      {[](const auto& config) { (void)config.mapping_list("tracking").at(1).string("class"); },
       "tracking[1].class = <class-name>"},
  };
  const fs::path path = scratch_config("test_each_getter_lists_the_placeholder_it_reads_first");
  bool ok = true;
  for (const auto& [read, first] : cases) {
    const std::string error = unset_error(read, path);
    const auto start = error.find('\n') + 1;
    ok &= expect_true(error.compare(start, first.size() + 3, "  " + first + "\n") == 0 &&
                          error.find("\n  model.path = <model-path>\n") != std::string::npos,
                      "the read placeholder comes first, then the rest: " + error);
  }
  return ok;
}

// A mapping_list key whose value is a placeholder is unset, not a value of the wrong kind.
bool test_a_mapping_list_that_is_a_placeholder_is_unset() {
  const fs::path path = scratch_config("test_a_mapping_list_that_is_a_placeholder_is_unset");
  std::ofstream(path) << "stages: <stage-list>\nmodel:\n  path: <model-path>\n";
  const auto config = sima_examples::Config::load(path);
  fs::remove(path);
  std::string error;
  try {
    (void)config.mapping_list("stages");
  } catch (const std::runtime_error& thrown) {
    error = thrown.what();
  }
  const std::string lines = "\n  stages = <stage-list>\n  model.path = <model-path>\n";
  return expect_true(error.find(lines) == error.find('\n') &&
                         error.find(lines) != std::string::npos,
                     "the placeholder list is unset: " + error);
}

// A placeholder the example does not read, or one in a comment, does not throw.
bool test_a_placeholder_that_is_not_read_does_not_throw() {
  const fs::path path = scratch_config("test_a_placeholder_that_is_not_read_does_not_throw");
  bool ok =
      expect_true(unset_error(
                      [](const auto& config) {
                        if (config.string("model.labels") != "coco.txt" ||
                            config.mapping_list("tracking").at(0).string("class") != "person") {
                          throw std::runtime_error("wrong values");
                        }
                      },
                      path)
                      .empty(),
                  "unread placeholders do not throw");
  std::ofstream(path) << "model:\n  path: m.tar.gz   # Example: models/<model-pack>.tar.gz\n"
                         "app:\n  rule: a<b and C<D>\n";
  const auto config = sima_examples::Config::load(path);
  fs::remove(path);
  ok &= expect_true(config.string("model.path") == "m.tar.gz" &&
                        config.string("app.rule") == "a<b and C<D>",
                    "a comment and a '<' that is not a placeholder are not unset");
  return ok;
}

// shipped_config sets each placeholder to its test value and names one it has none for.
bool test_shipped_config_sets_the_test_values() {
  const fs::path path = scratch_config("test_shipped_config_sets_the_test_values");
  std::ofstream(path) << "input:\n  source:\n    - <rtsp-url-2>\n"
                         "  url: rtsp://<rtsp-source-ip>:<port>/<stream-name>   # <not-a-value>\n"
                         "output:\n  host: <insight-host-ip>\n";
  const auto config = sima_examples::testing::shipped_config(path);
  bool ok = expect_true(config.string_list("input.source") ==
                                std::vector<std::string>{"rtsp://127.0.0.1/2"} &&
                            config.string("input.url") == "rtsp://127.0.0.1:8554/stream" &&
                            config.string("output.host") == "127.0.0.1",
                        "shipped_config sets the test values");
  std::ofstream(path) << "model:\n  path: <new-model-path>\n";
  std::string error;
  try {
    (void)sima_examples::testing::shipped_config(path);
  } catch (const std::runtime_error& thrown) {
    error = thrown.what();
  }
  fs::remove(path);
  ok &= expect_true(error.find("<new-model-path>, which has no test value") != std::string::npos,
                    "shipped_config names a placeholder without a test value: " + error);
  return ok;
}

} // namespace

int main() {
  bool ok = test_shipped_config_names_a_supported_input_model_and_labels();
  ok &= test_choice_names_the_key_and_the_value();
  ok &= test_wrong_type_names_the_key_and_the_value();
  ok &= test_a_read_placeholder_lists_every_unset_value_and_the_file();
  ok &= test_each_getter_lists_the_placeholder_it_reads_first();
  ok &= test_a_mapping_list_that_is_a_placeholder_is_unset();
  ok &= test_a_placeholder_that_is_not_read_does_not_throw();
  ok &= test_shipped_config_sets_the_test_values();
  return ok ? 0 : 1;
}
