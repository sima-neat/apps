// Unit test for superpoint-feature-matcher: CLI handling and the configuration rules the binary
// checks before it loads a model or opens a stream. Each case exits with code 2 and names the key.
#include "sima_examples/testing/test_checks.h"
#include "sima_examples/testing/test_config.h"
#include "sima_examples/testing/test_process.h"

#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using sima_examples::testing::example_common_config_path;
using sima_examples::testing::expect_contains;
using sima_examples::testing::expect_true;
using sima_examples::testing::remove_dir;
using sima_examples::testing::spawn_and_wait;
using sima_examples::testing::write_scratch_config;

namespace {

constexpr const char* kExampleName = "superpoint-feature-matcher";

// The model list of kComplete: SuperPoint, then LightGlue. The model files do not exist, so a
// config that passes validation stops at the model check.
const std::string kLightGlueEntry = "  - id: lightglue\n"
                                    "    path: models/lightglue.tar.gz\n";
const std::string kModels = "model:\n"
                            "  - id: superpoint\n"
                            "    path: /does/not/exist/superpoint.tar.gz\n" +
                            kLightGlueEntry;
// A complete config for RTSP and LightGlue: every key the example reads for them, each line
// unique, so a case changes one thing.
const std::string kComplete = kModels + "input:\n"
                                        "  type: rtsp\n"
                                        "  source: rtsp://127.0.0.1:8554/src1\n"
                                        "  codec: h264\n"
                                        "  width: 0\n"
                                        "  height: 0\n"
                                        "  fps: 0\n"
                                        "  rtsp:\n"
                                        "    tcp: true\n"
                                        "    latency_ms: 100\n"
                                        "inference:\n"
                                        "  frames: 0\n"
                                        "output:\n"
                                        "  dir: \"\"\n"
                                        "  save_every: 0\n"
                                        "  insight:\n"
                                        "    host: 127.0.0.1\n"
                                        "    video_port_base: 9000\n"
                                        "    bitrate_kbps: 8000\n"
                                        "app:\n"
                                        "  match_threshold: 0.1\n";

// kComplete with each `text`, which must occur in it once, replaced; an empty replacement
// removes the text.
std::string config_with(const std::vector<std::pair<std::string, std::string>>& replacements) {
  std::string config = kComplete;
  for (const auto& [text, replacement] : replacements) {
    const auto at = config.find(text);
    if (at == std::string::npos || config.find(text, at + 1) != std::string::npos) {
      throw std::logic_error("kComplete must hold this text once: " + text);
    }
    config.replace(at, text.size(), replacement);
  }
  return config;
}

std::string config_with(const std::string& text, const std::string& replacement) {
  return config_with({{text, replacement}});
}

struct ConfigCase {
  std::string name;
  std::string body;
  // The error after "Error: ". A missing key's error starts with the config's path, which the
  // check puts before a message that starts with "is missing".
  std::string message;
};

bool expect_config_error(const std::string& binary, const ConfigCase& config_case) {
  const auto path = write_scratch_config(kExampleName, config_case.name, config_case.body);
  const auto result = spawn_and_wait(binary, {"--config", path.string()}, 20000);
  remove_dir(path.parent_path().string());
  const std::string message = config_case.message.rfind("is missing ", 0) == 0
                                  ? path.string() + " " + config_case.message
                                  : config_case.message;
  return expect_true(result.exit_code == 2, config_case.name + " exits with code 2") &&
         expect_contains(result.stderr_text, "Error: " + message,
                         config_case.name + " reports: " + message);
}

} // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: " << argv[0] << " <example-binary>\n";
    return 2;
  }
  const std::string binary = argv[1];
  bool ok = true;

  const auto help = spawn_and_wait(binary, {"--help"}, 20000);
  ok &= expect_true(help.exit_code == 0, "--help exits with code 0") &&
        expect_contains(help.stdout_text, "Usage", "--help prints usage");

  const auto unknown = spawn_and_wait(binary, {"--bogus"}, 20000);
  ok &= expect_true(unknown.exit_code == 2, "unknown argument exits with code 2") &&
        expect_contains(unknown.stderr_text, "unknown argument", "unknown argument is named");

  const auto missing_value = spawn_and_wait(binary, {"--config"}, 20000);
  ok &= expect_true(missing_value.exit_code == 2, "--config without a path exits with code 2") &&
        expect_contains(missing_value.stderr_text, "--config requires a path",
                        "--config without a path is reported");

  const auto missing_config = spawn_and_wait(binary, {"--config", "/does/not/exist.yaml"}, 20000);
  ok &= expect_true(missing_config.exit_code == 2, "missing config exits with code 2") &&
        expect_contains(missing_config.stderr_text, "Error:", "missing config is reported");

  // The shipped config holds placeholders, such as the RTSP URL's, that a user sets first.
  const auto shipped = spawn_and_wait(
      binary, {"--config", example_common_config_path(kExampleName).string()}, 20000);
  ok &= expect_true(shipped.exit_code == 2, "shipped config with placeholders exits with code 2") &&
        expect_contains(shipped.stderr_text, "input.source = rtsp://<rtsp-source-ip>",
                        "shipped config names its unset input.source");

  // A relative model path starts at the config file's folder, not the working directory.
  const auto relative =
      write_scratch_config(kExampleName, "relative_model_path",
                           config_with("    path: /does/not/exist/superpoint.tar.gz\n",
                                       "    path: models/superpoint.tar.gz\n"));
  const auto relative_result = spawn_and_wait(binary, {"--config", relative.string()}, 20000);
  remove_dir(relative.parent_path().string());
  ok &= expect_true(relative_result.exit_code == 2, "relative_model_path exits with code 2") &&
        expect_contains(
            relative_result.stderr_text,
            "Error: model does not exist: " +
                (std::filesystem::absolute(relative).parent_path() / "models/superpoint.tar.gz")
                    .string(),
            "a relative model path starts at the config file's folder");

  const std::pair<std::string, std::string> superglue{"  - id: lightglue\n", "  - id: superglue\n"};
  const std::vector<ConfigCase> cases = {
      {"absolute_model_path", kComplete, "model does not exist: /does/not/exist/superpoint.tar.gz"},
      {"one_model", config_with(kLightGlueEntry, ""),
       "model must list two entries: superpoint, then the matcher"},
      {"model_not_a_list", config_with(kModels, "model:\n  path: models/superpoint.tar.gz\n"),
       "model must be a list of mappings, got a mapping"},
      {"matcher_first",
       config_with(kModels, "model:\n" + kLightGlueEntry +
                                "  - id: superpoint\n"
                                "    path: models/superpoint.tar.gz\n"),
       "model[0].id must be superpoint"},
      {"unknown_matcher", config_with("  - id: lightglue\n", "  - id: orb\n"),
       "model[1].id: unknown value 'orb' (expected lightglue, superglue)"},
      {"unknown_source", config_with("  type: rtsp\n", "  type: ftp\n"),
       "input.type: unknown value 'ftp' (expected http, mipi, rtsp, usb)"},
      {"unknown_codec", config_with("  codec: h264\n", "  codec: vp9\n"),
       "input.codec: unknown value 'vp9' (expected h264, h265, mjpeg)"},
      {"empty_matcher_path", config_with("    path: models/lightglue.tar.gz\n", "    path: \"\"\n"),
       "model[1].path must be set"},
      // Every key the example reads is required; the shared reader names the missing one.
      {"missing_frames", config_with("inference:\n  frames: 0\n", ""),
       "is missing inference.frames"},
      {"missing_matcher_path", config_with("    path: models/lightglue.tar.gz\n", ""),
       "is missing model[1].path"},
      {"missing_rtsp_latency", config_with("    latency_ms: 100\n", ""),
       "is missing input.rtsp.latency_ms"},
      // The keys of one matcher or input type are required only when it is selected.
      {"superglue_without_sinkhorn_iterations", config_with({superglue}),
       "is missing app.sinkhorn_iterations"},
      {"http_without_ssl_strict", config_with("  type: rtsp\n", "  type: http\n"),
       "is missing app.ssl_strict"},
      {"threshold_out_of_range",
       config_with("  match_threshold: 0.1\n", "  match_threshold: 1.0\n"),
       "app.match_threshold must be in [0, 1)"},
      {"no_sinkhorn_iterations",
       config_with({superglue,
                    {"  match_threshold: 0.1\n", "  match_threshold: 0.2\n"
                                                 "  sinkhorn_iterations: 0\n"}}),
       "app.sinkhorn_iterations must be > 0"},
      {"missing_rtsp_url",
       config_with("  source: rtsp://127.0.0.1:8554/src1\n", "  source: \"\"\n"),
       "input.source must be set"},
      {"missing_usb_camera",
       config_with({{"  type: rtsp\n", "  type: usb\n"},
                    {"  source: rtsp://127.0.0.1:8554/src1\n", "  source: \"\"\n"}}),
       "input.source must be set"},
      {"missing_mipi_mode", config_with("  type: rtsp\n", "  type: mipi\n"),
       "input.width, input.height and input.fps must be > 0"},
      {"negative_latency", config_with("    latency_ms: 100\n", "    latency_ms: -1\n"),
       "input.rtsp.latency_ms must be >= 0"},
      {"text_latency", config_with("    latency_ms: 100\n", "    latency_ms: soon\n"),
       "input.rtsp.latency_ms must be an integer"},
      {"text_tcp", config_with("    tcp: true\n", "    tcp: maybe\n"),
       "input.rtsp.tcp must be true or false"},
      {"negative_fps", config_with("  fps: 0\n", "  fps: -1\n"), "input.fps must be >= 0"},
      {"negative_frames", config_with("  frames: 0\n", "  frames: -1\n"),
       "inference.frames must be >= 0"},
      // A scalar where a mapping belongs holds none of its keys.
      {"scalar_section", config_with("inference:\n  frames: 0\n", "inference: 5\n"),
       "is missing inference.frames"},
      {"video_port_out_of_range",
       config_with("    video_port_base: 9000\n", "    video_port_base: 70000\n"),
       "output.insight.video_port_base must be in [1, 65535]"},
      {"no_bitrate", config_with("    bitrate_kbps: 8000\n", "    bitrate_kbps: 0\n"),
       "output.insight.bitrate_kbps must be > 0"},
      {"negative_save_every", config_with("  save_every: 0\n", "  save_every: -1\n"),
       "output.save_every must be >= 0"},
  };
  for (const auto& config_case : cases) {
    ok &= expect_config_error(binary, config_case);
  }
  return ok ? 0 : 1;
}
