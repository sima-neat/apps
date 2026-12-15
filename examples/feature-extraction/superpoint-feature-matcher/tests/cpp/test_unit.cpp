// Unit test for superpoint-feature-matcher: CLI handling and the configuration rules the binary
// checks before it loads a model or opens a stream. Each case exits with code 2 and names the key.
#include "sima_examples/testing/test_checks.h"
#include "sima_examples/testing/test_config.h"
#include "sima_examples/testing/test_process.h"

#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

using sima_examples::testing::example_common_config_path;
using sima_examples::testing::expect_contains;
using sima_examples::testing::expect_true;
using sima_examples::testing::remove_dir;
using sima_examples::testing::spawn_and_wait;
using sima_examples::testing::write_scratch_config;

namespace {

constexpr const char* kExampleName = "superpoint-feature-matcher";

// A config the validator accepts, from the model list, the input section, and the caller's
// other sections. The model files do not exist, so a config that passes validation stops at the
// model check. `rest` comes before the output section, so a test can add a key to it at the end.
std::string config_with(const std::string& models, const std::string& input,
                        const std::string& rest = "") {
  return "model:\n" + models + "input:\n" + input + rest +
         "output:\n"
         "  insight:\n"
         "    host: 127.0.0.1\n";
}

const std::string kSuperPoint = "  - id: superpoint\n"
                                "    path: /does/not/exist/superpoint.tar.gz\n";
const std::string kLightGlue = kSuperPoint + "  - id: lightglue\n"
                                             "    path: models/lightglue.tar.gz\n";
const std::string kRtsp = "  type: rtsp\n"
                          "  source: rtsp://127.0.0.1:8554/src1\n";

struct ConfigCase {
  std::string name;
  std::string body;
  std::string message;
};

bool expect_config_error(const std::string& binary, const ConfigCase& config_case) {
  const auto path = write_scratch_config(kExampleName, config_case.name, config_case.body);
  const auto result = spawn_and_wait(binary, {"--config", path.string()}, 20000);
  remove_dir(path.parent_path().string());
  return expect_true(result.exit_code == 2, config_case.name + " exits with code 2") &&
         expect_contains(result.stderr_text, "Error: " + config_case.message,
                         config_case.name + " reports: " + config_case.message);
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
  const auto relative = write_scratch_config(kExampleName, "relative_model_path",
                                             config_with("  - id: superpoint\n"
                                                         "    path: models/superpoint.tar.gz\n"
                                                         "  - id: lightglue\n"
                                                         "    path: models/lightglue.tar.gz\n",
                                                         kRtsp));
  const auto relative_result = spawn_and_wait(binary, {"--config", relative.string()}, 20000);
  remove_dir(relative.parent_path().string());
  ok &= expect_true(relative_result.exit_code == 2, "relative_model_path exits with code 2") &&
        expect_contains(
            relative_result.stderr_text,
            "Error: model does not exist: " +
                (std::filesystem::absolute(relative).parent_path() / "models/superpoint.tar.gz")
                    .string(),
            "a relative model path starts at the config file's folder");

  const std::string superglue = kSuperPoint + "  - id: superglue\n"
                                              "    path: models/superglue.tar.gz\n";
  const std::vector<ConfigCase> cases = {
      {"absolute_model_path", config_with(kLightGlue, kRtsp),
       "model does not exist: /does/not/exist/superpoint.tar.gz"},
      {"one_model", config_with(kSuperPoint, kRtsp),
       "model must list 2 entries: superpoint, then lightglue or superglue"},
      {"model_not_a_list", "model:\n  path: models/superpoint.tar.gz\n",
       "model must be a list of mappings, got a mapping"},
      {"matcher_first",
       config_with("  - id: lightglue\n"
                   "    path: models/lightglue.tar.gz\n"
                   "  - id: superpoint\n"
                   "    path: models/superpoint.tar.gz\n",
                   kRtsp),
       "model[0].id must be superpoint"},
      {"unknown_matcher",
       config_with(kSuperPoint + "  - id: orb\n"
                                 "    path: models/orb.tar.gz\n",
                   kRtsp),
       "model[1].id must be lightglue or superglue"},
      {"unknown_source", config_with(kLightGlue, "  type: ftp\n"),
       "input.type must be rtsp, http, usb or mipi"},
      {"unknown_codec", config_with(kLightGlue, kRtsp + "  codec: vp9\n"),
       "input.codec must be h264, h265 or mjpeg"},
      {"missing_matcher_path", config_with(kSuperPoint + "  - id: superglue\n", kRtsp),
       "model[1].path must be set"},
      {"threshold_out_of_range", config_with(kLightGlue, kRtsp, "app:\n  match_threshold: 1.0\n"),
       "app.match_threshold must be in [0, 1)"},
      {"no_sinkhorn_iterations", config_with(superglue, kRtsp, "app:\n  sinkhorn_iterations: 0\n"),
       "app.sinkhorn_iterations must be > 0"},
      {"missing_rtsp_url", config_with(kLightGlue, "  type: rtsp\n"), "input.source must be set"},
      {"missing_usb_camera", config_with(kLightGlue, "  type: usb\n"), "input.source must be set"},
      {"missing_mipi_mode",
       config_with(kLightGlue, "  type: mipi\n"
                               "  width: 0\n"),
       "input.width, input.height and input.fps must be > 0"},
      {"negative_latency", config_with(kLightGlue, kRtsp + "  rtsp:\n    latency_ms: -1\n"),
       "input.rtsp.latency_ms must be >= 0"},
      {"text_latency", config_with(kLightGlue, kRtsp + "  rtsp:\n    latency_ms: soon\n"),
       "input.rtsp.latency_ms must be an integer"},
      {"text_tcp", config_with(kLightGlue, kRtsp + "  rtsp:\n    tcp: maybe\n"),
       "input.rtsp.tcp must be true or false"},
      {"negative_fps", config_with(kLightGlue, kRtsp + "  fps: -1\n"), "input.fps must be >= 0"},
      {"negative_frames", config_with(kLightGlue, kRtsp, "inference:\n  frames: -1\n"),
       "inference.frames must be >= 0"},
      {"scalar_section", config_with(kLightGlue, kRtsp, "inference: 5\n"),
       "inference must be a mapping"},
      {"video_port_out_of_range", config_with(kLightGlue, kRtsp) + "    video_port_base: 70000\n",
       "output.insight.video_port_base must be in [1, 65535]"},
      {"no_bitrate", config_with(kLightGlue, kRtsp) + "    bitrate_kbps: 0\n",
       "output.insight.bitrate_kbps must be > 0"},
      {"negative_save_every", config_with(kLightGlue, kRtsp) + "  save_every: -1\n",
       "output.save_every must be >= 0"},
  };
  for (const auto& config_case : cases) {
    ok &= expect_config_error(binary, config_case);
  }
  return ok ? 0 : 1;
}
