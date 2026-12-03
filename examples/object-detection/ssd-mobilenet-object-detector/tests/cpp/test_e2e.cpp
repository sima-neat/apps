// E2E test: run the binary and check that it saves a usable annotated PNG for every image and
// finds at least one object in each.
#include "sima_examples/testing/test_config.h"
#include "sima_examples/testing/test_process.h"

#include <filesystem>
#include <iostream>
#include <regex>
#include <string>

namespace fs = std::filesystem;
using namespace sima_examples::testing;

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "[ERR] usage: " << argv[0] << " <example-binary>\n";
    return 2;
  }
  const std::string binary = argv[1];

  const char* models_dir_raw = env_or_null("SIMANEAT_APPS_TEST_MODELS_DIR");
  // The application reads a relative model.path from the config file's folder.
  const std::string models_dir = fs::absolute(models_dir_raw ? models_dir_raw : "models").string();

  const std::string model_path = configured_model_path("ssd-mobilenet-object-detector", models_dir);

  if (model_path.empty() || !fs::exists(model_path)) {
    return skip_or_fail(
        "SSD-MobileNetV2 model (.tar.gz) not found under SIMANEAT_APPS_TEST_MODELS_DIR");
  }

  const char* input_dir_raw = env_or_null("SIMANEAT_APPS_TEST_INPUT_DIR");
  const std::string input_dir = input_dir_raw ? input_dir_raw : "assets/datasets-test/coco";

  if (!fs::exists(input_dir) || fs::is_empty(input_dir)) {
    env_or_skip("SIMANEAT_APPS_TEST_INPUT_DIR",
                "directory containing test images (defaults to assets/datasets-test/coco)");
    return kSkipCode;
  }

  const std::string out_dir =
      create_test_output_dir("ssd-mobilenet-object-detector", "test_full_pipeline");
  if (out_dir.empty()) {
    return 1;
  }

  const fs::path run_dir = fs::path(out_dir).parent_path();
  const fs::path config_path = run_dir / "config.yaml";
  write_e2e_config(
      "ssd-mobilenet-object-detector", config_path,
      {{"model.path", model_path}, {"input.source", input_dir}, {"output.dir", out_dir}});
  int timeout = env_int_or_default("SIMANEAT_APPS_TEST_TIMEOUT_MS", 180000);

  auto r = spawn_and_wait(binary, {"--config", config_path.string()}, timeout);

  if (r.exit_code != 0) {
    std::cerr << "[FAIL] exit code " << r.exit_code << "\n";
    std::cerr << "stderr:\n" << r.stderr_text << "\n";
    remove_dir(out_dir);
    return 1;
  }

  const int output_files = count_output_files(out_dir);
  const std::string output_problem =
      saved_frames_problem(out_dir, supported_image_count(input_dir));
  if (!output_problem.empty()) {
    std::cerr << "[FAIL] " << output_problem << "\n";
    remove_dir(out_dir);
    return 1;
  }

  // Every packaged COCO test image shows at least one object above the threshold.
  const std::regex detection_line(R"(\[\d+/\d+\] (\S+) -> \S+ \((\d+) detections\))");
  int reported_images = 0;
  for (std::sregex_iterator it(r.stdout_text.begin(), r.stdout_text.end(), detection_line), end;
       it != end; ++it) {
    ++reported_images;
    if (std::stoi((*it)[2].str()) == 0) {
      std::cerr << "[FAIL] no detections for " << (*it)[1].str() << "\nstdout:\n"
                << r.stdout_text << "\n";
      remove_dir(out_dir);
      return 1;
    }
  }
  if (reported_images != supported_image_count(input_dir)) {
    std::cerr << "[FAIL] expected a detection line per image, got " << reported_images
              << "\nstdout:\n"
              << r.stdout_text << "\n";
    remove_dir(out_dir);
    return 1;
  }

  remove_dir(out_dir);
  std::cout << "[OK] ssd-mobilenet-object-detector produced " << output_files
            << " output files with detections in every image\n";
  return 0;
}
