// E2E test for face-detector: runs the binary with a real RetinaFace model on a local image
// folder and checks that it exits 0, writes annotated images, and finds a face in each
// packaged image.
#include "sima_examples/testing/test_process.h"
#include "sima_examples/testing/test_config.h"

#include <filesystem>
#include <iostream>
#include <iterator>
#include <regex>
#include <string>

namespace fs = std::filesystem;
using namespace sima_examples::testing;

namespace {

// How many images the run reported at least one face in.
int images_with_faces(const std::string& stdout_text) {
  static const std::regex line(R"(\[\d+/\d+\] [^\n]+: [1-9]\d* detections -> )");
  return static_cast<int>(std::distance(
      std::sregex_iterator(stdout_text.begin(), stdout_text.end(), line), std::sregex_iterator()));
}

} // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "[ERR] usage: " << argv[0] << " <example-binary>\n";
    return 2;
  }
  const std::string binary = argv[1];

  // Resolve model directory (same env var used by Python tests).
  const char* models_dir_raw = env_or_null("SIMANEAT_APPS_TEST_MODELS_DIR");
  // The application reads a relative model.path from the config file's folder.
  const std::string models_dir = fs::absolute(models_dir_raw ? models_dir_raw : "models").string();

  const std::string model_path = configured_model_path("face-detector", models_dir);

  if (model_path.empty() || !fs::exists(model_path)) {
    return skip_or_fail("RetinaFace model (.tar.gz) not found under SIMANEAT_APPS_TEST_MODELS_DIR");
  }

  // Default to the packaged faces. Each of them shows a face the model must find.
  const char* input_dir_raw = env_or_null("SIMANEAT_APPS_TEST_INPUT_DIR");
  const std::string packaged_faces = "assets/datasets/faces";
  const std::string input_dir = input_dir_raw ? input_dir_raw : packaged_faces;

  if (!fs::exists(input_dir) || fs::is_empty(input_dir)) {
    env_or_skip("SIMANEAT_APPS_TEST_INPUT_DIR",
                "directory containing test images (defaults to assets/datasets/faces)");
    return kSkipCode;
  }

  const std::string out_dir = create_test_output_dir("face-detector", "test_full_pipeline");
  if (out_dir.empty()) {
    return 1;
  }
  const fs::path config_path = fs::path(out_dir).parent_path() / "config.yaml";
  write_e2e_config("face-detector", config_path,
                   {{"model.path", model_path},
                    {"input.source", input_dir},
                    {"output.dir", out_dir}});

  int timeout = env_int_or_default("SIMANEAT_APPS_TEST_TIMEOUT_MS", 30000);

  auto r = spawn_and_wait(binary, {"--config", config_path.string()}, timeout);

  if (r.exit_code != 0) {
    std::cerr << "[FAIL] exit code " << r.exit_code << "\n";
    std::cerr << "stderr:\n" << r.stderr_text << "\n";
    remove_dir(out_dir);
    return 1;
  }

  const int output_files = count_output_files(out_dir);
  const std::string output_problem = saved_frames_problem(out_dir, supported_image_count(input_dir));
  if (!output_problem.empty()) {
    std::cerr << "[FAIL] " << output_problem << "\n";
    remove_dir(out_dir);
    return 1;
  }

  // A folder of the user's own may hold images without a face.
  std::error_code error;
  const int expected_faces =
      fs::equivalent(input_dir, packaged_faces, error) ? supported_image_count(input_dir) : 0;
  if (images_with_faces(r.stdout_text) < expected_faces) {
    std::cerr << "[FAIL] found faces in " << images_with_faces(r.stdout_text) << " of "
              << expected_faces << " packaged images\nstdout:\n"
              << r.stdout_text << "\n";
    remove_dir(out_dir);
    return 1;
  }

  remove_dir(out_dir);
  std::cout << "[OK] face-detector pipeline produced " << output_files << " output files\n";
  return 0;
}
