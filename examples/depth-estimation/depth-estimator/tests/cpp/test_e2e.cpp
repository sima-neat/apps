// E2E test for depth-estimator. tests/python/test_e2e.py runs the same cases with the Python
// entrypoint: a folder of test images, where every image gets one stdout line and one PNG with
// the image, depth, and confidence panels. The case runs once per model its scope selects: the
// 280 x 504 package, and the 378 x 504 package too when SIMANEAT_APPS_TEST_MODEL_VARIANTS=1.
#include "sima_examples/image_folder.h"
#include "sima_examples/testing/source_cases.h"
#include "sima_examples/testing/test_config.h"
#include "sima_examples/testing/test_process.h"

#include <opencv2/imgcodecs.hpp>

#include <filesystem>
#include <iostream>
#include <map>
#include <regex>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;
using namespace sima_examples::testing;

namespace {

constexpr const char* kExampleName = "depth-estimator";

// Each supported package and its depth map's height and width.
const std::map<std::string, std::pair<int, int>> kDepthMapSizes = {
    {"depth_anything_3_small_1view_280x504_w8a16_mpk.tar.gz", {280, 504}},
    {"depth_anything_3_small_1view_378x504_w8a16_mpk.tar.gz", {378, 504}},
};

int test_full_pipeline(const std::string& binary, const std::string& model_path,
                       const std::string& input_dir, const std::string& label) {
  const auto size = kDepthMapSizes.find(fs::path(model_path).filename().string());
  if (size == kDepthMapSizes.end()) {
    std::cerr << "[FAIL] " << label << ": no depth map size for " << model_path << "\n";
    return 1;
  }
  const auto [height, width] = size->second;

  const std::string out_dir = create_test_output_dir(kExampleName, label);
  const fs::path config_path = fs::path(out_dir).parent_path() / (label + "_config.yaml");
  write_e2e_config(kExampleName, config_path,
                   {{"model.path", model_path}, {"input.source", input_dir}, {"output.dir", out_dir}});
  const int timeout = env_int_or_default("SIMANEAT_APPS_TEST_TIMEOUT_MS", 180000);
  const auto r = spawn_and_wait(binary, {"--config", config_path.string()}, timeout);

  std::string problem;
  const auto images = sima_examples::image_paths(input_dir);
  if (r.exit_code != 0) {
    problem = "exit code " + std::to_string(r.exit_code) + "\nstderr:\n" + r.stderr_text;
  }
  if (problem.empty()) {
    const std::regex summary_line(R"(\[\d+/\d+\] (\S+) -> \S+\.png)");
    std::vector<std::string> reported;
    for (std::sregex_iterator it(r.stdout_text.begin(), r.stdout_text.end(), summary_line), end;
         it != end; ++it) {
      reported.push_back((*it)[1].str());
    }
    std::vector<std::string> expected;
    for (const auto& image : images) {
      expected.push_back(image.filename().string());
    }
    if (reported != expected) {
      problem = "expected one summary line per image\nstdout:\n" + r.stdout_text;
    }
  }
  if (problem.empty()) {
    problem = saved_frames_problem(out_dir, static_cast<int>(images.size()));
  }
  // Image, depth, and confidence, each the size of the model's depth map.
  for (size_t i = 0; problem.empty() && i < images.size(); ++i) {
    const fs::path view_path = fs::path(out_dir) / (images[i].stem().string() + ".png");
    const cv::Mat view = cv::imread(view_path.string());
    if (view.rows != height || view.cols != 3 * width || view.channels() != 3) {
      problem = view_path.string() + " is " + std::to_string(view.cols) + " x " +
                std::to_string(view.rows) + ", expected " + std::to_string(3 * width) + " x " +
                std::to_string(height);
    }
  }
  remove_dir(out_dir);
  if (!problem.empty()) {
    std::cerr << "[FAIL] " << label << ": " << problem << "\n";
    return 1;
  }
  std::cout << "[OK] " << label << ": " << images.size() << " images\n";
  return 0;
}

} // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "[ERR] usage: " << argv[0] << " <example-binary>\n";
    return 2;
  }
  const std::string binary = argv[1];

  const char* models_dir_raw = env_or_null("SIMANEAT_APPS_TEST_MODELS_DIR");
  // The application reads a relative model.path from the config file's folder.
  const std::string models_dir = fs::absolute(models_dir_raw ? models_dir_raw : "models").string();

  int rc = 0;
  const std::vector<std::string> model_paths =
      available_model_paths(configured_model_paths(kExampleName, models_dir), rc);
  if (model_paths.empty()) {
    return skip_or_fail("depth model (.tar.gz) not found under SIMANEAT_APPS_TEST_MODELS_DIR");
  }

  const char* input_dir_raw = env_or_null("SIMANEAT_APPS_TEST_INPUT_DIR");
  const std::string input_dir = input_dir_raw ? input_dir_raw : "assets/datasets-test/coco";
  if (!fs::exists(input_dir) || fs::is_empty(input_dir)) {
    env_or_skip("SIMANEAT_APPS_TEST_INPUT_DIR",
                "directory containing test images (defaults to assets/datasets-test/coco)");
    return kSkipCode;
  }

  for (const std::string& model_path : model_paths) {
    const std::string label =
        model_case_label("test_full_pipeline", model_path, model_paths.size());
    rc |= test_full_pipeline(binary, model_path, input_dir, label);
  }
  return rc;
}
