// E2E test for image-classification-explorer. tests/python/test_e2e.py runs the same cases with
// the Python entrypoint: a folder of test images, where every image gets one stdout line and one
// CSV row per model with the label file's label, and the goldfish, which every model classifies as
// class 1.
#include "sima_examples/image_folder.h"
#include "sima_examples/labels.h"
#include "sima_examples/testing/test_config.h"
#include "sima_examples/testing/test_process.h"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace sima_examples::testing;

namespace {

constexpr const char* kExampleName = "image-classification-explorer";
constexpr int kGoldfishClassId = 1;
// Every shipped model gives the goldfish at least this probability.
constexpr double kMinGoldfishProbability = 0.2;

struct Row {
  std::string image;
  std::string model;
  int class_id = -1;
  std::string label;
  double probability = 0.0;
};

// The shipped model entries, each with its package under the test's models folder.
std::vector<ConfigScalars> shipped_models(const std::string& models_dir) {
  std::vector<ConfigScalars> models;
  for (const auto& entry : example_common_config(kExampleName).mapping_list("model")) {
    models.push_back({{"id", entry.string("id")},
                      {"path", (fs::path(models_dir) / fs::path(entry.string("path")).filename())
                                   .string()},
                      {"labels", entry.string("labels")}});
  }
  return models;
}

// The CSV rows; the labels and the test images hold no comma, so no field is quoted.
std::vector<Row> read_csv(const fs::path& path) {
  std::ifstream in(path);
  std::string line;
  std::getline(in, line); // header
  std::vector<Row> rows;
  while (std::getline(in, line)) {
    std::vector<std::string> fields;
    std::stringstream stream(line);
    for (std::string field; std::getline(stream, field, ',');) {
      fields.push_back(field);
    }
    if (fields.size() != 5) {
      throw std::runtime_error("CSV row without 5 fields: " + line);
    }
    rows.push_back({fields[0], fields[1], std::stoi(fields[2]), fields[3], std::stod(fields[4])});
  }
  return rows;
}

// Runs the example and returns the CSV rows after checking its stdout lists every image once.
// An empty `problem` means the run and its stdout passed.
std::vector<Row> classify(const std::string& binary, const std::vector<ConfigScalars>& models,
                          const std::string& input_dir, const std::string& out_dir,
                          const std::string& label, std::string& problem) {
  const fs::path config_path = fs::path(out_dir).parent_path() / (label + "_config.yaml");
  write_e2e_config(kExampleName, config_path,
                   {{"input.source", input_dir}, {"output.dir", out_dir}}, {}, {{"model", models}});
  const int timeout = env_int_or_default("SIMANEAT_APPS_TEST_TIMEOUT_MS", 180000);
  const auto r = spawn_and_wait(binary, {"--config", config_path.string()}, timeout);
  if (r.exit_code != 0) {
    problem = "exit code " + std::to_string(r.exit_code) + "\nstderr:\n" + r.stderr_text;
    return {};
  }
  const std::regex summary_line(R"(\[\d+/\d+\] (\S+): .* -> (agree|disagree))");
  std::vector<std::string> reported;
  for (std::sregex_iterator it(r.stdout_text.begin(), r.stdout_text.end(), summary_line), end;
       it != end; ++it) {
    reported.push_back((*it)[1].str());
  }
  std::vector<std::string> expected;
  for (const auto& path : sima_examples::image_paths(input_dir)) {
    expected.push_back(path.filename().string());
  }
  if (reported != expected) {
    problem = "expected one summary line per image\nstdout:\n" + r.stdout_text;
    return {};
  }
  return read_csv(fs::path(out_dir) / "classifications.csv");
}

int test_full_pipeline(const std::string& binary, const std::vector<ConfigScalars>& models,
                       const std::string& input_dir) {
  const std::string label = "test_full_pipeline";
  const std::string out_dir = create_test_output_dir(kExampleName, label);
  std::string problem;
  const auto rows = classify(binary, models, input_dir, out_dir, label, problem);
  const auto images = sima_examples::image_paths(input_dir);
  // One row per image and model, models in config order, each label the label file's line for
  // its class ID.
  if (problem.empty() && rows.size() != images.size() * models.size()) {
    problem = "expected " + std::to_string(images.size() * models.size()) + " CSV rows, got " +
              std::to_string(rows.size());
  }
  for (size_t i = 0; problem.empty() && i < rows.size(); ++i) {
    const Row& row = rows[i];
    const ConfigScalars& model = models[i % models.size()];
    const auto labels = sima_examples::load_labels(model.at("labels"));
    if (row.image != images[i / models.size()].string() || row.model != model.at("id")) {
      problem = "row " + std::to_string(i) + " is " + row.image + " " + row.model;
    } else if (row.class_id < 0 || row.class_id >= static_cast<int>(labels.size()) ||
               row.label != labels[static_cast<size_t>(row.class_id)]) {
      problem = row.image + " " + row.model + ": label " + row.label + " is not class " +
                std::to_string(row.class_id) + "'s";
    } else if (row.probability <= 0.0 || row.probability > 1.0) {
      problem = row.image + " " + row.model + ": probability " + std::to_string(row.probability);
    }
  }
  remove_dir(out_dir);
  if (!problem.empty()) {
    std::cerr << "[FAIL] " << label << ": " << problem << "\n";
    return 1;
  }
  std::cout << "[OK] " << label << ": " << images.size() << " images x " << models.size()
            << " models\n";
  return 0;
}

int test_goldfish_is_class_1_for_every_model(const std::string& binary,
                                             const std::vector<ConfigScalars>& models,
                                             const fs::path& goldfish) {
  const std::string label = "test_goldfish_is_class_1_for_every_model";
  const std::string out_dir = create_test_output_dir(kExampleName, label);
  const fs::path input_dir = fs::path(out_dir).parent_path() / "goldfish";
  fs::create_directories(input_dir);
  fs::copy_file(goldfish, input_dir / goldfish.filename());
  std::string problem;
  const auto rows = classify(binary, models, input_dir.string(), out_dir, label, problem);
  // A regression in the crop, the normalization, or the label lookup changes the answer.
  if (problem.empty() && rows.size() != models.size()) {
    problem = "expected one CSV row per model, got " + std::to_string(rows.size());
  }
  for (size_t i = 0; problem.empty() && i < rows.size(); ++i) {
    const Row& row = rows[i];
    if (row.model != models[i].at("id") || row.class_id != kGoldfishClassId ||
        row.label != "goldfish" || row.probability < kMinGoldfishProbability) {
      problem = row.model + ": class " + std::to_string(row.class_id) + " " + row.label + " (" +
                std::to_string(row.probability) + "), expected goldfish (class 1) at " +
                std::to_string(kMinGoldfishProbability) + " or more";
    }
  }
  remove_dir(out_dir);
  if (!problem.empty()) {
    std::cerr << "[FAIL] " << label << ": " << problem << "\n";
    return 1;
  }
  std::cout << "[OK] " << label << ": " << models.size() << " models\n";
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
  const std::string models_dir = fs::absolute(models_dir_raw ? models_dir_raw : "models").string();
  const auto models = shipped_models(models_dir);
  for (const auto& model : models) {
    if (!fs::is_regular_file(model.at("path"))) {
      return skip_or_fail("model not found under SIMANEAT_APPS_TEST_MODELS_DIR: " +
                          model.at("path"));
    }
  }

  const char* input_dir_raw = env_or_null("SIMANEAT_APPS_TEST_INPUT_DIR");
  const std::string input_dir = input_dir_raw ? input_dir_raw : "assets/datasets-test/coco";
  if (!fs::exists(input_dir) || fs::is_empty(input_dir)) {
    env_or_skip("SIMANEAT_APPS_TEST_INPUT_DIR",
                "directory containing test images (defaults to assets/datasets-test/coco)");
    return kSkipCode;
  }
  const char* goldfish_raw = env_or_null("SIMANEAT_APPS_TEST_CLASSIFICATION_IMAGE");
  const fs::path goldfish =
      goldfish_raw ? goldfish_raw : "assets/datasets-test/imagenet/goldfish.jpeg";
  if (!fs::is_regular_file(goldfish)) {
    return skip_or_fail("goldfish test image not found: " + goldfish.string());
  }

  int rc = test_full_pipeline(binary, models, input_dir);
  rc |= test_goldfish_is_class_1_for_every_model(binary, models, goldfish);
  return rc;
}
