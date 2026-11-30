// Unit tests for the image classification explorer: the checks the application leaves to its
// config, and its own crop, top-1 class, and report. tests/python/test_unit.py runs the same checks
// in Python.

#include "../../src/cpp/utils/classify.h"
#include "../../src/cpp/utils/preprocess.h"
#include "../../src/cpp/utils/report.h"
#include "sima_examples/config.h"
#include "sima_examples/image_folder.h"
#include "sima_examples/labels.h"
#include "sima_examples/testing/test_checks.h"
#include "sima_examples/testing/test_process.h"

#include <opencv2/core.hpp>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

using classify::Prediction;
using sima_examples::testing::expect_true;

namespace {

bool is_inside(const fs::path& path, const fs::path& folder) {
  const fs::path relative =
      fs::weakly_canonical(path).lexically_relative(fs::weakly_canonical(folder));
  return !relative.empty() && *relative.begin() != "..";
}

// The checks the application leaves to its config: the values it reads are usable.
bool test_shipped_config_names_supported_models_labels_and_folders() {
  const fs::path common_dir = "examples/classification/image-classification-explorer/src/common";
  const auto config = sima_examples::Config::load(common_dir / "config.yaml");
  const auto entries = config.mapping_list("model");
  const std::vector<std::string> expected_ids = {"resnet_50", "resnet_18", "densenet_121",
                                                 "resnext_101_64x4d"};
  bool ok = expect_true(entries.size() == expected_ids.size(), "the config lists four models");
  for (size_t i = 0; i < entries.size() && i < expected_ids.size(); ++i) {
    const std::string model_id = entries[i].string("id");
    ok &= expect_true(model_id == expected_ids[i], "model[" + std::to_string(i) + "] is " +
                                                       expected_ids[i]);
    // Each ID picks the resize filter its model was evaluated with.
    ok &= expect_true(preprocess::kResizeFilters.count(model_id) == 1,
                      model_id + " has a resize filter");
    const fs::path model_path = common_dir / entries[i].string("path");
    ok &= expect_true(model_path.filename() == model_id + "_w16a16_mpk.tar.gz",
                      model_id + " names its w16a16 package");
    // The packaged path reaches prebuilt-apps/models from the config file.
    ok &= expect_true(is_inside(model_path, "models"), model_id + " path is under models/");
    // The models score the 1000 ImageNet classes, IDs 0 to 999.
    const auto labels = sima_examples::load_labels(entries[i].string("labels"));
    ok &= expect_true(labels.size() == 1000U && labels[0] == "tench" && labels[1] == "goldfish",
                      model_id + " labels list the 1000 ImageNet classes");
  }
  // The CSV goes to its own folder under sandbox/, never into the input folder.
  const fs::path input_dir = config.string("input.source");
  const fs::path output_dir = config.string("output.dir");
  ok &= expect_true(!sima_examples::image_paths(input_dir).empty(), "input.source holds images");
  ok &= expect_true(fs::weakly_canonical(input_dir) != fs::weakly_canonical(output_dir),
                    "output.dir is not input.source");
  ok &= expect_true(is_inside(output_dir, "sandbox"), "output.dir is under sandbox/");
  return ok;
}

bool test_resized_size_scales_the_shorter_side_to_256() {
  // 256 * 500 / 300 is 426.67, truncated to 426.
  return expect_true(preprocess::resized_size(500, 300) == cv::Size(426, 256) &&
                         preprocess::resized_size(300, 500) == cv::Size(256, 426) &&
                         preprocess::resized_size(256, 256) == cv::Size(256, 256),
                     "resized_size puts the shorter side at 256 and truncates the longer");
}

bool test_crop_offset_centers_the_window_and_rounds_a_half_pixel_to_even() {
  return expect_true(preprocess::crop_offset(0) == 0 && preprocess::crop_offset(32) == 16 &&
                         preprocess::crop_offset(1) == 0 && preprocess::crop_offset(33) == 16 &&
                         preprocess::crop_offset(35) == 18,
                     "crop_offset centers the window and rounds a half pixel to even");
}

bool test_center_crop_cuts_the_center_and_returns_rgb() {
  // Shorter side already 256, so no resize: blue is x / 2, red is y, green 0.
  cv::Mat bgr(256, 512, CV_8UC3, cv::Scalar(0, 0, 0));
  for (int y = 0; y < bgr.rows; ++y) {
    for (int x = 0; x < bgr.cols; ++x) {
      bgr.at<cv::Vec3b>(y, x) = cv::Vec3b(static_cast<uchar>(x / 2), 0, static_cast<uchar>(y));
    }
  }
  const cv::Mat rgb = preprocess::center_crop(bgr, preprocess::kResizeFilters.at("resnet_50"));
  // The window starts at y 16 and x 144; RGB puts red first.
  return expect_true(rgb.rows == 224 && rgb.cols == 224 && rgb.type() == CV_8UC3 &&
                         rgb.at<cv::Vec3b>(0, 0) == cv::Vec3b(16, 0, 72) &&
                         rgb.at<cv::Vec3b>(223, 223) == cv::Vec3b(239, 0, 183),
                     "center_crop cuts the centered 224 x 224 window as RGB");
}

bool test_center_crop_resizes_any_image_to_224() {
  bool ok = true;
  for (const cv::Size size : {cv::Size(640, 480), cv::Size(50, 100)}) {
    const cv::Mat image(size, CV_8UC3, cv::Scalar(90, 90, 90));
    const cv::Mat rgb = preprocess::center_crop(image, preprocess::kResizeFilters.at("resnet_18"));
    ok &= expect_true(rgb.rows == 224 && rgb.cols == 224 &&
                          cv::countNonZero(rgb.reshape(1) != 90) == 0,
                      "center_crop gives 224 x 224 for a " + std::to_string(size.width) + " x " +
                          std::to_string(size.height) + " image");
  }
  return ok;
}

bool test_center_crop_uses_the_model_filter_only_to_enlarge() {
  cv::Mat noise(600, 800, CV_8UC3);
  cv::RNG(7).fill(noise, cv::RNG::UNIFORM, 0, 256);
  const cv::Mat small = noise(cv::Rect(0, 0, 150, 100)).clone();
  const int bicubic = preprocess::kResizeFilters.at("resnet_50");
  const int bilinear = preprocess::kResizeFilters.at("resnet_18");
  const auto same = [](const cv::Mat& a, const cv::Mat& b) {
    return cv::countNonZero(a.reshape(1) != b.reshape(1)) == 0;
  };
  // Shrinking averages areas whatever the model's filter.
  return expect_true(same(preprocess::center_crop(noise, bicubic),
                          preprocess::center_crop(noise, bilinear)) &&
                         !same(preprocess::center_crop(small, bicubic),
                               preprocess::center_crop(small, bilinear)),
                     "center_crop uses the model's filter only to enlarge");
}

bool test_top_prediction_is_the_highest_score_with_its_softmax_probability() {
  const Prediction prediction =
      classify::top_prediction({0.0F, std::log(3.0F), 0.0F}, {"a", "b", "c"});
  // exp scores 1, 3, 1: softmax 3 / 5.
  return expect_true(prediction.class_id == 1 && prediction.label == "b" &&
                         std::abs(prediction.probability - 0.6) < 1e-6,
                     "top_prediction returns class 1 with probability 0.6");
}

bool test_top_prediction_rejects_scores_the_labels_do_not_match() {
  try {
    (void)classify::top_prediction({0.0F, 0.0F, 0.0F}, {"a", "b"});
  } catch (const std::runtime_error& error) {
    return expect_true(std::string(error.what()).find("scores 3 classes, but its labels file has 2") !=
                           std::string::npos,
                       "top_prediction names both counts");
  }
  return expect_true(false, "top_prediction rejects 3 scores for 2 labels");
}

bool test_agreement_compares_class_ids_not_labels() {
  const Prediction crane_bird{134, "crane", 0.9};
  const Prediction crane_machine{517, "crane", 0.8};
  return expect_true(classify::agreement({crane_bird, Prediction{134, "crane", 0.5}}) &&
                         !classify::agreement({crane_bird, crane_machine}),
                     "agreement compares class IDs, not labels");
}

const report::ModelResults kResults = {
    {"resnet_50", {Prediction{1, "goldfish", 0.9952}, Prediction{281, "tabby", 0.4}}},
    {"resnet_18", {Prediction{1, "goldfish", 0.871}, Prediction{285, "Egyptian cat", 0.35}}},
};
const std::vector<fs::path> kPaths = {"in/fish.jpg", "in/cat.jpg"};

bool test_summary_line_names_each_models_class_and_whether_they_agree() {
  bool ok = expect_true(
      report::summary_line(0, kPaths, kResults) ==
          "[1/2] fish.jpg: resnet_50 goldfish (1.00), resnet_18 goldfish (0.87) -> agree",
      "summary_line reports agreement");
  ok &= expect_true(
      report::summary_line(1, kPaths, kResults) ==
          "[2/2] cat.jpg: resnet_50 tabby (0.40), resnet_18 Egyptian cat (0.35) -> disagree",
      "summary_line reports disagreement");
  return ok;
}

bool test_write_csv_writes_one_row_per_image_and_model() {
  const fs::path dir = sima_examples::testing::create_test_scratch_dir(
      "image-classification-explorer", "test_write_csv");
  const fs::path csv_path = dir / "classifications.csv";
  report::write_csv(csv_path, kPaths, kResults);
  std::ifstream in(csv_path, std::ios::binary);
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  const bool ok = expect_true(text == "image,model,class_id,label,probability\n"
                                      "in/fish.jpg,resnet_50,1,goldfish,0.9952\n"
                                      "in/fish.jpg,resnet_18,1,goldfish,0.8710\n"
                                      "in/cat.jpg,resnet_50,281,tabby,0.4000\n"
                                      "in/cat.jpg,resnet_18,285,Egyptian cat,0.3500\n",
                              "write_csv writes one row per image and model");
  sima_examples::testing::remove_dir(dir.string());
  return ok;
}

} // namespace

int main() {
  bool ok = test_shipped_config_names_supported_models_labels_and_folders();
  ok &= test_resized_size_scales_the_shorter_side_to_256();
  ok &= test_crop_offset_centers_the_window_and_rounds_a_half_pixel_to_even();
  ok &= test_center_crop_cuts_the_center_and_returns_rgb();
  ok &= test_center_crop_resizes_any_image_to_224();
  ok &= test_center_crop_uses_the_model_filter_only_to_enlarge();
  ok &= test_top_prediction_is_the_highest_score_with_its_softmax_probability();
  ok &= test_top_prediction_rejects_scores_the_labels_do_not_match();
  ok &= test_agreement_compares_class_ids_not_labels();
  ok &= test_summary_line_names_each_models_class_and_whether_they_agree();
  ok &= test_write_csv_writes_one_row_per_image_and_model();
  return ok ? 0 : 1;
}
