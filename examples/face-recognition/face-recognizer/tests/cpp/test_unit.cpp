// Copyright 2026 SiMa Technologies, Inc.
// SPDX-License-Identifier: Apache-2.0

// Unit tests of the face recognizer's own logic. tests/python/test_unit.py runs the same cases in
// Python. It also checks the shared support/cpp/sima_examples/letterbox.h, which has no C++ test
// program of its own, with the cases of tests/scripts/test_letterbox.py.

#include "../../src/cpp/utils/recognition.h"
#include "../../src/cpp/utils/scrfd.h"
#include "sima_examples/config.h"
#include "sima_examples/letterbox.h"
#include "sima_examples/testing/test_checks.h"

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include <stdlib.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <functional>
#include <iostream>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

using sima_examples::testing::expect_true;

namespace {

bool near(double actual, double expected, double tolerance = 1e-4) {
  return std::abs(actual - expected) <= tolerance;
}

double sigmoid(double logit) {
  return 1.0 / (1.0 + std::exp(-logit));
}

// The checks the application leaves to its config: the values it reads are usable.
bool test_shipped_config_is_usable() {
  const fs::path common_dir = "examples/face-recognition/face-recognizer/src/common";
  const auto config = sima_examples::Config::load(common_dir / "config.yaml");
  // The packaged paths reach prebuilt-apps/models from the config file.
  bool ok = true;
  std::map<std::string, fs::path> paths;
  for (const auto& entry : config.mapping_list("model")) {
    paths[entry.string("id")] = fs::absolute(common_dir / entry.string("path")).lexically_normal();
  }
  const std::map<std::string, fs::path> expected = {
      {"detector", fs::absolute("models/scrfd_2.5g_bnkps.mla_mpk.tar.gz")},
      {"embedding", fs::absolute("models/w600k_r50.surgery_mpk.tar.gz")}};
  ok &= expect_true(paths == expected,
                    "the detector and embedding models reach models/ from the config file");
  const std::string codec = config.string("input.codec");
  ok &= expect_true(codec == "h264" || codec == "h265", "input.codec is h264 or h265");
  for (const char* key :
       {"input.width", "input.height", "input.fps", "input.rtsp.latency_ms", "inference.frames",
        "output.insight.video_port_base", "output.insight.metadata_port_base"}) {
    ok &= expect_true(config.integer(key) >= 0, std::string(key) + " is not negative");
  }
  // The decode compares logits with log(t / (1 - t)), which needs 0 < t < 1.
  const double min_score = config.number("inference.min_score");
  ok &= expect_true(min_score > 0.0 && min_score < 1.0, "inference.min_score is in (0, 1)");
  // Cosine similarities of unit embeddings lie in [-1, 1].
  for (const char* key : {"app.match_threshold", "app.match_margin"}) {
    ok &= expect_true(config.number(key) >= 0.0 && config.number(key) <= 1.0,
                      std::string(key) + " is in [0, 1]");
  }
  ok &= expect_true(!config.string("app.gallery_dir").empty(), "app.gallery_dir is set");
  ok &= expect_true(!config.string("output.insight.host").empty(), "output.insight.host is set");
  return ok;
}

// SCRFD outputs with every anchor below any score: logits, boxes, landmarks per stride.
std::vector<std::vector<float>> scrfd_outputs() {
  std::vector<std::vector<float>> outputs(9);
  for (std::size_t s = 0; s < 3; ++s) {
    const int side = scrfd::kInputSize / scrfd::kStrides[s];
    const auto anchors = static_cast<std::size_t>(side * side * scrfd::kAnchorsPerCell);
    outputs[s].assign(anchors, -10.0f);
    outputs[3 + s].assign(anchors * 4, 0.0f);
    outputs[6 + s].assign(anchors * 10, 0.0f);
  }
  return outputs;
}

void put_face(std::vector<std::vector<float>>& outputs, std::size_t stride_index, int row,
              int column, int anchor, float logit, const std::vector<float>& sides,
              const std::vector<float>& points) {
  const int cells = scrfd::kInputSize / scrfd::kStrides[stride_index];
  const auto index =
      static_cast<std::size_t>((row * cells + column) * scrfd::kAnchorsPerCell + anchor);
  outputs[stride_index][index] = logit;
  std::copy(sides.begin(), sides.end(), outputs[3 + stride_index].begin() + index * 4);
  std::copy(points.begin(), points.end(), outputs[6 + stride_index].begin() + index * 10);
}

bool test_decode_maps_faces_to_frame_pixels_and_keeps_the_best() {
  auto outputs = scrfd_outputs();
  // Stride 16, cell row 20, column 30: the anchor center is (480, 320) in the model input.
  put_face(outputs, 1, 20, 30, 1, 3.0f, {2, 3, 4, 5}, {1, 1, -1, 1, 0, 0, 1, -1, -1, -1});
  // A weaker detection of the same face at stride 8, removed by NMS.
  put_face(outputs, 0, 40, 60, 0, 2.0f, {4, 6, 8, 10}, std::vector<float>(10, 0.0f));
  // A face below min_score (sigmoid(0) = 0.5).
  put_face(outputs, 2, 5, 5, 0, 0.0f, {1, 1, 1, 1}, std::vector<float>(10, 0.0f));
  // A 1280x720 frame fits the 640x640 input at half size, with 140 rows of bars on top.
  const auto fit = sima_examples::letterbox(1280, 720, scrfd::kInputSize, scrfd::kInputSize);
  bool ok =
      expect_true(fit.width == 640 && fit.height == 360 && fit.pad_left == 0 && fit.pad_top == 140,
                  "1280x720 fits at half size with 140 rows on top");

  const auto faces = scrfd::decode(outputs, fit, 0.6f, 10);

  ok &= expect_true(faces.size() == 1U, "NMS and min_score leave one face");
  if (faces.size() != 1U) {
    return false;
  }
  const auto& face = faces.front();
  ok &= expect_true(near(face.score, sigmoid(3.0)), "the score is the logit's sigmoid");
  // x: (480 -/+ side * 16) / 0.5, y: (320 -/+ side * 16 - 140) / 0.5.
  ok &= expect_true(near(face.x1, 896) && near(face.y1, 264) && near(face.x2, 1088) &&
                        near(face.y2, 520),
                    "the box is in frame pixels");
  ok &= expect_true(near(face.landmarks[0].x, 992) && near(face.landmarks[0].y, 392) &&
                        near(face.landmarks[4].x, 928) && near(face.landmarks[4].y, 328),
                    "the landmarks are in frame pixels");
  ok &= expect_true(face.class_id == -1, "a decoded face names nobody yet");
  return ok;
}

bool test_decode_returns_at_most_max_faces_best_first() {
  auto outputs = scrfd_outputs();
  put_face(outputs, 2, 2, 2, 0, 1.0f, {1, 1, 1, 1}, std::vector<float>(10, 0.0f));
  put_face(outputs, 2, 15, 15, 0, 2.0f, {1, 1, 1, 1}, std::vector<float>(10, 0.0f));
  const auto fit = sima_examples::letterbox(640, 640, scrfd::kInputSize, scrfd::kInputSize);

  const auto faces = scrfd::decode(outputs, fit, 0.6f, 10);
  bool ok = expect_true(faces.size() == 2U && near(faces[0].score, sigmoid(2.0)) &&
                            near(faces[1].score, sigmoid(1.0)),
                        "two faces, best first");
  ok &= expect_true(scrfd::decode(outputs, fit, 0.6f, 1).size() == 1U, "max_faces caps the faces");
  return ok;
}

// The cases of tests/scripts/test_letterbox.py, for the shared letterbox.h.
bool placed(int frame_width, int frame_height, int input_width, int input_height,
            const std::array<int, 4>& expected) {
  const auto fit = sima_examples::letterbox(frame_width, frame_height, input_width, input_height);
  return expect_true(
      std::array<int, 4>{fit.width, fit.height, fit.pad_left, fit.pad_top} == expected,
      std::to_string(frame_width) + "x" + std::to_string(frame_height) + " in " +
          std::to_string(input_width) + "x" + std::to_string(input_height) + " lands at " +
          std::to_string(expected[2]) + ", " + std::to_string(expected[3]) + " as " +
          std::to_string(expected[0]) + "x" + std::to_string(expected[1]));
}

bool test_letterbox_fills_a_square_input_with_the_long_side() {
  bool ok = placed(1920, 1080, 640, 640, {640, 360, 0, 140});
  ok &= placed(1280, 720, 640, 640, {640, 360, 0, 140});
  ok &= placed(640, 640, 640, 640, {640, 640, 0, 0});
  return ok;
}

// 563 * 640 / 1000 is 360.32, so the frame fills 361 rows, with 139 above and 140 below.
bool test_letterbox_rounds_the_other_axis_up_and_the_top_or_left_bar_down() {
  bool ok = placed(1000, 563, 640, 640, {640, 361, 0, 139});
  ok &= placed(563, 1000, 640, 640, {361, 640, 139, 0});
  return ok;
}

// These follow the rule only: a non-square input has not been measured on a DevKit.
bool test_letterbox_fills_a_non_square_input_with_the_axis_of_the_smaller_scale() {
  bool ok = placed(1000, 1000, 800, 600, {600, 600, 100, 0});
  ok &= placed(1920, 1080, 800, 600, {800, 450, 0, 75});
  return ok;
}

bool test_letterbox_scales_map_frame_pixels_to_input_pixels() {
  const auto hd = sima_examples::letterbox(1920, 1080, 640, 640);
  const auto odd = sima_examples::letterbox(1000, 563, 640, 640);
  bool ok = expect_true(near(hd.scale_x, 1.0 / 3.0) && near(hd.scale_y, 1.0 / 3.0),
                        "1920x1080 scales by 1/3 on both axes");
  ok &= expect_true(near(odd.scale_x, 0.64) && near(odd.scale_y, 361.0 / 563.0),
                    "1000x563 scales by 0.64 and 361/563");
  return ok;
}

bool test_letterbox_rejects_a_size_of_0_or_less() {
  bool ok = true;
  for (const auto& sizes : std::vector<std::array<int, 4>>{
           {0, 1080, 640, 640}, {1920, 0, 640, 640}, {1920, 1080, 0, 640}, {1920, 1080, 640, -1}}) {
    bool rejected = false;
    try {
      sima_examples::letterbox(sizes[0], sizes[1], sizes[2], sizes[3]);
    } catch (const std::invalid_argument& error) {
      rejected = std::string(error.what()).find("letterbox needs positive sizes") == 0;
    }
    ok &= expect_true(rejected, "a size of 0 or less throws with the sizes");
  }
  return ok;
}

// A photo goes through the preprocessing the EV74 gives the frames, so a person's photo and the
// same person in the stream give comparable embeddings.
bool test_photo_input_matches_the_graph_preprocessing() {
  const cv::Mat red(100, 200, CV_8UC3, cv::Scalar(255, 0, 0));

  const auto [pixels, fit] = scrfd::photo_input(red);

  bool ok = expect_true(pixels.rows == 640 && pixels.cols == 640 && pixels.type() == CV_32FC3,
                        "the input is 640x640 float32 RGB");
  ok &=
      expect_true(fit.width == 640 && fit.height == 320 && fit.pad_left == 0 && fit.pad_top == 160,
                  "the photo fills 320 rows from row 160");
  // Black bars above and below, and the RGB photo scaled to [0, 1] with its channels kept.
  ok &= expect_true(cv::countNonZero(pixels.rowRange(0, 160).reshape(1)) == 0 &&
                        cv::countNonZero(pixels.rowRange(480, 640).reshape(1)) == 0,
                    "the bars are black");
  const auto center = pixels.at<cv::Vec3f>(320, 320);
  ok &= expect_true(near(center[0], 1.0) && near(center[1], 0.0) && near(center[2], 0.0),
                    "the photo keeps its RGB channels in [0, 1]");
  return ok;
}

bool test_alignment_moves_the_landmarks_onto_the_arcface_template() {
  const double angle = 25.0 * CV_PI / 180.0;
  std::array<cv::Point2f, 5> landmarks{};
  for (std::size_t i = 0; i < landmarks.size(); ++i) {
    const auto& p = recognition::kArcFaceTemplate[i];
    landmarks[i] = cv::Point2f(
        static_cast<float>((p.x * std::cos(angle) - p.y * std::sin(angle)) * 1.7 + 400.0),
        static_cast<float>((p.x * std::sin(angle) + p.y * std::cos(angle)) * 1.7 + 400.0));
  }

  const cv::Mat matrix = recognition::similarity_transform(landmarks);

  bool ok = true;
  for (std::size_t i = 0; i < landmarks.size(); ++i) {
    const double x = matrix.at<double>(0, 0) * landmarks[i].x +
                     matrix.at<double>(0, 1) * landmarks[i].y + matrix.at<double>(0, 2);
    const double y = matrix.at<double>(1, 0) * landmarks[i].x +
                     matrix.at<double>(1, 1) * landmarks[i].y + matrix.at<double>(1, 2);
    ok &= expect_true(near(x, recognition::kArcFaceTemplate[i].x, 1e-3) &&
                          near(y, recognition::kArcFaceTemplate[i].y, 1e-3),
                      "landmark " + std::to_string(i) + " lands on the template");
  }
  const cv::Mat crop =
      recognition::aligned_face(cv::Mat(1000, 1000, CV_8UC3, cv::Scalar::all(255)), landmarks);
  double low = 0.0, high = 0.0;
  cv::minMaxLoc(crop.reshape(1), &low, &high);
  ok &= expect_true(crop.rows == 112 && crop.cols == 112 && crop.type() == CV_32FC3,
                    "the crop is 112x112 float32");
  ok &= expect_true(near(low, 1.0) && near(high, 1.0), "white maps to 1 in [-1, 1]");
  return ok;
}

recognition::Gallery gallery(const std::vector<recognition::Embedding>& rows) {
  recognition::Gallery people;
  for (std::size_t i = 0; i < rows.size(); ++i) {
    people.names.push_back("person" + std::to_string(i));
    people.embeddings.push_back(recognition::unit(rows[i]));
  }
  return people;
}

bool test_match_names_a_person_only_above_the_threshold_and_with_a_margin() {
  const auto people = gallery({{1, 0, 0}, {0, 1, 0}});
  bool ok = expect_true(recognition::match({0.9f, 0.1f, 0.0f}, people, 0.55, 0.12) == 0,
                        "a clear match names person 0");
  ok &= expect_true(recognition::match({0.1f, 0.9f, 0.0f}, people, 0.55, 0.12) == 1,
                    "a clear match names person 1");
  // Below the threshold: similarity 0.45 to person 0.
  ok &= expect_true(recognition::match({0.45f, 0.0f, 0.89f}, people, 0.55, 0.12) == -1,
                    "a match below the threshold names nobody");
  // A near tie: 0.74 and 0.67, less than the margin apart.
  ok &= expect_true(recognition::match({0.74f, 0.67f, 0.0f}, people, 0.55, 0.12) == -1,
                    "a near tie names nobody");
  // One person has no runner-up to tie with.
  ok &= expect_true(recognition::match({1.0f, 0.0f, 0.0f}, gallery({{1, 0, 0}}), 0.55, 0.12) == 0,
                    "a gallery of one names its person");
  return ok;
}

// A new empty folder under the system temp folder, unique to this run.
fs::path empty_dir(const std::string& name) {
  std::string pattern =
      (fs::temp_directory_path() / ("face-recognizer-" + name + "-XXXXXX")).string();
  if (::mkdtemp(pattern.data()) == nullptr) {
    throw std::runtime_error("cannot create a temp folder: " + pattern);
  }
  return pattern;
}

void write_photo(const fs::path& path, int value) {
  fs::create_directories(path.parent_path());
  cv::imwrite(path.string(), cv::Mat(8, 8, CV_8UC3, cv::Scalar::all(value)));
}

bool test_gallery_averages_each_persons_photos_and_skips_photos_without_a_face() {
  const fs::path dir = empty_dir("gallery");
  write_photo(dir / "Ann" / "front.png", 10);
  write_photo(dir / "Ann" / "side.png", 30);
  write_photo(dir / "Bob" / "front.png", 20);
  write_photo(dir / "Bob" / "blank.png", 0);
  write_photo(dir / "Eve" / "blank.png", 0);
  const std::map<int, recognition::Embedding> embeddings = {
      {10, {1.0f, 0.0f}}, {30, {0.0f, 1.0f}}, {20, {3.0f, 4.0f}}};
  const auto embed_photo = [&](const cv::Mat& bgr) -> std::optional<recognition::Embedding> {
    const auto found = embeddings.find(bgr.at<cv::Vec3b>(0, 0)[0]);
    if (found == embeddings.end()) {
      return std::nullopt;
    }
    return found->second;
  };
  const auto people = recognition::load_gallery(dir, embed_photo);

  bool ok = expect_true(people.names == std::vector<std::string>{"Ann", "Bob"},
                        "Ann and Bob are known, Eve has no face");
  ok &= expect_true(near(people.embeddings[0][0], 0.7071068) &&
                        near(people.embeddings[0][1], 0.7071068) &&
                        near(people.embeddings[1][0], 0.6) && near(people.embeddings[1][1], 0.8),
                    "each person is the unit mean of their photos");
  fs::remove_all(dir);
  return ok;
}

bool throws(const std::function<void()>& call) {
  try {
    call();
  } catch (const std::runtime_error&) {
    return true;
  }
  return false;
}

bool test_gallery_without_a_face_stops_the_application() {
  const fs::path dir = empty_dir("no-face");
  write_photo(dir / "Eve" / "blank.png", 0);
  const auto no_face = [](const cv::Mat&) -> std::optional<recognition::Embedding> {
    return std::nullopt;
  };
  bool ok = expect_true(throws([&] { recognition::load_gallery(dir, no_face); }),
                        "a gallery without a face fails");
  ok &= expect_true(throws([&] { recognition::load_gallery(dir / "missing", no_face); }),
                    "a missing gallery folder fails");
  fs::remove_all(dir);
  return ok;
}

} // namespace

int main() {
  bool ok = test_shipped_config_is_usable();
  ok &= test_decode_maps_faces_to_frame_pixels_and_keeps_the_best();
  ok &= test_decode_returns_at_most_max_faces_best_first();
  ok &= test_letterbox_fills_a_square_input_with_the_long_side();
  ok &= test_letterbox_rounds_the_other_axis_up_and_the_top_or_left_bar_down();
  ok &= test_letterbox_fills_a_non_square_input_with_the_axis_of_the_smaller_scale();
  ok &= test_letterbox_scales_map_frame_pixels_to_input_pixels();
  ok &= test_letterbox_rejects_a_size_of_0_or_less();
  ok &= test_photo_input_matches_the_graph_preprocessing();
  ok &= test_alignment_moves_the_landmarks_onto_the_arcface_template();
  ok &= test_match_names_a_person_only_above_the_threshold_and_with_a_margin();
  ok &= test_gallery_averages_each_persons_photos_and_skips_photos_without_a_face();
  ok &= test_gallery_without_a_face_stops_the_application();
  return ok ? 0 : 1;
}
