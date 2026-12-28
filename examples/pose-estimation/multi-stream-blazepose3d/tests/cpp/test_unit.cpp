// Unit tests for the multi-stream BlazePose 3D example: the shipped config, and the host work
// between the models in utils/pose.h. tests/python/test_unit.py runs the same checks in Python.

#include "../../src/cpp/utils/pose.h"
#include "sima_examples/config.h"
#include "sima_examples/testing/test_checks.h"
#include "sima_examples/testing/test_config.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

using sima_examples::testing::expect_true;

namespace {

const fs::path kCommonDir = "examples/pose-estimation/multi-stream-blazepose3d/src/common";

pose::Person person(float x1, float y1, float x2, float y2, float score = 0.9F) {
  return {x1, y1, x2, y2, score};
}

bool same(const pose::Person& left, const pose::Person& right) {
  return left.x1 == right.x1 && left.y1 == right.y1 && left.x2 == right.x2 && left.y2 == right.y2 &&
         left.score == right.score;
}

// BlazePose outputs whose first landmarks sit at `points` in crop pixels, all visible. The
// heatmaps are too weak to move a landmark. Each last axis ends in the MLA's padding, here NaN.
struct RawOutputs {
  std::vector<float> landmarks = std::vector<float>(200, std::numeric_limits<float>::quiet_NaN());
  std::vector<float> heatmap = std::vector<float>(64 * 64 * 40, -10.0F);
  std::vector<float> world = std::vector<float>(120, std::numeric_limits<float>::quiet_NaN());

  float& heat(std::size_t row, std::size_t column, std::size_t landmark) {
    return heatmap[(row * 64 + column) * 40 + landmark];
  }
};

// The values as the MLA writes them. Those a test compares exactly fit BF16.
std::vector<std::uint16_t> bf16(const std::vector<float>& values) {
  std::vector<std::uint16_t> bits;
  for (const float value : values) {
    bits.push_back(static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(value) >> 16));
  }
  return bits;
}

std::optional<pose::Pose> decode(const RawOutputs& raw, float presence, const pose::Roi& roi,
                                 const pose::Person& box, int index) {
  return pose::decode_pose(bf16(raw.landmarks), bf16(raw.heatmap), bf16(raw.world), presence, roi,
                           box, index);
}

RawOutputs raw_outputs(const std::vector<std::array<float, 2>>& points) {
  RawOutputs raw;
  std::fill_n(raw.landmarks.begin(), 39 * 5, 0.0F);
  std::fill_n(raw.world.begin(), 39 * 3, 0.0F);
  for (std::size_t cell = 0; cell < 64 * 64; ++cell) {
    raw.heatmap[cell * 40 + 39] = std::numeric_limits<float>::quiet_NaN();
  }
  for (std::size_t i = 0; i < 39; ++i) {
    raw.landmarks[i * 5 + 3] = 10.0F; // Visibility and presence logits: confidence about 1.
    raw.landmarks[i * 5 + 4] = 10.0F;
  }
  for (std::size_t i = 0; i < points.size(); ++i) {
    raw.landmarks[i * 5] = points[i][0];
    raw.landmarks[i * 5 + 1] = points[i][1];
    raw.world[i * 3] = points[i][0] / 128.0F;
    raw.world[i * 3 + 1] = points[i][1] / 128.0F;
    raw.world[i * 3 + 2] = 0.5F;
  }
  return raw;
}

// The checks the application leaves to its config: the values it reads are usable.
bool test_shipped_config_loads() {
  const auto config = sima_examples::testing::shipped_config(kCommonDir / "config.yaml");
  const auto sources = config.string_list("input.source");
  bool ok = expect_true(!sources.empty() && sources.size() <= 4, "one to four streams");
  ok &=
      expect_true(config.string("input.codec") == "h264" || config.string("input.codec") == "h265",
                  "input.codec is h264 or h265");
  // The packaged paths reach prebuilt-apps/models/ from the config file.
  std::map<std::string, fs::path> paths;
  for (const auto& entry : config.mapping_list("model")) {
    paths[entry.string("id")] = fs::absolute(kCommonDir / entry.string("path")).lexically_normal();
  }
  const std::map<std::string, fs::path> expected = {
      {"detector", fs::absolute("models/yolo26m/w8a8/yolo26m_w8a8_mpk.tar.gz")},
      {"pose", fs::absolute("models/blazepose_ghum_heavy/w16a16/"
                            "blazepose_ghum_heavy_w16a16_mpk.tar.gz")}};
  ok &= expect_true(paths == expected,
                    "the detector and pose models reach models/ from the config file");
  const int max_detections = config.integer("inference.max_detections");
  ok &= expect_true(max_detections >= 1 && max_detections <= 10,
                    "inference.max_detections is 1 to 10");
  ok &= expect_true(config.number("app.roi_scale") >= 1.0, "app.roi_scale is at least 1");
  for (const std::string key :
       {"inference.min_score", "inference.nms_iou", "app.presence_threshold"}) {
    ok &= expect_true(config.number(key) >= 0.0 && config.number(key) <= 1.0, key + " is 0 to 1");
  }
  ok &= expect_true(config.integer("inference.frames") >= 0, "inference.frames is not negative");
  for (const std::string key :
       {"output.insight.video_port_base", "output.insight.metadata_port_base"}) {
    ok &= expect_true(config.integer(key) >= 1 && config.integer(key) <= 65535, key + " is a port");
  }
  return ok;
}

bool test_people_keeps_the_highest_scoring_persons() {
  const auto box = [](float score, int class_id = 0) {
    simaai::neat::Box found;
    found.x2 = 10.0F;
    found.y2 = 10.0F;
    found.score = score;
    found.class_id = class_id;
    return found;
  };
  const auto found =
      pose::people({box(0.4F), box(0.9F, 1), box(std::nanf("")), box(0.8F), box(0.6F)}, 2);
  return expect_true(found.size() == 2U && found[0].score == 0.8F && found[1].score == 0.6F,
                     "people keeps the two highest-scoring persons");
}

bool test_square_roi_is_the_scaled_longer_side_around_the_center() {
  const auto roi = pose::square_roi(person(100, 50, 140, 150), 1.5);
  return expect_true(roi.x == 45 && roi.y == 25 && roi.side == 150,
                     "square_roi is the scaled longer side around the center");
}

bool test_crop_rgb_resizes_the_roi_and_repeats_the_frame_edge_outside() {
  // A 128x128 frame: white where x < 64, black elsewhere, with neutral chroma.
  cv::Mat y(128, 128, CV_8UC1, cv::Scalar(16));
  y(cv::Rect(0, 0, 64, 128)).setTo(cv::Scalar(235));
  cv::Mat uv(64, 64, CV_8UC2, cv::Scalar(128, 128));
  const simaai::neat::Nv12View frame{128, 128, y.data, 128, uv.data, 128};
  const cv::Mat inside = pose::crop_rgb(frame, {16, 16, 32});
  double low = 0.0;
  double high = 0.0;
  cv::minMaxLoc(inside.reshape(1), &low, &high);
  bool ok = expect_true(inside.rows == pose::kInputSize && inside.cols == pose::kInputSize &&
                            inside.channels() == 3 && low >= 250,
                        "an ROI inside the white half crops white at the BlazePose size");
  // The ROI ends 32 pixels right of the frame, whose right edge is black, and starts 32 pixels
  // left of it in the second crop, whose left edge is white.
  const cv::Mat right = pose::crop_rgb(frame, {96, 16, 64});
  cv::minMaxLoc(right.reshape(1), &low, &high);
  ok &= expect_true(high <= 5, "past the right edge the crop repeats its black pixels");
  const cv::Mat left = pose::crop_rgb(frame, {-32, 16, 64});
  cv::minMaxLoc(left.reshape(1), &low, &high);
  ok &= expect_true(low >= 250, "past the left edge the crop repeats its white pixels");
  // At scale 1 the crop is the frame's pixels: a line at frame column 200 is crop column 100.
  cv::Mat line(256, 512, CV_8UC1, cv::Scalar(16));
  line.col(200).setTo(cv::Scalar(235));
  cv::Mat neutral(128, 256, CV_8UC2, cv::Scalar(128, 128));
  const cv::Mat one_to_one =
      pose::crop_rgb({512, 256, line.data, 512, neutral.data, 512}, {100, 0, 256});
  double line_low = 0.0;
  double beside_high = 0.0;
  double unused = 0.0;
  cv::minMaxLoc(one_to_one.col(100).reshape(1), &line_low, &unused);
  cv::minMaxLoc(one_to_one.col(99).reshape(1), &unused, &beside_high);
  double right_high = 0.0;
  cv::minMaxLoc(one_to_one.col(101).reshape(1), &unused, &right_high);
  return ok & expect_true(line_low >= 250 && beside_high <= 5 && right_high <= 5,
                          "at scale 1 the crop keeps each frame pixel in place");
}

bool test_decode_pose_maps_crop_landmarks_to_the_frame() {
  auto raw = raw_outputs({{0.0F, 0.0F}, {128.0F, 64.0F}, {256.0F, 256.0F}});
  const auto found = decode(raw, 0.95F, {100, 20, 512}, person(0, 0, 1, 1), 2);
  bool ok = expect_true(found && found->index == 2 && found->presence == 0.95F,
                        "decode_pose keeps the index and presence");
  // The 256-pixel crop covers a 512-pixel ROI at (100, 20): crop pixels double.
  ok &= expect_true(found->image[0][0] == 100.0 && found->image[0][1] == 20.0 &&
                        found->image[1][0] == 356.0 && found->image[1][1] == 148.0 &&
                        found->image[2][0] == 612.0 && found->image[2][1] == 532.0,
                    "decode_pose maps crop pixels to frame pixels");
  ok &= expect_true(std::abs(found->image[0][2] - 1.0) < 1e-4, "a visible landmark is confident");
  ok &= expect_true(found->world[1][0] == 1.0 && found->world[1][1] == 0.5 &&
                        found->world[1][2] == 0.5 && found->world[1][3] == found->image[1][2],
                    "decode_pose keeps the world landmarks and their confidence");
  raw.landmarks[7] = std::numeric_limits<float>::quiet_NaN();
  ok &= expect_true(!decode(raw, 0.95F, {0, 0, 256}, person(0, 0, 1, 1), 0),
                    "a non-finite landmark drops the pose");
  return ok;
}

bool test_decode_pose_rejects_an_output_without_the_padding() {
  bool ok = true;
  for (const auto& [output, size] : {std::pair{&RawOutputs::landmarks, std::size_t{39 * 5}},
                                     std::pair{&RawOutputs::heatmap, std::size_t{64 * 64 * 39}},
                                     std::pair{&RawOutputs::world, std::size_t{39 * 3}}}) {
    auto raw = raw_outputs({});
    (raw.*output).resize(size);
    std::string error;
    try {
      decode(raw, 0.95F, {0, 0, 256}, person(0, 0, 1, 1), 0);
    } catch (const std::runtime_error& caught) {
      error = caught.what();
    }
    ok &= expect_true(error.find("unexpected size") != std::string::npos,
                      "decode_pose rejects an output of " + std::to_string(size) + " values");
  }
  return ok;
}

bool test_decode_pose_moves_a_landmark_to_the_center_of_its_heatmap() {
  // 131 / 4 and 91 / 4 put a landmark in heatmap column 32, row 22, and the window reaches 3
  // cells. Landmarks 2 and 6 are off the heatmap, and 3 and 5 in its first and last cell.
  auto raw = raw_outputs({{131.0F, 91.0F},
                          {131.0F, 91.0F},
                          {-4.0F, 91.0F},
                          {0.0F, 0.0F},
                          {131.0F, 91.0F},
                          {255.0F, 255.0F},
                          {256.0F, 91.0F}});
  for (std::size_t row = 0; row < 64; ++row) {
    for (std::size_t column = 0; column < 64; ++column) {
      raw.heat(row, column, 0) = -80.0F;
      for (const std::size_t landmark : {2, 3, 4, 5, 6}) {
        raw.heat(row, column, landmark) = 80.0F;
      }
    }
  }
  // Probabilities kLikely and 1 - kLikely at columns 33 and 35; the cell past the window is
  // ignored.
  constexpr double kLikely = 0.7310585786300049; // The sigmoid of 1.
  raw.heat(22, 33, 0) = 1.0F;
  raw.heat(22, 35, 0) = -1.0F;
  raw.heat(22, 36, 0) = 80.0F;
  raw.heat(20, 30, 1) = -0.1F; // Its best probability is below 0.5.
  raw.heat(20, 30, 4) = std::numeric_limits<float>::quiet_NaN(); // One NaN keeps the landmark.
  // At this ROI, frame pixels are crop pixels.
  const auto found = decode(raw, 0.9F, {0, 0, 256}, person(0, 0, 1, 1), 0);
  const std::vector<std::array<double, 2>> expected = {{(35 - 2 * kLikely) * 4, 22.0 * 4},
                                                       {131.0, 91.0},
                                                       {-4.0, 91.0},
                                                       {1.5 * 4, 1.5 * 4},
                                                       {131.0, 91.0},
                                                       {61.5 * 4, 61.5 * 4},
                                                       {256.0, 91.0}};
  bool ok = expect_true(found.has_value(), "decode_pose finds the pose");
  for (std::size_t i = 0; ok && i < expected.size(); ++i) {
    ok &= expect_true(std::abs(found->image[i][0] - expected[i][0]) < 1e-5 &&
                          std::abs(found->image[i][1] - expected[i][1]) < 1e-5,
                      "landmark " + std::to_string(i) + " is refined as MediaPipe does");
  }
  return ok && expect_true(found->world[0][0] == 131.0 / 128 && found->world[0][1] == 91.0 / 128,
                           "the heatmap moves only the 2D landmarks");
}

bool test_smoother_moves_a_continued_pose_halfway_and_keeps_a_new_one() {
  const auto pose_at = [](double x, const pose::Person& box) {
    pose::Pose found;
    found.person = box;
    found.presence = 0.9F;
    for (std::size_t i = 0; i < pose::kLandmarks; ++i) {
      found.image[i][0] = x;
      found.world[i][0] = x;
    }
    return found;
  };
  pose::PoseSmoother smoother;
  smoother.smooth({pose_at(10.0, person(0, 0, 100, 100))});
  const auto smoothed = smoother.smooth(
      {pose_at(20.0, person(5, 0, 105, 100)), pose_at(40.0, person(500, 0, 600, 100))});
  return expect_true(smoothed[0].image[0][0] == 15.0 && smoothed[0].world[0][0] == 15.0 &&
                         smoothed[1].image[0][0] == 40.0,
                     "a continued pose moves halfway and a new one is kept");
}

bool test_tracker_detects_when_nobody_is_tracked_and_every_period() {
  using Clock = pose::RoiTracker::Clock;
  const Clock::time_point start{};
  pose::RoiTracker tracker;
  bool ok = expect_true(tracker.needs_detection(start), "a new tracker detects");
  tracker.detected({}, start);
  ok &= expect_true(tracker.needs_detection(start + std::chrono::milliseconds(10)),
                    "nobody tracked: detect every frame");
  const Clock::time_point detected = start + std::chrono::seconds(10);
  tracker.detected({person(0, 0, 10, 10)}, detected);
  ok &= expect_true(!tracker.needs_detection(detected + pose::kRedetectPeriod * 9 / 10),
                    "a tracked stream skips detection within the period");
  ok &= expect_true(tracker.needs_detection(detected + pose::kRedetectPeriod * 11 / 10),
                    "a tracked stream detects again after the period");
  tracker.detected({}, start + std::chrono::seconds(11));
  return ok & expect_true(tracker.tracked().size() == 1U &&
                              same(tracker.tracked()[0], person(0, 0, 10, 10)),
                          "a refresh that finds nobody keeps tracking");
}

bool test_tracker_follows_the_landmarks_and_stops_without_a_pose() {
  std::vector<std::array<float, 2>> points;
  for (int i = 0; i < 16; ++i) {
    points.push_back({10.0F, 20.0F});
    points.push_back({50.0F, 90.0F});
  }
  points.push_back({30.0F, 40.0F});
  auto raw = raw_outputs(points);
  const auto low = decode(raw, 0.6F, {0, 0, 256}, person(0, 0, 1, 1), 0);
  for (std::size_t i = 0; i < 33; ++i) {
    raw.landmarks[i * 5] += 1.0F;
    raw.landmarks[i * 5 + 1] += 1.0F;
  }
  const auto high = decode(raw, 0.9F, {0, 0, 256}, person(0, 0, 1, 1), 1);
  pose::RoiTracker tracker;
  tracker.observe({*low, *high}, 1);
  bool ok = expect_true(tracker.tracked().size() == 1U &&
                            same(tracker.tracked()[0], pose::Person{11, 21, 51, 91, 0.9F}),
                        "the tracker follows the most present pose's landmarks");
  tracker.observe({}, 1);
  return ok & expect_true(tracker.tracked().empty() && tracker.needs_detection({}),
                          "a frame without a pose ends tracking");
}

bool test_pose_message_rounds_and_the_world_view_repeats_the_world_landmarks() {
  const auto raw = raw_outputs({{10.25F, 20.5F}, {-0.5F, 1.375F}});
  const auto found =
      decode(raw, 0.98765F, {0, 0, 256}, person(1.5F, 2.4F, 12.2F, 22.6F, 0.91234F), 0);
  const auto data = pose::pose_message({*found}, "stream1");
  const auto& published = data.at("poses").at(0);
  bool ok = expect_true(data.at("stream_id") == "stream1" && data.at("poses").size() == 1U,
                        "pose_message names the stream and holds the pose");
  ok &= expect_true(published.at("id") == "pose_1" && published.at("label") == "person" &&
                        published.at("presence") == 0.988 && published.at("confidence") == 0.912,
                    "pose_message rounds presence and confidence to 3 decimals");
  ok &= expect_true(published.at("bbox") == nlohmann::json({2, 2, 11, 20}),
                    "pose_message rounds the box half away from zero");
  ok &=
      expect_true(published.at("keypoints").at(0) ==
                      nlohmann::json({{"name", "nose"}, {"x", 10}, {"y", 21}, {"confidence", 1.0}}),
                  "pose_message rounds a landmark to whole pixels");
  ok &= expect_true(published.at("keypoints").at(1).at("x") == -1 &&
                        published.at("keypoints").at(1).at("y") == 1,
                    "pose_message rounds a negative half away from zero");
  ok &= expect_true(published.at("world_keypoints").at(0).at("x") == 0.080078,
                    "pose_message rounds a world landmark to 6 decimals");
  const auto view = pose::world_view_message(data);
  return ok & expect_true(
                  view.at("renderer") == "blazepose-3d" && view.at("stream_id") == "stream1" &&
                      view.at("payload").at("poses") ==
                          nlohmann::json::array({{{"id", "pose_1"},
                                                  {"presence", 0.988},
                                                  {"keypoints", published.at("world_keypoints")}}}),
                  "the world view repeats the world landmarks");
}

} // namespace

int main() {
  bool ok = test_shipped_config_loads();
  ok &= test_people_keeps_the_highest_scoring_persons();
  ok &= test_square_roi_is_the_scaled_longer_side_around_the_center();
  ok &= test_crop_rgb_resizes_the_roi_and_repeats_the_frame_edge_outside();
  ok &= test_decode_pose_maps_crop_landmarks_to_the_frame();
  ok &= test_decode_pose_rejects_an_output_without_the_padding();
  ok &= test_decode_pose_moves_a_landmark_to_the_center_of_its_heatmap();
  ok &= test_smoother_moves_a_continued_pose_halfway_and_keeps_a_new_one();
  ok &= test_tracker_detects_when_nobody_is_tracked_and_every_period();
  ok &= test_tracker_follows_the_landmarks_and_stops_without_a_pose();
  ok &= test_pose_message_rounds_and_the_world_view_repeats_the_world_landmarks();
  return ok ? 0 : 1;
}
