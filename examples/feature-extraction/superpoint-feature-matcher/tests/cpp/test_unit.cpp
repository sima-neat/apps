// Unit tests: the shipped config, LightGlue's encoding and matches, and the composed frame. They
// call only utils/, which uses no Neat API.

#include "../../src/cpp/utils/lightglue.h"
#include "../../src/cpp/utils/nv12_compose.h"
#include "sima_examples/config.h"
#include "sima_examples/testing/test_checks.h"
#include "sima_examples/testing/test_config.h"

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

using sima_examples::testing::expect_true;

namespace {

// positional_encoder.projector.weight in the lightglue_sima recipe of sima-neat/models,
// models/lightglue_sima/scripts/calibration.py. Copied, because neither bundle ships that file.
// clang-format off
const std::vector<std::vector<double>> kRecipeProjection{
    {0.08318950235843658, 0.6774044632911682},
    {0.2920153737068176, -1.3349378108978271},
    {-0.17980918288230896, 0.3783778250217438},
    {-1.7823086977005005, 0.07210353016853333},
    {4.744513988494873, 0.04180072993040085},
    {-0.6157473921775818, -0.5543196201324463},
    {0.5716578364372253, -0.7401420474052429},
    {0.9733695387840271, 0.8295098543167114},
    {-0.2004658728837967, 0.27083060145378113},
    {1.287962794303894, -1.4621189832687378},
    {-0.19961653649806976, 2.511103630065918},
    {-1.2951748371124268, -1.531430959701538},
    {-0.019307244569063187, -0.262973815202713},
    {-0.5902109146118164, -3.9794089794158936},
    {0.4916444718837738, -0.07793774455785751},
    {-2.10978627204895, -1.044113278388977},
    {-0.7042346000671387, 1.3306858539581299},
    {0.2637191712856293, -0.06063549965620041},
    {0.08325491845607758, -0.4559934139251709},
    {-1.1780943870544434, -1.8275517225265503},
    {-0.24958890676498413, -0.008069454692304134},
    {-2.4558589458465576, 3.657297372817993},
    {-1.3794723749160767, 0.7489506602287292},
    {0.3159292936325073, -1.082567572593689},
    {-1.5829063653945923, -0.0016104200622066855},
    {0.510277271270752, 2.450988292694092},
    {-1.1056272983551025, 0.18773646652698517},
    {0.26688459515571594, -0.5642189383506775},
    {-0.6180219054222107, 0.06329232454299927},
    {-0.3679959177970886, 1.752336859703064},
    {0.5551366806030273, 1.0927859544754028},
    {0.462662011384964, 0.6437541842460632},
};
// clang-format on

bool same(const cv::Mat& actual, const cv::Mat& expected) {
  return actual.size() == expected.size() && actual.type() == expected.type() &&
         cv::norm(actual, expected, cv::NORM_INF) == 0.0;
}

// The checks the application leaves to its config: the values it reads are usable.
bool test_shipped_config_names_the_models_and_usable_values() {
  const fs::path common_dir = "examples/feature-extraction/superpoint-feature-matcher/src/common";
  const auto config = sima_examples::testing::shipped_config(common_dir / "config.yaml");
  const auto models = config.mapping_list("model");
  bool ok = expect_true(models.size() == 2U && models[0].string("id") == "superpoint_open" &&
                            models[1].string("id") == "lightglue_sima",
                        "the models are superpoint_open, then lightglue_sima");
  // The packaged paths reach prebuilt-apps/models/ from the config file.
  for (const auto& model : models) {
    const std::string name = model.string("id");
    ok &= expect_true(
        fs::absolute(common_dir / model.string("path")).lexically_normal() ==
            fs::absolute(fs::path("models") / name / "w8a8" / (name + "_w8a8_mpk.tar.gz")),
        "the path of " + name + " reaches models/" + name + "/w8a8/");
  }
  ok &= expect_true(config.string("input.type") == "rtsp" && config.string("input.codec") == "h264",
                    "the shipped input is H.264 over RTSP");
  ok &= expect_true(config.string("input.source").rfind("rtsp://", 0) == 0 &&
                        config.boolean("input.rtsp.tcp"),
                    "input.source is an RTSP URL, received over TCP");
  for (const std::string key : {"input.width", "input.height", "input.fps", "input.rtsp.latency_ms",
                                "inference.frames", "output.save_every"}) {
    ok &= expect_true(config.integer(key) >= 0, key + " is not negative");
  }
  ok &= expect_true(config.string("output.dir").empty(), "the shipped config saves no frames");
  // Core sends to 127.0.0.1 when the host is empty.
  ok &= expect_true(!config.string("output.insight.host").empty(), "the Insight host is set");
  const int port = config.integer("output.insight.video_port_base");
  ok &= expect_true(port >= 1 && port <= 65535, "output.insight.video_port_base is a port");
  ok &= expect_true(config.integer("output.insight.bitrate_kbps") > 0, "the bitrate is positive");
  const double threshold = config.number("app.match_threshold");
  ok &= expect_true(threshold >= 0.0 && threshold < 1.0, "app.match_threshold is in [0, 1)");
  return ok;
}

bool test_projection_is_the_lightglue_sima_recipes() {
  bool same_values = matcher::kLightGlueProjection.size() == 32U && kRecipeProjection.size() == 32U;
  for (std::size_t row = 0; same_values && row < kRecipeProjection.size(); ++row) {
    same_values = std::equal(matcher::kLightGlueProjection[row].begin(),
                             matcher::kLightGlueProjection[row].end(),
                             kRecipeProjection[row].begin(), kRecipeProjection[row].end());
  }
  return expect_true(same_values, "the projection is the lightglue_sima recipe's, 32x2");
}

bool test_lightglue_encoding_repeats_each_phases_cosine_then_sine() {
  const cv::Mat keypoints = (cv::Mat_<float>(3, 2) << 320, 240, 640, 240, 320, 80);
  const cv::Mat encoding = matcher::lightglue_encoding(keypoints);
  bool ok = expect_true(encoding.rows == 3 && encoding.cols == 128 && encoding.type() == CV_32F,
                        "the encoding is CV_32F [3, 128]");
  // The image center has phase 0, (640, 240) normalizes to (1, 0), and (320, 80) to (0, -0.5).
  double largest_error = 0.0;
  for (int j = 0; ok && j < 64; ++j) {
    const std::vector<double>& weights = kRecipeProjection[static_cast<std::size_t>(j / 2)];
    const std::array<double, 3> phases{0.0, weights[0], -0.5 * weights[1]};
    for (int row = 0; row < 3; ++row) {
      const double phase = phases[static_cast<std::size_t>(row)];
      largest_error =
          std::max({largest_error, std::abs(encoding.at<float>(row, j) - std::cos(phase)),
                    std::abs(encoding.at<float>(row, 64 + j) - std::sin(phase))});
    }
  }
  return ok && expect_true(largest_error <= 1e-6,
                           "the encoding repeats each phase's cosine, then each phase's sine");
}

bool test_mutual_matches_keep_mutual_best_pairs_above_the_threshold() {
  const cv::Mat scores = (cv::Mat_<float>(3, 3) << 0.05F, 0.9F, 0.0F, // Mutual with live 1.
                          0.3F, 0.6F, 0.0F,   // Its best, live 1, prefers reference 0.
                          0.0F, 0.0F, 0.08F); // Mutual, but below the threshold.
  const auto matches = matcher::mutual_matches(scores, 0.1F);
  return expect_true(matches.reference == std::vector<int>{0} &&
                         matches.live == std::vector<int>{1} &&
                         matches.scores == std::vector<float>{0.9F},
                     "mutual_matches keeps mutual best pairs above the threshold");
}

bool test_mutual_matches_drop_a_score_equal_to_the_threshold() {
  const cv::Mat scores(1, 1, CV_32F, cv::Scalar(0.5));
  return expect_true(matcher::mutual_matches(scores, 0.5F).scores.empty(),
                     "mutual_matches drops a score equal to the threshold");
}

bool test_lightglue_matches_read_rows_as_the_reference_and_columns_as_the_live_frame() {
  std::vector<float> assignment(512 * 512, 0.0F);
  assignment[3 * 512 + 500] = 0.75F;
  assignment[511 * 512 + 7] = 0.25F;
  const auto matches = matcher::lightglue_matches(assignment, 0.1F);
  return expect_true(matches.reference == std::vector<int>{3, 511} &&
                         matches.live == std::vector<int>{500, 7} &&
                         matches.scores == std::vector<float>{0.75F, 0.25F},
                     "lightglue_matches reads rows as the reference, columns as the live frame");
}

template <typename Call>
bool expect_error(Call call, const std::string& text, const std::string& message) {
  try {
    call();
  } catch (const std::runtime_error& error) {
    return sima_examples::testing::expect_contains(error.what(), text, message);
  }
  return expect_true(false, message + ": no error");
}

bool test_lightglue_matches_reject_an_output_of_another_size() {
  return expect_error([] { matcher::lightglue_matches(std::vector<float>(513 * 513), 0.1F); },
                      "returned 263169 scores, expected 262144",
                      "lightglue_matches rejects an output of another size");
}

bool test_match_lines_scale_model_pixels_and_draw_the_weakest_first() {
  const matcher::Features reference{(cv::Mat_<float>(2, 2) << 10, 20, 100, 200), {}};
  const matcher::Features live{(cv::Mat_<float>(2, 2) << 30, 40, 300, 400), {}};
  const matcher::Matches matches{{0, 1}, {1, 0}, {0.9F, 0.3F}};
  const auto lines = matcher::match_lines(matches, reference, live, {2.0F, 1.5F}, 1280);
  const std::vector<cv::Vec4i> expected{{200, 300, 1280 + 60, 60}, {20, 30, 1280 + 600, 600}};
  return expect_true(lines.endpoints == expected && lines.scores == std::vector<float>{0.3F, 0.9F},
                     "match_lines scales model pixels and puts the weakest match first");
}

bool test_inlier_ratio_counts_the_matches_that_follow_one_camera_motion() {
  cv::RNG rng(0);
  std::vector<cv::Vec4i> lines;
  // 80 scene points seen by two cameras half a unit apart, and 20 matches to random points.
  for (int i = 0; i < 100; ++i) {
    const double x = rng.uniform(-2.0, 2.0);
    const double y = rng.uniform(-2.0, 2.0);
    const double z = rng.uniform(4.0, 8.0);
    const int row = cvRound(600 * y / z + 360);
    lines.emplace_back(cvRound(600 * x / z + 640), row,
                       i < 80 ? cvRound(600 * (x - 0.5) / z + 640) : rng.uniform(0, 1280),
                       i < 80 ? row : rng.uniform(0, 720));
  }
  const double ratio = matcher::inlier_ratio(lines);
  // A random point can lie on its epipolar line by chance.
  bool ok =
      expect_true(ratio >= 0.75 && ratio <= 0.9,
                  "inlier_ratio counts the matches of one camera motion: " + std::to_string(ratio));
  // A fundamental matrix needs eight matches.
  lines.resize(7);
  ok &= expect_true(matcher::inlier_ratio(lines) == 0.0, "seven matches have no inlier ratio");
  return ok;
}

bool test_encoder_level_fits_frame_size_rate_and_bitrate() {
  struct LevelCase {
    int width;
    int height;
    int fps;
    int bitrate_kbps;
    std::string level;
  };
  const std::vector<LevelCase> cases{
      {2560, 720, 30, 8000, "4.0"},  {2560, 720, 30, 30000, "4.1"}, {2560, 720, 60, 8000, "4.2"},
      {3840, 1080, 30, 8000, "5.0"}, {3840, 1080, 60, 8000, "5.1"}, {3840, 1080, 120, 8000, "5.2"},
  };
  bool ok = true;
  for (const auto& test : cases) {
    const auto level = matcher::encoder_level(test.width, test.height, test.fps, test.bitrate_kbps);
    ok &= expect_true(level == test.level, "encoder_level picks " + test.level + ": " + level);
  }
  return ok;
}

bool test_encoder_level_rejects_output_beyond_level_5_2() {
  return expect_error([] { matcher::encoder_level(3840, 2160, 120, 8000); },
                      "3840x2160 at 120 fps and 8000 kbit/s exceeds H.264",
                      "encoder_level rejects output beyond level 5.2");
}

// A [rows, 8] matrix that counts up from `first`.
cv::Mat counting_rows(int rows, int first) {
  cv::Mat values(rows, 8, CV_8UC1);
  for (int i = 0; i < rows * 8; ++i) {
    values.at<std::uint8_t>(i / 8, i % 8) = static_cast<std::uint8_t>(first + i);
  }
  return values;
}

// Appends the rows as a plane of `storage_rows` rows of `stride` bytes; 255 marks the padding.
void append_padded_plane(std::vector<std::uint8_t>& payload, const cv::Mat& rows, int stride,
                         int storage_rows) {
  cv::Mat plane(storage_rows, stride, CV_8UC1, cv::Scalar(255));
  rows.copyTo(plane(cv::Rect(0, 0, rows.cols, rows.rows)));
  payload.insert(payload.end(), plane.datastart, plane.dataend);
}

bool test_nv12_from_planes_skips_the_decoders_padding() {
  const cv::Mat luma = counting_rows(4, 0);
  const cv::Mat chroma = counting_rows(2, 100);
  // 16 header bytes, rows padded to 12 bytes (chroma: 10), and the luma plane to 6 rows.
  std::vector<std::uint8_t> payload(16, 0);
  append_padded_plane(payload, luma, 12, 6);
  append_padded_plane(payload, chroma, 10, 3);
  const cv::Mat nv12 = matcher::nv12_from_planes(payload.data(), payload.size(), 8, 4, 16, 12,
                                                 16 + 72, 10, /*nv16=*/false);
  cv::Mat expected;
  cv::vconcat(luma, chroma, expected);
  bool ok = expect_true(same(nv12, expected), "nv12_from_planes skips the decoder's padding");
  ok &= expect_true(matcher::nv12_height(nv12) == 4 && same(matcher::luma_plane(nv12), luma),
                    "luma_plane is the frame's Y rows");
  return ok;
}

bool test_nv12_from_planes_keeps_every_other_nv16_chroma_row() {
  const cv::Mat luma = counting_rows(4, 0);
  const cv::Mat chroma = counting_rows(4, 100);
  std::vector<std::uint8_t> payload;
  append_padded_plane(payload, luma, 12, 6);
  append_padded_plane(payload, chroma, 10, 4);
  const cv::Mat nv12 =
      matcher::nv12_from_planes(payload.data(), payload.size(), 8, 4, 0, 12, 72, 10, /*nv16=*/true);
  cv::Mat expected;
  cv::vconcat(std::vector<cv::Mat>{luma, chroma.row(0), chroma.row(2)}, expected);
  return expect_true(same(nv12, expected), "nv12_from_planes keeps every other NV16 chroma row");
}

// Python's buffer view checks this bound itself.
bool test_nv12_from_planes_rejects_a_payload_smaller_than_its_planes() {
  const std::vector<std::uint8_t> payload(8 * 6 - 1);
  return expect_error(
      [&] { matcher::nv12_from_planes(payload.data(), payload.size(), 8, 4, 0, 8, 32, 8, false); },
      "decoded frame smaller than its planes",
      "nv12_from_planes rejects a payload smaller than its planes");
}

bool test_pad_nv12_for_encoder_pads_the_pitch_to_64_and_the_rows_to_8() {
  // A 100x54 frame: luma 90, chroma 160.
  cv::Mat nv12(81, 100, CV_8UC1, cv::Scalar(160));
  nv12.rowRange(0, 54).setTo(90);
  const auto padded = matcher::pad_nv12_for_encoder(nv12);
  // The luma plane has 56 rows, so the 27 chroma rows start at row 56.
  cv::Mat expected = cv::Mat::zeros(84, 128, CV_8UC1);
  expected(cv::Rect(0, 0, 100, 54)).setTo(90);
  expected(cv::Rect(0, 56, 100, 27)).setTo(160);
  bool ok = expect_true(padded.pitch == 128 && padded.rows == 56 && same(padded.nv12, expected),
                        "pad_nv12_for_encoder pads the pitch to 64 bytes and the rows to 8");
  // 160 and 60 are already multiples of 32 and 4.
  const auto wider = matcher::pad_nv12_for_encoder(cv::Mat(90, 160, CV_8UC1, cv::Scalar(90)));
  ok &=
      expect_true(wider.pitch == 192 && wider.rows == 64 && wider.nv12.size() == cv::Size(192, 96),
                  "pad_nv12_for_encoder pads a 160x60 frame to 192x64");
  return ok;
}

bool test_pad_nv12_for_encoder_keeps_an_aligned_frame() {
  const cv::Mat nv12(84, 128, CV_8UC1, cv::Scalar(90));
  const auto padded = matcher::pad_nv12_for_encoder(nv12);
  return expect_true(padded.pitch == 128 && padded.rows == 56 && padded.nv12.data == nv12.data,
                     "pad_nv12_for_encoder keeps an aligned frame without a copy");
}

bool test_color_steps_run_from_red_at_the_threshold_to_green() {
  bool ok = expect_true(matcher::color_steps({0.1F, 1.0F, 0.0F, 0.56F}, 0.1F) ==
                            std::vector<int>{0, 15, 0, 8},
                        "color_steps runs from the threshold to 1");
  // BGR.
  const std::vector<std::pair<std::size_t, cv::Scalar>> colors{
      {0, {0, 0, 255}}, {5, {0, 85, 170}}, {15, {0, 255, 0}}};
  for (const auto& [step, bgr] : colors) {
    const auto expected = matcher::nv12_color(bgr);
    const auto& color = matcher::step_colors()[step];
    ok &= expect_true(color.y == expected.y && color.uv == expected.uv,
                      "color step " + std::to_string(step) + " lies between red and green");
  }
  return ok;
}

// A 160x120 frame of one gray level.
cv::Mat gray_nv12(int value) {
  cv::Mat nv12(180, 160, CV_8UC1, cv::Scalar(128));
  nv12.rowRange(0, 120).setTo(value);
  return nv12;
}

// Whether the pixel at (x, y) of a composed frame has the BGR color, within `tolerance`.
bool has_color(const cv::Mat& canvas, int x, int y, const cv::Vec3b& color, int tolerance) {
  cv::Mat bgr;
  cv::cvtColor(canvas, bgr, cv::COLOR_YUV2BGR_NV12);
  return cv::norm(bgr.at<cv::Vec3b>(y, x), color, cv::NORM_INF) <= tolerance;
}

bool test_compose_frame_puts_the_reference_left_and_the_live_frame_right() {
  const cv::Mat canvas = matcher::compose_frame(gray_nv12(50), gray_nv12(200), {}, {}, "");
  bool ok = expect_true(canvas.rows == 180 && canvas.cols == 320,
                        "the composed frame is twice as wide as the stream");
  // Rows 40 to 90 hold no label.
  ok = ok &&
       expect_true(
           same(canvas(cv::Rect(0, 40, 160, 50)), cv::Mat(50, 160, CV_8UC1, cv::Scalar(50))) &&
               same(canvas(cv::Rect(160, 40, 160, 50)), cv::Mat(50, 160, CV_8UC1, cv::Scalar(200))),
           "the reference is on the left and the live frame on the right");
  return ok;
}

bool test_compose_frame_draws_each_line_in_its_step_color() {
  const matcher::MatchLines lines{{{10, 50, 170, 50}, {10, 80, 170, 80}}, {0.1F, 1.0F}};
  const cv::Mat canvas = matcher::compose_frame(gray_nv12(128), gray_nv12(128), lines, {0, 15}, "");
  bool ok = true;
  for (const int row : {50, 51}) {
    ok &= has_color(canvas, 100, row, {0, 0, 255}, 6);
  }
  for (const int row : {80, 81}) {
    ok &= has_color(canvas, 100, row, {0, 255, 0}, 6);
  }
  ok &= canvas.at<std::uint8_t>(49, 100) == matcher::nv12_color({0, 0, 255}).y;
  return expect_true(ok, "compose_frame draws each line in its step's color");
}

bool test_compose_frame_marks_both_ends_of_each_line_with_a_dot() {
  const matcher::MatchLines lines{{{40, 60, 200, 60}}, {1.0F}};
  const cv::Mat canvas = matcher::compose_frame(gray_nv12(16), gray_nv12(16), lines, {15}, "");
  const auto green = matcher::nv12_color({0, 255, 0}).y;
  // Two pixels above the line, only the dots have its color.
  std::vector<int> colored;
  for (int x = 0; x < canvas.cols; ++x) {
    if (canvas.at<std::uint8_t>(58, x) == green) {
      colored.push_back(x);
    }
  }
  return expect_true(
      colored == std::vector<int>{37, 38, 39, 40, 41, 42, 43, 197, 198, 199, 200, 201, 202, 203},
      "compose_frame marks both ends of a line with a dot");
}

bool test_compose_frame_labels_the_live_frame_with_the_status() {
  const cv::Mat frame = gray_nv12(200);
  const cv::Mat without = matcher::compose_frame(frame, frame, {}, {}, "");
  const cv::Mat labeled = matcher::compose_frame(frame, frame, {}, {}, "LightGlue: 200 matches");
  const cv::Mat changed = matcher::luma_plane(without) != matcher::luma_plane(labeled);
  return expect_true(cv::countNonZero(changed) > 0 &&
                         cv::countNonZero(changed.colRange(0, 160 - 4)) == 0,
                     "compose_frame writes the status on the live frame");
}

bool test_match_stats_summarize_matched_and_skipped_frames() {
  matcher::MatchStats stats;
  stats.record({{}, 100, 0.8}, 10.0);
  stats.record({{}, {}, {}}, 10.5);
  stats.record({{}, 50, 0.6}, 11.0);
  bool ok = expect_true(
      stats.summary() ==
          "frames=3 matched=2 skipped=1 average_matches=75.0 inlier_ratio=0.70 output_fps=2.0",
      "MatchStats summarizes matched and skipped frames: " + stats.summary());
  ok &= expect_true(stats.recent_fps() == 2.0, "recent_fps is the rate of the last frames");
  return ok;
}

bool test_match_stats_of_a_run_without_frames_are_zero() {
  const std::string summary = matcher::MatchStats().summary();
  return expect_true(
      summary ==
          "frames=0 matched=0 skipped=0 average_matches=0.0 inlier_ratio=0.00 output_fps=0.0",
      "MatchStats of a run without frames is zero: " + summary);
}

} // namespace

int main() {
  bool ok = test_shipped_config_names_the_models_and_usable_values();
  ok &= test_projection_is_the_lightglue_sima_recipes();
  ok &= test_lightglue_encoding_repeats_each_phases_cosine_then_sine();
  ok &= test_mutual_matches_keep_mutual_best_pairs_above_the_threshold();
  ok &= test_mutual_matches_drop_a_score_equal_to_the_threshold();
  ok &= test_lightglue_matches_read_rows_as_the_reference_and_columns_as_the_live_frame();
  ok &= test_lightglue_matches_reject_an_output_of_another_size();
  ok &= test_match_lines_scale_model_pixels_and_draw_the_weakest_first();
  ok &= test_inlier_ratio_counts_the_matches_that_follow_one_camera_motion();
  ok &= test_encoder_level_fits_frame_size_rate_and_bitrate();
  ok &= test_encoder_level_rejects_output_beyond_level_5_2();
  ok &= test_nv12_from_planes_skips_the_decoders_padding();
  ok &= test_nv12_from_planes_keeps_every_other_nv16_chroma_row();
  ok &= test_nv12_from_planes_rejects_a_payload_smaller_than_its_planes();
  ok &= test_pad_nv12_for_encoder_pads_the_pitch_to_64_and_the_rows_to_8();
  ok &= test_pad_nv12_for_encoder_keeps_an_aligned_frame();
  ok &= test_color_steps_run_from_red_at_the_threshold_to_green();
  ok &= test_compose_frame_puts_the_reference_left_and_the_live_frame_right();
  ok &= test_compose_frame_draws_each_line_in_its_step_color();
  ok &= test_compose_frame_marks_both_ends_of_each_line_with_a_dot();
  ok &= test_compose_frame_labels_the_live_frame_with_the_status();
  ok &= test_match_stats_summarize_matched_and_skipped_frames();
  ok &= test_match_stats_of_a_run_without_frames_are_zero();
  return ok ? 0 : 1;
}
