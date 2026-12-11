// Unit tests for the depth estimator: its shipped config loads, and its own depth view.
// tests/python/test_unit.py runs the same checks in Python.

#include "../../src/cpp/utils/visualize.h"
#include "sima_examples/config.h"
#include "sima_examples/testing/test_checks.h"
#include "sima_examples/testing/test_config.h"

#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

using sima_examples::testing::expect_true;

namespace {

bool is_inside(const fs::path& path, const fs::path& folder) {
  const fs::path relative =
      fs::weakly_canonical(path).lexically_relative(fs::weakly_canonical(folder));
  return !relative.empty() && *relative.begin() != "..";
}

// The message of the exception `call` throws, or an empty string.
template <typename Call>
std::string error_of(Call call) {
  try {
    call();
  } catch (const std::runtime_error& error) {
    return error.what();
  }
  return "";
}

// The shipped config loads, and every path it names resolves from where main reads it.
bool test_shipped_config_loads_and_its_paths_resolve() {
  const fs::path common_dir = "examples/depth-estimation/depth-estimator/src/common";
  const auto config = sima_examples::testing::shipped_config(common_dir / "config.yaml");
  // The packaged path reaches prebuilt-apps/models from the config file.
  bool ok = expect_true(is_inside(common_dir / config.string("model.path"), "models"),
                        "model.path is under models/");
  ok &= expect_true(fs::is_directory(config.string("input.source")), "input.source is a folder");
  ok &= expect_true(!config.string("output.dir").empty(), "output.dir is set");
  return ok;
}

bool test_plane_drops_the_size_1_axes() {
  const cv::Mat map = visualize::plane(std::vector<float>(6, 0.0F), std::vector<int>{1, 2, 3, 1});
  return expect_true(map.rows == 2 && map.cols == 3, "plane is 2 x 3");
}

bool test_plane_rejects_a_map_that_is_not_2d() {
  const std::string error = error_of([] {
    (void)visualize::plane(std::vector<float>(24, 0.0F), std::vector<int>{1, 2, 3, 4});
  });
  return expect_true(error == "expected a 2-D map, got shape [1, 2, 3, 4]",
                     "plane names the shape it rejects");
}

bool test_scaled_to_8bit_spans_the_maps_own_range() {
  const cv::Mat scaled = visualize::scaled_to_8bit(cv::Mat_<float>({1, 3}, {2.0F, 3.0F, 4.0F}));
  bool ok = expect_true(scaled.at<uint8_t>(0, 0) == 0 && scaled.at<uint8_t>(0, 1) == 128 &&
                            scaled.at<uint8_t>(0, 2) == 255,
                        "scaled_to_8bit maps 2, 3, 4 to 0, 128, 255");
  const cv::Mat flat = visualize::scaled_to_8bit(cv::Mat(2, 2, CV_32F, cv::Scalar(5.0F)));
  ok &= expect_true(cv::countNonZero(flat) == 0, "scaled_to_8bit maps a flat map to 0");
  return ok;
}

bool test_depth_panel_shows_nearer_brighter() {
  const cv::Mat panel = visualize::depth_panel(cv::Mat_<float>({1, 2}, {1.0F, 10.0F}));
  const cv::Vec3b near = panel.at<cv::Vec3b>(0, 0);
  const cv::Vec3b far = panel.at<cv::Vec3b>(0, 1);
  return expect_true(near[0] + near[1] + near[2] > far[0] + far[1] + far[2],
                     "depth_panel shows the nearer pixel brighter");
}

bool test_confidence_panel_is_gray_with_higher_brighter() {
  const cv::Mat panel = visualize::confidence_panel(cv::Mat_<float>({1, 2}, {0.5F, 2.0F}));
  return expect_true(panel.at<cv::Vec3b>(0, 0) == cv::Vec3b(0, 0, 0) &&
                         panel.at<cv::Vec3b>(0, 1) == cv::Vec3b(255, 255, 255),
                     "confidence_panel maps the lowest to black and the highest to white");
}

bool test_input_panel_cuts_out_the_center() {
  cv::Mat bgr(2, 6, CV_8UC3);
  for (int x = 0; x < bgr.cols; ++x) {
    bgr.col(x).setTo(cv::Scalar::all(10 * (x + 1)));
  }
  const cv::Mat panel = visualize::input_panel(bgr, 2, 2);
  bool ok = expect_true(panel.rows == 2 && panel.cols == 2, "input_panel is 2 x 2");
  for (int y = 0; ok && y < 2; ++y) {
    ok &= expect_true(panel.at<cv::Vec3b>(y, 0)[0] == 30 && panel.at<cv::Vec3b>(y, 1)[0] == 40,
                      "input_panel keeps the center columns");
  }
  return ok;
}

bool test_depth_view_puts_three_panels_the_size_of_the_depth_map_side_by_side() {
  cv::Mat depth(4, 6, CV_32F);
  cv::randu(depth, 0.0F, 1.0F);
  const cv::Mat view = visualize::depth_view(cv::Mat::zeros(90, 160, CV_8UC3), depth, depth);
  return expect_true(view.rows == 4 && view.cols == 18 && view.type() == CV_8UC3,
                     "depth_view is 18 x 4 BGR");
}

bool test_depth_view_rejects_a_confidence_map_of_another_size() {
  const std::string error = error_of([] {
    (void)visualize::depth_view(cv::Mat::zeros(8, 8, CV_8UC3), cv::Mat::zeros(4, 6, CV_32F),
                                cv::Mat::zeros(4, 5, CV_32F));
  });
  return expect_true(error == "depth is 6 x 4, but confidence is 5 x 4",
                     "depth_view names both sizes");
}

} // namespace

int main() {
  bool ok = test_shipped_config_loads_and_its_paths_resolve();
  ok &= test_plane_drops_the_size_1_axes();
  ok &= test_plane_rejects_a_map_that_is_not_2d();
  ok &= test_scaled_to_8bit_spans_the_maps_own_range();
  ok &= test_depth_panel_shows_nearer_brighter();
  ok &= test_confidence_panel_is_gray_with_higher_brighter();
  ok &= test_input_panel_cuts_out_the_center();
  ok &= test_depth_view_puts_three_panels_the_size_of_the_depth_map_side_by_side();
  ok &= test_depth_view_rejects_a_confidence_map_of_another_size();
  return ok ? 0 : 1;
}
