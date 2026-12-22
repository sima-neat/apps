// Unit test for face-detector: the RetinaFace decode, the way back to the image, and CLI args.
// tests/python/test_unit.py runs the same decode and to_frame checks in Python.
#include "../../src/cpp/utils/images.h"
#include "../../src/cpp/utils/retinaface.h"
#include "sima_examples/letterbox.h"
#include "sima_examples/testing/test_checks.h"
#include "sima_examples/testing/test_process.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

using sima_examples::testing::expect_true;
using sima_examples::testing::ProcessResult;
using sima_examples::testing::spawn_and_wait;

namespace {

bool near(float actual, float expected, float tolerance = 1e-6F) {
  return std::fabs(actual - expected) <= tolerance;
}

bool prior_is(const retinaface::Prior& p, float cx, float cy, float s) {
  return near(p.cx, cx) && near(p.cy, cy) && near(p.sx, s) && near(p.sy, s);
}

const std::vector<retinaface::Prior> kPriors = retinaface::make_priors(640, 640);

bool test_priors_cover_three_levels_of_two_anchors() {
  // (80 * 80 + 40 * 40 + 20 * 20) cells, two anchors each.
  return expect_true(kPriors.size() == 16800, "a 640x640 input has 16800 priors");
}

bool test_first_priors_are_the_two_anchors_of_the_first_cell() {
  bool ok = expect_true(prior_is(kPriors[0], 0.00625F, 0.00625F, 0.025F),
                        "prior 0 is (0.00625, 0.00625, 0.025, 0.025)");
  ok &= expect_true(prior_is(kPriors[1], 0.00625F, 0.00625F, 0.05F),
                    "prior 1 is (0.00625, 0.00625, 0.05, 0.05)");
  return ok;
}

bool test_levels_start_at_12800_and_16000() {
  bool ok = expect_true(prior_is(kPriors[12799], 0.99375F, 0.99375F, 0.05F),
                        "prior 12799 is the last anchor of the 80x80 level");
  ok &= expect_true(prior_is(kPriors[12800], 0.0125F, 0.0125F, 0.1F),
                    "prior 12800 is the first anchor of the 40x40 level");
  ok &= expect_true(prior_is(kPriors[15999], 0.9875F, 0.9875F, 0.2F),
                    "prior 15999 is the last anchor of the 40x40 level");
  ok &= expect_true(prior_is(kPriors[16000], 0.025F, 0.025F, 0.4F),
                    "prior 16000 is the first anchor of the 20x20 level");
  return ok;
}

bool test_zero_offsets_decode_to_the_prior_itself() {
  const std::array<float, 4> zeros{};
  bool all_match = true;
  for (const auto& p : kPriors) {
    const auto box = retinaface::decode_box(p, zeros.data());
    all_match &= near(box[0], p.cx - p.sx / 2) && near(box[1], p.cy - p.sy / 2) &&
                 near(box[2], p.cx + p.sx / 2) && near(box[3], p.cy + p.sy / 2);
  }
  const auto first = retinaface::decode_box(kPriors[0], zeros.data());
  bool ok = expect_true(all_match, "zero offsets decode every prior to its own box");
  ok &= expect_true(near(first[0], -0.00625F) && near(first[1], -0.00625F) &&
                        near(first[2], 0.01875F) && near(first[3], 0.01875F),
                    "prior 0 decodes to (-0.00625, -0.00625, 0.01875, 0.01875)");
  return ok;
}

bool test_zero_landmark_offsets_decode_to_the_prior_center() {
  const std::array<float, 10> zeros{};
  bool all_match = true;
  for (const auto& p : kPriors) {
    const auto lm = retinaface::decode_landmarks(p, zeros.data());
    for (size_t j = 0; j < lm.size(); j += 2) {
      all_match &= lm[j] == p.cx && lm[j + 1] == p.cy;
    }
  }
  return expect_true(all_match, "zero landmark offsets decode to the prior center");
}

retinaface::Candidate face(float x1, float y1, float x2, float y2, float score) {
  return {x1, y1, x2, y2, score, std::nullopt};
}

std::vector<size_t> kept(const std::vector<retinaface::Candidate>& faces, int top_k = 5000,
                         int max_detections = 750) {
  return retinaface::kept_faces(faces, 0.4F, top_k, max_detections);
}

// Two 32-pixel faces side by side on the 640 input touch but do not overlap.
bool test_nms_keeps_two_touching_faces() {
  return expect_true(kept({face(0.30F, 0.30F, 0.35F, 0.35F, 0.9F),
                           face(0.35F, 0.30F, 0.40F, 0.35F, 0.8F)}) == std::vector<size_t>{0, 1},
                     "NMS keeps two touching faces");
}

// 0.01 (6.4 pixels of 640) apart, the faces overlap by 0.002 / 0.003 = 2/3 of their union, above
// the 0.4 the config ships.
bool test_nms_drops_the_weaker_of_two_overlapping_faces() {
  return expect_true(kept({face(0.30F, 0.30F, 0.35F, 0.35F, 0.9F),
                           face(0.31F, 0.30F, 0.36F, 0.35F, 0.8F)}) == std::vector<size_t>{0},
                     "NMS drops the weaker of two overlapping faces");
}

bool test_kept_faces_come_best_first_within_top_k_and_max_detections() {
  const std::vector<retinaface::Candidate> faces = {face(0.1F, 0.1F, 0.2F, 0.2F, 0.5F),
                                                    face(0.3F, 0.3F, 0.4F, 0.4F, 0.9F),
                                                    face(0.5F, 0.5F, 0.6F, 0.6F, 0.7F)};
  return expect_true(kept(faces) == std::vector<size_t>{1, 2, 0} &&
                         kept(faces, 2) == std::vector<size_t>{1, 2} &&
                         kept(faces, 5000, 1) == std::vector<size_t>{1},
                     "kept faces come best first, within top_k and max_detections");
}

retinaface::Detection frame(float x1, float y1, float x2, float y2, int width, int height) {
  const std::array<float, 10> lm = {x1, y1, x2, y2, x1, y1, x2, y2, x1, y1};
  return retinaface::to_frame({x1, y1, x2, y2, 0.9F, lm},
                              sima_examples::letterbox(width, height, 640, 640));
}

bool box_is(const retinaface::Detection& d, float x1, float y1, float x2, float y2) {
  return near(d.x1, x1, 1e-3F) && near(d.y1, y1, 1e-3F) && near(d.x2, x2, 1e-3F) &&
         near(d.y2, y2, 1e-3F);
}

// A 1920x1080 frame fills 640x360 of the input, 140 rows below the top.
bool test_the_letterboxed_image_spans_a_wide_frame() {
  return expect_true(box_is(frame(0.0F, 140.0F / 640, 1.0F, 500.0F / 640, 1920, 1080), 0, 0,
                            1920, 1080),
                     "the letterboxed image spans a 1920x1080 frame");
}

// A 563x1000 frame fills 361x640 of the input, 139 columns from the left.
bool test_the_letterboxed_image_spans_a_tall_frame() {
  return expect_true(box_is(frame(139.0F / 640, 0.0F, 500.0F / 640, 1.0F, 563, 1000), 0, 0, 563,
                            1000),
                     "the letterboxed image spans a 563x1000 frame");
}

bool test_landmarks_move_as_the_box_corners_do() {
  const retinaface::Detection d = frame(0.25F, 0.3F, 0.5F, 0.6F, 1000, 563);
  bool same = d.landmarks.has_value() && d.score == 0.9F;
  if (same) {
    const auto& lm = *d.landmarks;
    same = lm[0] == d.x1 && lm[1] == d.y1 && lm[2] == d.x2 && lm[3] == d.y2 && lm[4] == d.x1 &&
           lm[5] == d.y1 && lm[6] == d.x2 && lm[7] == d.y2 && lm[8] == d.x1 && lm[9] == d.y1;
  }
  return expect_true(same, "landmarks move as the box corners do, and the score stays");
}

bool test_size_problem_names_an_image_larger_than_the_limit_on_either_axis() {
  const images::ImageSize max_size{3840, 2160};
  bool ok = expect_true(images::size_problem(3840, 2160, max_size).empty(),
                        "an image of the largest size fits");
  ok &= expect_true(images::size_problem(1080, 1920, max_size).empty(), "a portrait image fits");
  ok &= expect_true(images::size_problem(4032, 3024, max_size) ==
                        "4032x3024 is larger than inference.input_max_width x "
                        "inference.input_max_height (3840x2160)",
                    "a larger image is named with both sizes");
  ok &= expect_true(!images::size_problem(640, 481, {640, 480}).empty(),
                    "a taller image is named");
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

bool test_letterbox_fills_a_non_square_input_with_the_axis_of_the_smaller_scale() {
  bool ok = placed(1000, 1000, 800, 600, {600, 600, 100, 0});
  ok &= placed(1920, 1080, 800, 600, {800, 450, 0, 75});
  return ok;
}

bool test_letterbox_scales_map_frame_pixels_to_input_pixels() {
  const auto hd = sima_examples::letterbox(1920, 1080, 640, 640);
  const auto odd = sima_examples::letterbox(1000, 563, 640, 640);
  bool ok =
      expect_true(near(hd.scale_x, 1.0F / 3.0F, 1e-4F) && near(hd.scale_y, 1.0F / 3.0F, 1e-4F),
                  "1920x1080 scales by 1/3 on both axes");
  ok &= expect_true(near(odd.scale_x, 0.64F, 1e-4F) && near(odd.scale_y, 361.0F / 563.0F, 1e-4F),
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

} // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "[ERR] usage: " << argv[0] << " <example-binary>\n";
    return 2;
  }

  const std::string binary = argv[1];
  int failures = 0;

  bool decode_ok = test_priors_cover_three_levels_of_two_anchors();
  decode_ok &= test_first_priors_are_the_two_anchors_of_the_first_cell();
  decode_ok &= test_levels_start_at_12800_and_16000();
  decode_ok &= test_zero_offsets_decode_to_the_prior_itself();
  decode_ok &= test_zero_landmark_offsets_decode_to_the_prior_center();
  decode_ok &= test_nms_keeps_two_touching_faces();
  decode_ok &= test_nms_drops_the_weaker_of_two_overlapping_faces();
  decode_ok &= test_kept_faces_come_best_first_within_top_k_and_max_detections();
  decode_ok &= test_the_letterboxed_image_spans_a_wide_frame();
  decode_ok &= test_the_letterboxed_image_spans_a_tall_frame();
  decode_ok &= test_landmarks_move_as_the_box_corners_do();
  decode_ok &= test_size_problem_names_an_image_larger_than_the_limit_on_either_axis();
  if (!decode_ok) {
    ++failures;
  }

  bool letterbox_ok = test_letterbox_fills_a_square_input_with_the_long_side();
  letterbox_ok &= test_letterbox_rounds_the_other_axis_up_and_the_top_or_left_bar_down();
  letterbox_ok &= test_letterbox_fills_a_non_square_input_with_the_axis_of_the_smaller_scale();
  letterbox_ok &= test_letterbox_scales_map_frame_pixels_to_input_pixels();
  letterbox_ok &= test_letterbox_rejects_a_size_of_0_or_less();
  if (!letterbox_ok) {
    ++failures;
  }

  {
    ProcessResult r = spawn_and_wait(binary, {"--help"}, 20000);
    if (r.exit_code != 0) {
      std::cerr << "[FAIL] help: expected exit 0, got " << r.exit_code << "\n";
      ++failures;
    } else if (r.stdout_text.find("Usage") == std::string::npos) {
      std::cerr << "[FAIL] help: stdout does not contain usage hint\n";
      ++failures;
    } else {
      std::cout << "[OK] help prints usage\n";
    }
  }

  {
    ProcessResult r = spawn_and_wait(binary, {"--bogus"}, 20000);
    if (r.exit_code != 2) {
      std::cerr << "[FAIL] unknown flag: expected exit 2, got " << r.exit_code << "\n";
      ++failures;
    } else if (r.stderr_text.find("unknown argument") == std::string::npos) {
      std::cerr << "[FAIL] unknown flag: stderr does not mention unknown argument\n";
      ++failures;
    } else {
      std::cout << "[OK] unknown flag correctly rejected\n";
    }
  }

  {
    ProcessResult r = spawn_and_wait(binary, {"--config"}, 20000);
    if (r.exit_code != 2) {
      std::cerr << "[FAIL] missing config path: expected exit 2, got " << r.exit_code << "\n";
      ++failures;
    } else if (r.stderr_text.find("--config requires a path") == std::string::npos) {
      std::cerr << "[FAIL] missing config path: stderr does not explain failure\n";
      ++failures;
    } else {
      std::cout << "[OK] missing config path correctly rejected\n";
    }
  }

  {
    ProcessResult r =
        spawn_and_wait(binary, {"--config", "/nonexistent/retinaface-config.yaml"}, 20000);
    if (r.exit_code != 2) {
      std::cerr << "[FAIL] bad config: expected exit 2, got " << r.exit_code << "\n";
      ++failures;
    } else if (r.stderr_text.find("failed to open config") == std::string::npos) {
      std::cerr << "[FAIL] bad config: stderr does not explain failure\n";
      ++failures;
    } else {
      std::cout << "[OK] bad config path correctly rejected\n";
    }
  }

  return failures > 0 ? 1 : 0;
}
