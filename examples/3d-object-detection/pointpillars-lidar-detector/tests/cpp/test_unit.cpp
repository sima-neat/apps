// Unit test for pointpillars-lidar-detector: the scatter, the anchor-head decode, the rotated
// bird's-eye-view IoU and NMS on synthetic inputs, and the shipped config. No model or LiDAR data.
#include "../../src/cpp/utils/anchor_head.h"
#include "../../src/cpp/utils/pillars.h"
#include "sima_examples/labels.h"
#include "sima_examples/testing/test_checks.h"
#include "sima_examples/testing/test_config.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace pp = pointpillars;
using sima_examples::testing::expect_true;

namespace {

const fs::path kCommonDir = "examples/3d-object-detection/pointpillars-lidar-detector/src/common";

bool near(float actual, float expected, float tolerance = 1e-5F) {
  return std::fabs(actual - expected) <= tolerance;
}

uint16_t to_bf16(float value) {
  uint32_t word;
  std::memcpy(&word, &value, sizeof(word));
  word += 0x7FFFu + ((word >> 16) & 1u);
  return static_cast<uint16_t>(word >> 16);
}

// Head outputs with the MLA's channel padding, every class logit at -20 (score 2e-9), every box
// and direction value at 0.
struct Heads {
  std::vector<uint16_t> cls, box, dir;
  Heads()
      : cls(static_cast<std::size_t>(pp::kHeadRows) * pp::kHeadCols * 24, to_bf16(-20.0F)),
        box(static_cast<std::size_t>(pp::kHeadRows) * pp::kHeadCols * 48, 0),
        dir(static_cast<std::size_t>(pp::kHeadRows) * pp::kHeadCols * 16, 0) {}
  uint16_t& logit(int row, int col, int anchor, int label) {
    return cls[static_cast<std::size_t>(row * pp::kHeadCols + col) * 24 + anchor * 3 + label];
  }
  uint16_t& delta(int row, int col, int anchor, int k) {
    return box[static_cast<std::size_t>(row * pp::kHeadCols + col) * 48 + anchor * 7 + k];
  }
  uint16_t& direction(int row, int col, int anchor, int bin) {
    return dir[static_cast<std::size_t>(row * pp::kHeadCols + col) * 16 + anchor * 2 + bin];
  }
  std::vector<pp::Box> decode(float min_score) const {
    return pp::decode_boxes({reinterpret_cast<const uint8_t*>(cls.data()), 24 * 2},
                            {reinterpret_cast<const uint8_t*>(box.data()), 48 * 2},
                            {reinterpret_cast<const uint8_t*>(dir.data()), 16 * 2},
                            pp::score_threshold(min_score));
  }
};

pp::Box square(float x, float y, float length, float width, float yaw, float score) {
  return {x, y, 0.0F, length, width, 1.0F, yaw, score, 0};
}

bool test_shipped_config_names_both_models_and_the_kitti_classes() {
  const auto config = sima_examples::testing::shipped_config(kCommonDir / "config.yaml");
  const auto entries = config.mapping_list("model");
  bool ok = expect_true(entries.size() == 2 && entries[0].string("id") == "pfn" &&
                            entries[1].string("id") == "backbone",
                        "the config lists the pfn and backbone stages in order");
  ok &= expect_true(sima_examples::load_labels(entries[1].string("labels")) ==
                        std::vector<std::string>{"Car", "Pedestrian", "Cyclist"},
                    "the backbone's label file lists Car, Pedestrian, Cyclist in anchor order");
  const double min_score = config.number("inference.min_score");
  const double nms_iou = config.number("inference.nms_iou");
  const int max_detections = config.integer("inference.max_detections");
  ok &= expect_true(min_score > 0.0 && min_score < 1.0, "inference.min_score is between 0 and 1");
  ok &= expect_true(nms_iou >= 0.0 && nms_iou <= 1.0, "inference.nms_iou is from 0 to 1");
  ok &= expect_true(max_detections > 0 && max_detections <= pp::kPreNmsMax,
                    "inference.max_detections is from 1 to the pre-NMS cap");
  return ok;
}

bool test_scatter_writes_each_pillar_to_its_cell_and_clears_the_previous_frame() {
  std::vector<uint16_t> canvas(static_cast<std::size_t>(pp::kGridRows) * pp::kGridCols *
                               pp::kPillarFeatures);
  // Two pillars of 64 features, with a feature stride padded to 80 values as a tensor may be.
  constexpr std::size_t stride = 80;
  std::vector<uint16_t> features(2 * stride);
  for (std::size_t c = 0; c < pp::kPillarFeatures; ++c) {
    features[c] = static_cast<uint16_t>(100 + c);
    features[stride + c] = static_cast<uint16_t>(300 + c);
  }
  const std::vector<int32_t> first = {3, 7, 495, 431}; // (row, column) pairs
  std::vector<int32_t> cells;
  pp::scatter(reinterpret_cast<const uint8_t*>(features.data()), stride * 2, first.data(), 2, cells,
              canvas.data());
  const std::size_t cell_a = (3 * pp::kGridCols + 7) * pp::kPillarFeatures;
  const std::size_t cell_b = (495 * pp::kGridCols + 431) * pp::kPillarFeatures;
  bool ok = expect_true(canvas[cell_a] == 100 && canvas[cell_a + 63] == 163 &&
                            canvas[cell_b] == 300 && canvas[cell_b + 63] == 363,
                        "each pillar's 64 features land in its (row, column) cell");
  std::size_t written = 0;
  for (const uint16_t value : canvas) {
    written += value != 0 ? 1 : 0;
  }
  ok &= expect_true(written == 128, "nothing else of the canvas is written");

  const std::vector<int32_t> second = {3, 8};
  pp::scatter(reinterpret_cast<const uint8_t*>(features.data()), stride * 2, second.data(), 1,
              cells, canvas.data());
  ok &= expect_true(canvas[cell_a] == 0 && canvas[cell_b + 63] == 0,
                    "the next frame clears the previous frame's cells");
  ok &= expect_true(canvas[cell_a + pp::kPillarFeatures] == 100 && cells.size() == 1,
                    "the next frame writes and remembers only its own cells");
  return ok;
}

bool test_the_bf16_cell_skip_agrees_with_the_float_threshold() {
  bool ok = true;
  for (const float min_score : {0.01F, 0.1F, 0.3F, 0.5F, 0.7F, 0.99F}) {
    const pp::ScoreThreshold threshold = pp::score_threshold(min_score);
    int disagreements = 0;
    for (uint32_t bits = 0; bits <= 0xFFFF; ++bits) {
      const float value = pp::from_bf16(static_cast<uint16_t>(bits));
      if (std::isnan(value)) {
        continue;
      }
      const bool by_key = pp::order_key(static_cast<uint16_t>(bits)) >= threshold.key;
      disagreements += by_key != (value >= threshold.logit) ? 1 : 0;
    }
    ok &= expect_true(disagreements == 0, "every BF16 logit passes the key test exactly when it "
                                          "reaches the logit of min_score " +
                                              std::to_string(min_score));
  }
  return ok;
}

bool test_zero_deltas_decode_to_the_anchor_itself() {
  Heads heads;
  // Anchor 2 is the pedestrian anchor at yaw 0 (class-major, then rotation).
  heads.logit(100, 50, 2, 1) = to_bf16(0.0F);
  const std::vector<pp::Box> boxes = heads.decode(0.3F);
  bool ok = expect_true(boxes.size() == 1, "one anchor above min_score gives one box");
  if (boxes.size() != 1) {
    return false;
  }
  const pp::Box& b = boxes[0];
  const float x_step = 69.12F / 215.0F;
  const float y_step = 79.36F / 247.0F;
  ok &= expect_true(near(b.x, 50 * x_step) && near(b.y, -39.68F + 100 * y_step),
                    "the box sits on its anchor's grid point");
  ok &= expect_true(near(b.z, -0.6F + 1.73F / 2) && near(b.length, 0.8F) && near(b.width, 0.6F) &&
                        near(b.height, 1.73F),
                    "the box has the pedestrian anchor's size, standing on its bottom");
  ok &= expect_true(b.label == 1 && near(b.score, 0.5F), "logit 0 scores 0.5 as a pedestrian");
  ok &= expect_true(near(b.yaw, pp::kPi, 1e-4F),
                    "direction bin 0 turns a yaw-0 anchor half a turn, to pi");
  return ok;
}

bool test_deltas_move_and_scale_the_anchor() {
  Heads heads;
  heads.logit(10, 20, 0, 0) = to_bf16(2.0F); // car anchor at yaw 0
  heads.delta(10, 20, 0, 0) = to_bf16(0.5F);
  heads.delta(10, 20, 0, 2) = to_bf16(-0.5F);
  heads.delta(10, 20, 0, 3) = to_bf16(1.0F);
  const std::vector<pp::Box> boxes = heads.decode(0.3F);
  if (!expect_true(boxes.size() == 1, "one car box")) {
    return false;
  }
  const float diagonal = std::sqrt(3.9F * 3.9F + 1.6F * 1.6F);
  const float anchor_z = -1.78F + 1.56F / 2;
  bool ok = expect_true(near(boxes[0].x, 20 * (69.12F / 215.0F) + 0.5F * diagonal),
                        "x moves by its delta times the anchor's diagonal");
  ok &= expect_true(near(boxes[0].z, anchor_z - 0.5F * 1.56F),
                    "z moves by its delta times the anchor's height");
  ok &= expect_true(near(boxes[0].length, std::exp(1.0F) * 3.9F, 1e-4F),
                    "the length scales by exp(delta)");
  ok &= expect_true(near(boxes[0].score, 1.0F / (1.0F + std::exp(-2.0F))),
                    "the score is the sigmoid of the logit");
  return ok;
}

bool test_the_direction_bin_and_the_anchor_rotation_set_the_yaw() {
  Heads heads;
  heads.logit(0, 0, 0, 0) = to_bf16(3.0F); // yaw 0, bin 1
  heads.direction(0, 0, 0, 1) = to_bf16(1.0F);
  heads.logit(0, 100, 1, 0) = to_bf16(2.0F); // yaw 1.57, bin 0
  heads.logit(0, 200, 1, 0) = to_bf16(1.0F); // yaw 1.57, bin 1
  heads.direction(0, 200, 1, 1) = to_bf16(1.0F);
  const std::vector<pp::Box> boxes = heads.decode(0.3F);
  if (!expect_true(boxes.size() == 3, "three boxes")) {
    return false;
  }
  bool ok = expect_true(near(boxes[0].yaw, 2 * pp::kPi, 1e-4F), "yaw 0 in bin 1 is a full turn");
  ok &= expect_true(near(boxes[1].yaw, 1.57F, 1e-4F), "yaw 1.57 in bin 0 stays 1.57");
  ok &= expect_true(near(boxes[2].yaw, 1.57F + pp::kPi, 1e-4F),
                    "yaw 1.57 in bin 1 turns half a turn");
  return ok;
}

bool test_min_score_the_best_class_and_the_order_of_the_boxes() {
  Heads heads;
  const float min_logit = std::log(0.3F / 0.7F); // -0.847
  heads.logit(5, 5, 0, 0) = to_bf16(-0.9F);      // below min_score
  heads.logit(6, 6, 0, 0) = to_bf16(-0.8F);      // above it
  heads.logit(7, 7, 4, 0) = to_bf16(1.0F);       // a tie: the first class wins
  heads.logit(7, 7, 4, 2) = to_bf16(1.0F);
  heads.logit(8, 8, 5, 2) = to_bf16(4.0F);
  const std::vector<pp::Box> boxes = heads.decode(0.3F);
  bool ok = expect_true(-0.9F < min_logit && min_logit < -0.8F, "the test logits straddle 0.3");
  ok &= expect_true(boxes.size() == 3, "the box below min_score is dropped");
  if (boxes.size() != 3) {
    return false;
  }
  ok &= expect_true(boxes[0].score > boxes[1].score && boxes[1].score > boxes[2].score,
                    "boxes come best first");
  ok &= expect_true(boxes[0].label == 2 && boxes[1].label == 0,
                    "the label is the best class, the first one on a tie");
  return ok;
}

bool test_bev_iou_of_known_overlaps() {
  const pp::Box unit = square(0, 0, 1, 1, 0, 1);
  bool ok = expect_true(near(pp::bev_iou(unit, unit), 1.0F), "a box overlaps itself fully");
  ok &= expect_true(near(pp::bev_iou(unit, square(0.5F, 0, 1, 1, 0, 1)), 1.0F / 3),
                    "unit squares half a side apart overlap by 1/3");
  ok &= expect_true(
      near(pp::bev_iou(square(0, 0, 2, 1, 0, 1), square(0, 0, 2, 1, 1.5707963F, 1)), 1.0F / 3),
      "a 2 x 1 box and the same box turned a quarter turn overlap by 1/3");
  const pp::Box diamond = square(0, 0, 1, 1, 0.7853982F, 1);
  ok &= expect_true(near(pp::bev_iou(diamond, diamond), 1.0F), "a turned box overlaps itself");
  ok &= expect_true(near(pp::bev_iou(unit, diamond), 0.70710678F, 1e-4F),
                    "a unit square and itself turned 45 degrees overlap by 1 / sqrt(2)");
  ok &= expect_true(pp::bev_iou(unit, square(3, 0, 1, 1, 0, 1)) == 0.0F,
                    "boxes apart do not overlap");
  return ok;
}

bool test_nms_keeps_the_best_of_overlapping_boxes() {
  const std::vector<pp::Box> boxes = {square(0, 0, 4, 2, 0, 0.9F), square(0.1F, 0, 4, 2, 0, 0.8F),
                                      square(0.995F, 2, 1, 1, 0, 0.7F), square(0, 2, 1, 1, 0, 0.6F),
                                      square(10, 10, 4, 2, 0, 0.5F)};
  std::vector<pp::Box> kept = pp::nms(boxes, 0.01F, 500);
  bool ok = expect_true(kept.size() == 4 && kept[0].score == 0.9F && kept[1].score == 0.7F &&
                            kept[2].score == 0.6F && kept[3].score == 0.5F,
                        "the weaker of two overlapping boxes is dropped, in score order");
  ok &= expect_true(pp::nms(boxes, 0.001F, 500).size() == 3,
                    "an overlap of 0.0025 is dropped only below that nms_iou");
  ok &= expect_true(pp::nms(boxes, 0.01F, 2).size() == 2, "max_detections caps the boxes");
  return ok;
}

} // namespace

int main() {
  bool ok = test_shipped_config_names_both_models_and_the_kitti_classes();
  ok &= test_scatter_writes_each_pillar_to_its_cell_and_clears_the_previous_frame();
  ok &= test_the_bf16_cell_skip_agrees_with_the_float_threshold();
  ok &= test_zero_deltas_decode_to_the_anchor_itself();
  ok &= test_deltas_move_and_scale_the_anchor();
  ok &= test_the_direction_bin_and_the_anchor_rotation_set_the_yaw();
  ok &= test_min_score_the_best_class_and_the_order_of_the_boxes();
  ok &= test_bev_iou_of_known_overlaps();
  ok &= test_nms_keeps_the_best_of_overlapping_boxes();
  std::cout << (ok ? "[OK] pointpillars-lidar-detector unit tests\n"
                   : "[FAIL] pointpillars-lidar-detector unit tests\n");
  return ok ? 0 : 1;
}
