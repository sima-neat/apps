// The tracker's tests, as tests/python/test_unit.py.

#include "examples/tracking/multi-stream-tracker/src/cpp/utils/tracker.h"
#include "sima_examples/config.h"
#include "sima_examples/labels.h"
#include "sima_examples/testing/test_checks.h"
#include "sima_examples/testing/test_config.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

using multi_stream_tracker::ClassSettings;
using multi_stream_tracker::MultiClassTracker;
using multi_stream_tracker::TrackedDetection;
using sima_examples::testing::expect_true;

namespace {

const fs::path kExampleDir = "examples/tracking/multi-stream-tracker";
constexpr int kPerson = 0;
constexpr int kCar = 2;
constexpr int kTruck = 7;

// ByteTrack's settings, which the tests change one at a time.
ClassSettings settings(int class_id) {
  ClassSettings values;
  values.class_id = class_id;
  values.high_score_threshold = 0.50;
  values.low_score_threshold = 0.10;
  values.new_track_threshold = 0.60;
  values.match_iou_threshold = 0.20;
  values.low_match_iou_threshold = 0.50;
  values.max_missing_frames = 30;
  values.min_confirmed_hits = 2;
  values.position_noise = 0.05;
  values.velocity_noise = 0.00625;
  return values;
}

// A 40x80 box moving right by `speed` pixels a frame.
simaai::neat::Box moving(int frame, int class_id = kPerson, float x = 10.0f, float speed = 4.0f,
                         float score = 0.9f) {
  return {x + speed * static_cast<float>(frame),
          10.0f,
          x + speed * static_cast<float>(frame) + 40.0f,
          90.0f,
          score,
          class_id};
}

std::vector<std::pair<int, int>> ids_and_classes(const std::vector<TrackedDetection>& tracks) {
  std::vector<std::pair<int, int>> result;
  for (const auto& track : tracks) {
    result.emplace_back(track.track_id, track.class_id);
  }
  return result;
}

// The checks the application leaves to its config: the values it reads are usable.
bool test_shipped_config_is_usable() {
  const fs::path common_dir = kExampleDir / "src/common";
  const auto config = sima_examples::testing::shipped_config(common_dir / "config.yaml");
  const std::string codec = config.string("input.codec");
  const auto sources = config.string_list("input.source");
  bool ok = expect_true(!sources.empty() && sources.size() <= 4U,
                        "the shipped config lists one to four streams");
  ok &= expect_true(codec == "h264" || codec == "h265", "the shipped codec is supported");
  const fs::path model_path = common_dir / config.string("model.path");
  ok &= expect_true(model_path.filename() == "yolo26m_w8a8_mpk.tar.gz",
                    "model.path names the yolo26m w8a8 package");
  // The packaged path reaches prebuilt-apps/models from the config file.
  const std::string reached = fs::absolute(model_path).lexically_normal().string();
  const std::string models = fs::absolute("models").lexically_normal().string() + "/";
  ok &=
      expect_true(reached.rfind(models, 0) == 0, "model.path reaches models/ from the config file");
  ok &= expect_true(
      config.integer("input.width") >= 0 && config.integer("input.height") >= 0 &&
          config.integer("input.fps") >= 0 && config.integer("input.rtsp.latency_ms") >= 0 &&
          config.integer("inference.frames") >= 0 && config.integer("inference.max_detections") > 0,
      "the shipped sizes, latency, and frame counts are in range");
  ok &= expect_true(config.number("inference.nms_iou") >= 0.0 &&
                        config.number("inference.nms_iou") <= 1.0,
                    "the shipped NMS IoU is from 0 to 1");
  ok &= expect_true(config.integer("inference.max_inflight_per_stream") > 0 &&
                        config.integer("inference.max_inflight_total") > 0,
                    "the shipped inflight limits are positive");
  for (const std::string key :
       {"output.insight.video_port_base", "output.insight.metadata_port_base"}) {
    ok &= expect_true(config.integer(key) >= 1 && config.integer(key) <= 65535, key + " is a port");
  }
  // Core sends to 127.0.0.1 when the host is empty.
  ok &=
      expect_true(!config.string("output.insight.host").empty(), "the shipped Insight host is set");
  // Read for their type only: true and false are both valid.
  (void)config.boolean("input.rtsp.tcp");
  (void)config.boolean("output.video_enabled");

  const auto labels = sima_examples::load_labels(config.string("model.labels"));
  ok &= expect_true(labels.size() == 80U, "model.labels holds the 80 COCO classes");
  const auto classes = config.mapping_list("tracking");
  ok &= expect_true(!classes.empty() && classes.size() <= 5U, "one to five classes are tracked");
  std::set<std::string> names;
  const double min_score = config.number("inference.min_score");
  for (const auto& entry : classes) {
    const std::string name = entry.string("class");
    ok &= expect_true(std::find(labels.begin(), labels.end(), name) != labels.end(),
                      name + " is a label of model.labels");
    ok &= expect_true(names.insert(name).second, name + " is tracked once");
    // Detections below inference.min_score never reach the tracker, so a class's low-score
    // stage needs the detector to keep them.
    const double low = entry.number("low_score_threshold");
    const double high = entry.number("high_score_threshold");
    const double start = entry.number("new_track_threshold");
    ok &= expect_true(0.0 <= min_score && min_score <= low && low <= high && high <= start &&
                          start <= 1.0,
                      name + ": min_score <= low <= high <= new_track_threshold <= 1");
    for (const std::string key : {"match_iou_threshold", "low_match_iou_threshold"}) {
      ok &= expect_true(entry.number(key) > 0.0 && entry.number(key) <= 1.0,
                        name + ": " + key + " is above 0 and at most 1");
    }
    ok &= expect_true(entry.integer("max_missing_frames") >= 0 &&
                          entry.integer("min_confirmed_hits") >= 1,
                      name + ": the track lifetime and confirmation count are in range");
    ok &= expect_true(entry.number("position_noise") > 0.0 && entry.number("velocity_noise") > 0.0,
                      name + ": the Kalman noises are positive");
  }
  return ok;
}

bool test_a_moving_object_keeps_its_id() {
  MultiClassTracker people({settings(kPerson)});
  std::vector<int> ids;
  for (int f = 0; f < 10; ++f) {
    for (const auto& track : people.update({moving(f)}, f)) {
      ids.push_back(track.track_id);
    }
  }
  // Published from the second match on.
  return expect_true(ids == std::vector<int>(9, 1), "a moving object keeps track ID 1");
}

bool test_a_track_is_published_from_its_min_confirmed_hits_th_match() {
  auto person = settings(kPerson);
  person.min_confirmed_hits = 3;
  MultiClassTracker people({person});
  std::vector<bool> published;
  for (int f = 0; f < 5; ++f) {
    published.push_back(!people.update({moving(f)}, f).empty());
  }
  return expect_true(published == std::vector<bool>{false, false, true, true, true},
                     "a track is published from its min_confirmed_hits-th match");
}

bool test_a_low_score_detection_does_not_recover_a_lost_track() {
  MultiClassTracker people({settings(kPerson)});
  for (int f = 0; f < 4; ++f) {
    people.update({moving(f)}, f);
  }
  // Two frames without a detection mark the track lost.
  people.update({}, 4);
  people.update({}, 5);
  bool recovered = false;
  for (int f = 6; f < 9; ++f) {
    recovered |= !people.update({moving(f, kPerson, 10.0f, 4.0f, 0.2f)}, f).empty();
  }
  const auto high = people.update({moving(9)}, 9);
  return expect_true(!recovered && high.size() == 1U && high.front().track_id == 1,
                     "only a high-score detection recovers a lost track");
}

bool test_each_class_tracks_only_its_own_detections() {
  MultiClassTracker tracks({settings(kPerson), settings(kCar)});
  std::vector<TrackedDetection> out;
  for (int f = 0; f < 4; ++f) {
    out =
        tracks.update({moving(f, kPerson), moving(f, kCar, 400.0f), moving(f, kTruck, 700.0f)}, f);
  }
  // The truck is not a configured class; the IDs share one counter per stream.
  return expect_true(ids_and_classes(out) ==
                         std::vector<std::pair<int, int>>{{1, kPerson}, {2, kCar}},
                     "each class tracks only its own detections");
}

bool test_tracks_never_switch_class() {
  MultiClassTracker tracks({settings(kPerson), settings(kCar), settings(kTruck)});
  std::map<int, int> seen;
  bool ok = true;
  for (int f = 0; f < 60; ++f) {
    // The detector flickers between classes for one object.
    const int flicker =
        std::vector<int>{kPerson, kCar, kTruck}[static_cast<std::size_t>((f / 3) % 3)];
    for (const auto& track : tracks.update({moving(f, flicker), moving(f, kPerson, 500.0f)}, f)) {
      ok &= seen.emplace(track.track_id, track.class_id).first->second == track.class_id;
    }
  }
  return expect_true(ok, "tracks never switch class");
}

bool test_short_missed_detections_keep_the_id() {
  auto person = settings(kPerson);
  person.max_missing_frames = 5;
  MultiClassTracker people({person});
  std::set<int> ids;
  for (int f = 0; f < 20; ++f) {
    std::vector<simaai::neat::Box> detections;
    if (f < 8 || f > 10) {
      detections.push_back(moving(f, kPerson, 10.0f, 8.0f));
    }
    for (const auto& track : people.update(detections, f)) {
      ids.insert(track.track_id);
    }
  }
  return expect_true(ids == std::set<int>{1}, "three missed frames keep the ID");
}

bool test_a_low_score_detection_continues_but_never_starts_a_track() {
  MultiClassTracker people({settings(kPerson)});
  bool ok = true;
  for (int f = 0; f < 10; ++f) {
    const float score = (f == 5 || f == 6) ? 0.2f : 0.9f;
    const auto out = people.update({moving(f, kPerson, 10.0f, 4.0f, score)}, f);
    if (f > 0) {
      ok &= out.size() == 1U && out.front().track_id == 1;
    }
  }
  ok = expect_true(ok, "a low-score detection continues track 1");
  MultiClassTracker fresh({settings(kPerson)});
  bool started = false;
  for (int f = 0; f < 10; ++f) {
    started |= !fresh.update({moving(f, kPerson, 10.0f, 4.0f, 0.3f)}, f).empty();
  }
  return expect_true(!started, "low-score detections never start a track") && ok;
}

bool test_a_lost_track_expires_after_its_class_budget() {
  auto person = settings(kPerson);
  person.max_missing_frames = 3;
  auto car = settings(kCar);
  car.max_missing_frames = 12;
  MultiClassTracker tracks({person, car});
  for (int f = 0; f < 5; ++f) {
    tracks.update({moving(f, kPerson), moving(f, kCar, 400.0f)}, f);
  }
  for (int f = 5; f < 10; ++f) {
    tracks.update({}, f);
  }
  std::vector<TrackedDetection> out;
  for (int f = 10; f < 13; ++f) {
    out = tracks.update({moving(f, kPerson), moving(f, kCar, 400.0f)}, f);
  }
  std::map<int, int> ids;
  for (const auto& track : out) {
    ids[track.class_id] = track.track_id;
  }
  // The car waited within its 12 frames; the person outlived its 3 and starts a new ID.
  return expect_true(ids[kCar] == 2 && ids[kPerson] > 2,
                     "a lost track expires after its own class's max_missing_frames");
}

bool test_the_match_threshold_is_per_class() {
  // A fast object without motion history overlaps itself by about 0.18 IoU between frames.
  const auto ids = [](double threshold) {
    auto car = settings(kCar);
    car.match_iou_threshold = threshold;
    car.min_confirmed_hits = 1;
    MultiClassTracker cars({car});
    std::set<int> result;
    for (int f = 0; f < 3; ++f) {
      for (const auto& track : cars.update({moving(f, kCar, 10.0f, 28.0f)}, f)) {
        result.insert(track.track_id);
      }
    }
    return result;
  };
  return expect_true(ids(0.1) == std::set<int>{1} && ids(0.3).size() > 1U,
                     "the class's match_iou_threshold decides the match");
}

bool test_the_velocity_noise_changes_the_prediction() {
  const auto x1 = [](double velocity_noise) {
    auto car = settings(kCar);
    car.velocity_noise = velocity_noise;
    MultiClassTracker cars({car});
    std::vector<TrackedDetection> out;
    for (int f = 0; f < 6; ++f) {
      out = cars.update({moving(f, kCar, 10.0f, 20.0f)}, f);
    }
    return out.front().x1;
  };
  return expect_true(std::fabs(x1(0.05) - x1(0.00625)) > 1e-3,
                     "the velocity noise changes the predicted box");
}

bool test_streams_count_ids_apart() {
  MultiClassTracker stream_a({settings(kPerson), settings(kCar)});
  MultiClassTracker stream_b({settings(kPerson), settings(kCar)});
  std::vector<TrackedDetection> a;
  std::vector<TrackedDetection> b;
  for (int f = 0; f < 4; ++f) {
    a = stream_a.update({moving(f, kPerson), moving(f, kCar, 300.0f)}, f);
    b = stream_b.update({moving(f, kCar, 300.0f)}, f);
  }
  return expect_true(ids_and_classes(a) ==
                             std::vector<std::pair<int, int>>{{1, kPerson}, {2, kCar}} &&
                         ids_and_classes(b) == std::vector<std::pair<int, int>>{{1, kCar}},
                     "each stream counts its own track IDs");
}

bool test_linear_assignment_is_optimal() {
  using Pairs = std::vector<std::pair<int, int>>;
  return expect_true(multi_stream_tracker::linear_assignment({{1, 2, 3}, {2, 4, 6}, {3, 6, 9}},
                                                             10) == Pairs{{0, 2}, {1, 1}, {2, 0}},
                     "square assignment is optimal") &&
         expect_true(multi_stream_tracker::linear_assignment({{0.1, 0.2}, {0.05, 0.9}, {0.4, 0.3}},
                                                             1) == Pairs{{0, 1}, {1, 0}},
                     "rectangular assignment is optimal") &&
         expect_true(multi_stream_tracker::linear_assignment({{0.9}}, 0.5).empty(),
                     "assignment drops pairs above max cost") &&
         expect_true(multi_stream_tracker::linear_assignment({}, 1).empty(),
                     "an empty cost matrix assigns nothing");
}

// Replays the recorded cases that tests/python/test_unit.py replays too, so both languages give
// the same IDs and boxes.
bool test_matches_the_expected_tracks() {
  const auto labels = sima_examples::load_labels("support/labels/coco80.txt");
  std::ifstream input(kExampleDir / "tests/common/expected_tracks.json");
  if (!expect_true(input.good(), "the expected-tracks file opens")) {
    return false;
  }
  const auto expected_tracks = nlohmann::json::parse(input);
  bool ok = true;
  for (const auto& test_case : expected_tracks.at("cases")) {
    std::vector<ClassSettings> classes;
    for (const auto& entry : test_case.at("classes")) {
      const auto& name = entry.at("class");
      const int class_id =
          name.is_number()
              ? name.get<int>()
              : static_cast<int>(std::find(labels.begin(), labels.end(), name.get<std::string>()) -
                                 labels.begin());
      auto values = settings(class_id);
      for (const auto& [key, value] : entry.items()) {
        if (key == "high_score_threshold")
          values.high_score_threshold = value.get<double>();
        if (key == "low_score_threshold")
          values.low_score_threshold = value.get<double>();
        if (key == "new_track_threshold")
          values.new_track_threshold = value.get<double>();
        if (key == "match_iou_threshold")
          values.match_iou_threshold = value.get<double>();
        if (key == "low_match_iou_threshold")
          values.low_match_iou_threshold = value.get<double>();
        if (key == "max_missing_frames")
          values.max_missing_frames = value.get<int>();
        if (key == "min_confirmed_hits")
          values.min_confirmed_hits = value.get<int>();
        if (key == "position_noise")
          values.position_noise = value.get<double>();
        if (key == "velocity_noise")
          values.velocity_noise = value.get<double>();
      }
      classes.push_back(values);
    }
    MultiClassTracker tracks(classes);
    const auto& frames = test_case.at("frames");
    const auto& expected = test_case.at("expected");
    bool case_ok = true;
    for (std::size_t f = 0; f < frames.size() && case_ok; ++f) {
      std::vector<simaai::neat::Box> detections;
      for (const auto& d : frames[f]) {
        detections.push_back({d[0].get<float>(), d[1].get<float>(), d[2].get<float>(),
                              d[3].get<float>(), d[4].get<float>(), d[5].get<int>()});
      }
      const auto out = tracks.update(detections, static_cast<int>(f));
      case_ok &= out.size() == expected[f].size();
      for (std::size_t i = 0; case_ok && i < out.size(); ++i) {
        const auto& e = expected[f][i];
        case_ok &= out[i].track_id == e[0].get<int>() && out[i].class_id == e[1].get<int>() &&
                   std::fabs(out[i].x1 - e[3].get<double>()) < 1e-2 &&
                   std::fabs(out[i].y1 - e[4].get<double>()) < 1e-2 &&
                   std::fabs(out[i].x2 - e[5].get<double>()) < 1e-2 &&
                   std::fabs(out[i].y2 - e[6].get<double>()) < 1e-2;
      }
    }
    ok &= expect_true(case_ok,
                      "matches the expected tracks: " + test_case.at("name").get<std::string>());
  }
  return ok;
}

} // namespace

int main() {
  bool ok = test_shipped_config_is_usable();
  ok &= test_a_moving_object_keeps_its_id();
  ok &= test_a_track_is_published_from_its_min_confirmed_hits_th_match();
  ok &= test_a_low_score_detection_does_not_recover_a_lost_track();
  ok &= test_each_class_tracks_only_its_own_detections();
  ok &= test_tracks_never_switch_class();
  ok &= test_short_missed_detections_keep_the_id();
  ok &= test_a_low_score_detection_continues_but_never_starts_a_track();
  ok &= test_a_lost_track_expires_after_its_class_budget();
  ok &= test_the_match_threshold_is_per_class();
  ok &= test_the_velocity_noise_changes_the_prediction();
  ok &= test_streams_count_ids_apart();
  ok &= test_linear_assignment_is_optimal();
  ok &= test_matches_the_expected_tracks();
  return ok ? 0 : 1;
}
