#include "sima_examples/config.h"
#include "sima_examples/detection_egress.h"
#include "sima_examples/rtsp_probe.h"
#include "sima_examples/testing/test_checks.h"
#include "sima_examples/testing/test_config.h"
#include "sima_examples/testing/test_process.h"
#include "received_metadata_tracker.h"
#include "som_floor.h"

#include <nlohmann/json.hpp>

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

using sima_examples::testing::expect_true;

namespace {

struct TestBox {
  float x1 = 0.0f;
  float y1 = 0.0f;
  float x2 = 0.0f;
  float y2 = 0.0f;
  float score = 0.0f;
  int class_id = -1;
};

bool test_serialize_builds_insight_payload() {
  const std::vector<TestBox> boxes{
      {10.9f, -2.0f, 35.9f, 20.8f, 0.75f, 0},
      {90.0f, 80.0f, 120.0f, 130.0f, 0.5f, 1},
      {105.0f, 10.0f, 115.0f, 18.0f, 0.25f, 99},
  };
  const std::vector<std::string> labels{"person", "bicycle\n\"quoted\""};
  sima_examples::detection_egress::FrameMetadata frame;
  frame.stream_index = 7;
  frame.stream_id = "stream7";
  frame.frame_id = 42;
  frame.pts_ns = 1'234'567'890;
  frame.dts_ns = 1'200'000'000;
  frame.duration_ns = 50'000'000;
  frame.input_seq = 88;
  frame.orig_input_seq = 77;

  const auto parsed = nlohmann::json::parse(
      sima_examples::detection_egress::serialize(boxes, labels, 100, 100, frame));
  bool ok =
      expect_true(parsed.at("type") == "object-detection" && parsed.at("stream_id") == "stream7" &&
                      parsed.at("stream_index") == 7 && parsed.at("frame_id") == "42" &&
                      parsed.at("timestamp") == 1234 && parsed.at("pts_ns") == 1'234'567'890,
                  "metadata carries the frame envelope");
  ok &= expect_true(parsed.at("data").at("objects").size() == boxes.size(),
                    "metadata keeps every decoded box");
  ok &= expect_true(parsed.at("data").at("objects").at(0).at("id") == "obj_1" &&
                        parsed.at("data").at("objects").at(1).at("label") == labels.at(1),
                    "metadata preserves object IDs and escaped labels");
  ok &= expect_true(parsed.at("data").at("objects").at(1).at("bbox") ==
                        nlohmann::json({90.0f, 80.0f, 10.0f, 20.0f}),
                    "metadata clamps boxes to the frame edge");
  ok &= expect_true(parsed.at("data").at("objects").at(2).at("label") == "unknown",
                    "metadata preserves unknown-class labels");

  frame.frame_id = -1;
  frame.pts_ns = -1;
  const std::string no_pts =
      sima_examples::detection_egress::serialize(boxes, labels, 100, 100, frame);
  const auto parsed_no_pts = nlohmann::json::parse(no_pts);
  ok &= expect_true(parsed_no_pts.at("timestamp") == -1 && parsed_no_pts.at("frame_id") == "",
                    "metadata marks a frame without PTS");
  return ok;
}

struct TestTrack : TestBox {
  int track_id = 0;
};

// Boxes on a 640x480 frame and the [x, y, width, height] Insight gets: both corners are clipped to
// the frame first, then the size is measured. tests/scripts/test_detection_egress.py checks the
// same boxes in Python.
bool test_boxes_are_clipped_to_the_frame_before_their_size_is_measured() {
  const std::vector<std::pair<TestBox, std::vector<float>>> cases{
      {{-44.59f, 10.0f, 136.98f, 90.0f, 0.8f, 0}, {0.0f, 10.0f, 136.0f, 80.0f}},
      {{600.0f, 400.0f, 700.0f, 500.0f, 0.8f, 0}, {600.0f, 400.0f, 40.0f, 80.0f}},
      {{-200.0f, -200.0f, -10.0f, -10.0f, 0.8f, 0}, {0.0f, 0.0f, 0.0f, 0.0f}},
      {{700.0f, 10.0f, 760.0f, 50.0f, 0.8f, 0}, {640.0f, 10.0f, 0.0f, 40.0f}},
      // int(x2) - int(x1), not int(x2 - x1), which would give 29 x 39.
      {{10.6f, 20.6f, 40.4f, 60.4f, 0.8f, 0}, {10.0f, 20.0f, 30.0f, 40.0f}},
      // A NaN corner clips to 0, as in Core.
      {{std::numeric_limits<float>::quiet_NaN(), 10.0f, 40.0f, 50.0f, 0.8f, 0},
       {0.0f, 10.0f, 40.0f, 40.0f}},
  };
  const std::vector<std::string> labels{"person"};
  const sima_examples::detection_egress::FrameMetadata frame;
  bool ok = true;
  for (const auto& [box, bbox] : cases) {
    const auto parsed = nlohmann::json::parse(sima_examples::detection_egress::serialize(
        std::vector<TestBox>{box}, labels, 640, 480, frame));
    TestTrack track;
    static_cast<TestBox&>(track) = box;
    track.track_id = 5;
    const auto entries = sima_examples::detection_egress::track_entries(
        std::vector<TestTrack>{track}, labels, 640, 480);
    const std::string name = nlohmann::json(bbox).dump();
    ok &= expect_true(parsed.at("data").at("objects").at(0).at("bbox") == nlohmann::json(bbox),
                      "a box is clipped to the frame before its size is measured: " + name);
    ok &= expect_true(entries.size() == 1 && entries.at(0).at("id") == "5" &&
                          entries.at(0).at("bbox") == nlohmann::json(bbox),
                      "track_entries clips a track as a box: " + name);
  }
  return ok;
}

// The fields frame_metadata reads from a pulled simaai::neat::Sample.
struct TestSample {
  std::string stream_id = "decoder";
  std::int64_t frame_id = 42;
  std::int64_t pts_ns = 1'000'000'000;
  std::int64_t dts_ns = 900'000'000;
  std::int64_t duration_ns = 33'333'333;
  std::int64_t input_seq = 7;
  std::int64_t orig_input_seq = 6;
};

bool test_frame_metadata_copies_the_sample_identity() {
  TestSample sample;
  const auto frame = sima_examples::detection_egress::frame_metadata(sample, 3);
  return expect_true(frame.stream_index == 3 && frame.stream_id == "decoder" &&
                         frame.frame_id == 42 && frame.pts_ns == 1'000'000'000 &&
                         frame.dts_ns == 900'000'000 && frame.duration_ns == 33'333'333 &&
                         frame.input_seq == 7 && frame.orig_input_seq == 6,
                     "frame_metadata copies the sample identity");
}

// tests/scripts/test_rtsp_probe.py covers the Python probe. The C++ probe reads a real stream, so
// the DevKit run checks its size check.
bool test_configured_streams_need_no_probe() {
  const sima_examples::RtspStreamInfo configured{1280, 720, 30};
  // Fully configured streams are not probed, so these URLs are never opened.
  const auto streams = sima_examples::probe_rtsp_streams(
      {"rtsp://unused/a", "rtsp://unused/b", "rtsp://unused/a"}, true, configured);
  bool ok = expect_true(streams.size() == 3, "probe_rtsp_streams returns one entry per URL");
  for (const auto& stream : streams) {
    ok &= expect_true(stream.width == 1280 && stream.height == 720 && stream.fps == 30,
                      "probe_rtsp_streams keeps the configured size and rate");
  }
  return ok;
}

// The C++ config reader's error names the key and the value, as in Python.
bool test_a_value_of_the_wrong_type_names_its_key() {
  const fs::path path =
      fs::temp_directory_path() / "high-density-multi-stream-object-detector-wrong-type.yaml";
  std::ofstream(path) << "inference:\n  max_detections: many\n  min_score: high\n";
  const auto config = sima_examples::Config::load(path);
  const auto error = [](const auto& read) {
    try {
      read();
    } catch (const std::exception& e) {
      return std::string(e.what());
    }
    return std::string("no error");
  };
  const std::string integer = error([&] { (void)config.integer("inference.max_detections"); });
  const std::string number = error([&] { (void)config.number("inference.min_score"); });
  fs::remove(path);
  bool ok = expect_true(integer == "inference.max_detections must be an integer, got 'many'",
                        "a wrong integer names its key: " + integer);
  ok &= expect_true(number == "inference.min_score must be a number, got 'high'",
                    "a wrong number names its key: " + number);
  return ok;
}

// The checks the application leaves to its config: the values it reads are usable.
bool test_shipped_profiles_load() {
  const fs::path common_dir =
      "examples/object-detection/high-density-multi-stream-object-detector/src/common";
  const std::vector<std::tuple<std::string, int, int>> profiles{
      {"config.yaml", 20, 16},
      {"config-30x720p20fps.yaml", 30, -1},
      {"config-60x720p10fps.yaml", 60, 1}};
  bool ok = true;
  for (const auto& [filename, streams, run_depth] : profiles) {
    const auto config = sima_examples::testing::shipped_config(common_dir / filename);
    const std::string codec = config.string("input.codec");
    ok &= expect_true(static_cast<int>(config.string_list("input.source").size()) == streams,
                      filename + " lists every stream");
    ok &= expect_true(codec == "h264" || codec == "h265", filename + " names a supported codec");
    ok &= expect_true(config.integer("input.width") == 0 && config.integer("input.height") == 0,
                      filename + " reads each stream's frame size");
    ok &= expect_true(config.integer("inference.queue_depth") == run_depth,
                      filename + " sets the intended run queue depth");
    ok &= expect_true(config.integer("inference.max_detections") > 0 &&
                          !config.string("output.insight.host").empty(),
                      filename + " sets usable inference and output values");
  }
  return ok;
}

// 8388608 kB is 8 GiB. The other two values are DevKits', one per SOM.
bool test_floor_follows_the_som_memory() {
  namespace hd = high_density::testing;
  const std::vector<std::pair<std::uint64_t, std::pair<double, double>>> cases{
      {8'388'608, {520.0, 13.0}},
      {8'388'609, {560.0, 14.0}},
      {6'839'664, {520.0, 13.0}},
      {14'042'352, {560.0, 14.0}}};
  bool ok = true;
  for (const auto& [mem_total, floors] : cases) {
    const auto total = hd::mem_total_kb("MemTotal:       " + std::to_string(mem_total) +
                                        " kB\nMemFree:         1048576 kB\n");
    ok &= expect_true(hd::throughput_floors(total) == floors,
                      "MemTotal " + std::to_string(mem_total) + " kB chooses its SOM's floors");
  }
  return ok;
}

bool test_meminfo_without_mem_total_fails() {
  bool ok = true;
  for (const std::string meminfo : {"MemFree: 1048576 kB\n", "MemTotal:\n"}) {
    std::string error;
    try {
      high_density::testing::mem_total_kb(meminfo);
    } catch (const std::runtime_error& caught) {
      error = caught.what();
    }
    ok &= expect_true(error == "/proc/meminfo has no MemTotal value",
                      "meminfo without a MemTotal value fails");
  }
  return ok;
}

bool test_tracker_measures_one_window_after_warmup() {
  using Tracker = high_density::testing::ReceivedMetadataTracker;
  using std::chrono::milliseconds;
  const Tracker::TimePoint zero{};
  Tracker tracker(2, 1, milliseconds(30000), milliseconds(90000), milliseconds(30000), zero);
  tracker.observe(0, "w0", true, zero + milliseconds(500));
  tracker.observe(1, "w1", true, zero + milliseconds(500));
  tracker.start_measurement(zero + milliseconds(1000));
  bool ok = expect_true(!tracker.observe(0, "m0", true, zero + milliseconds(30999)),
                        "the window is still open at 29.999 s");
  ok &= expect_true(tracker.stalled_streams(zero + milliseconds(31000)) ==
                        std::vector<std::size_t>{1},
                    "stream 1 sent nothing for 30 s");
  ok &= expect_true(tracker.observe(1, "m1", true, zero + milliseconds(31000)),
                    "the window closes at 30 s");
  ok &= expect_true(tracker.elapsed_seconds() == 30.0 &&
                        tracker.measured_frames() == std::vector<std::uint64_t>{1, 1},
                    "the window lasts 30 s and counts one frame per stream");
  ok &= expect_true(!tracker.observe(0, "late", true, zero + milliseconds(31500)) &&
                        tracker.measured_frames() == std::vector<std::uint64_t>{1, 1},
                    "a frame after the window is not counted");
  return ok;
}

// The issue's case: every value set but model.path. The run stops at the read of model.path,
// before Core sees the path. The set frame size and rate skip the probe. It runs the example, so
// it runs on the DevKit.
bool test_an_unset_model_path_stops_before_the_model_loads(const std::string& binary) {
  const std::string name = "high-density-multi-stream-object-detector";
  const std::string dir =
      sima_examples::testing::create_test_scratch_dir(name, "test_an_unset_model_path");
  const fs::path config_path = fs::path(dir) / "config.yaml";
  const auto shipped = sima_examples::testing::shipped_config(
      sima_examples::testing::example_common_config_path(name));
  // The writer keeps the shipped scalars, model.path = <model-path> among them.
  sima_examples::testing::write_e2e_config(
      name, config_path,
      {{"input.width", "1280"},
       {"input.height", "720"},
       {"input.fps", "30"},
       {"output.insight.host", shipped.string("output.insight.host")}},
      {{"input.source", shipped.string_list("input.source")}});
  const auto result =
      sima_examples::testing::spawn_and_wait(binary, {"--config", config_path.string()}, 60000);
  sima_examples::testing::remove_dir(dir);
  const std::string& error = result.stderr_text;
  const std::string header = "has unset values:\n";
  const std::string first = "  model.path = <model-path>\n";
  const auto at = error.find(header);
  return expect_true(result.exit_code == 1 && at != std::string::npos &&
                         error.compare(at + header.size(), first.size(), first) == 0 &&
                         error.find("model archive must use .tar.gz") == std::string::npos,
                     "an unset model.path stops the run before the model loads: " + error);
}

} // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "[ERR] usage: " << argv[0] << " <example-binary>\n";
    return 2;
  }
  const std::string binary = argv[1];
  bool ok = true;
  ok &= test_serialize_builds_insight_payload();
  ok &= test_boxes_are_clipped_to_the_frame_before_their_size_is_measured();
  ok &= test_frame_metadata_copies_the_sample_identity();
  ok &= test_configured_streams_need_no_probe();
  ok &= test_a_value_of_the_wrong_type_names_its_key();
  ok &= test_shipped_profiles_load();
  ok &= test_floor_follows_the_som_memory();
  ok &= test_meminfo_without_mem_total_fails();
  ok &= test_tracker_measures_one_window_after_warmup();
  ok &= test_an_unset_model_path_stops_before_the_model_loads(binary);
  return ok ? 0 : 1;
}
