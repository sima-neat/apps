// End-to-end tests: the MIPI camera reaches Insight as video and, for a detection, segmentation,
// or pose model, as metadata; classification and depth results are printed.
// tests/python/test_e2e.py runs the same tests in Python.
//
// The camera must see a person: COCO's `person` is in both label files, and the pose model finds
// only people.

#include "sima_examples/labels.h"
#include "sima_examples/pose_egress.h"
#include "sima_examples/testing/metadata_json_listener.h"
#include "sima_examples/testing/test_config.h"
#include "sima_examples/testing/test_process.h"

#include <nlohmann/json.hpp>

#include <arpa/inet.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <filesystem>
#include <iostream>
#include <map>
#include <regex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace fs = std::filesystem;
namespace pose_egress = sima_examples::pose_egress;
using namespace sima_examples::testing;

namespace {

constexpr const char* kExampleName = "mipi-multi-model";
constexpr int kFrames = 20;
// 150 results last 5 s at the shipped 30 fps, so at least two result lines print. One line a
// second stays within 30 lines down to 5 results a second; a line for every result is 150.
constexpr int kPrintedFrames = 150;
constexpr int kMaxResultLines = 30;
// VideoSender encodes the camera's frames as H.264: RTP payload type 96.
constexpr int kH264PayloadType = 96;
// Each model ID's package in the models directory, and the thresholds its config comments give.
const std::map<std::string, std::string> kPackages = {
    {"yolo26", "yolo26n_w8a8_mpk.tar.gz"},
    {"yolo26-seg", "yolo26n_seg_w16a16_mpk.tar.gz"},
    {"yolo26-pose", "yolo26n_pose_w16a16_mpk.tar.gz"},
    {"ssd-mobilenet-v2", "ssd_mobilenet_v2_modalix_int8_tess_mla_mpk.tar.gz"},
    {"resnet-50", "resnet_50_w8a8_mpk.tar.gz"},
    {"midas-small", "midas_v21_small_256_mpk.tar.gz"},
};
const std::map<std::string, ConfigScalars> kThresholds = {
    {"yolo26",
     {{"inference.min_score", "0.55"},
      {"inference.nms_iou", "0.45"},
      {"inference.max_detections", "50"}}},
    {"yolo26-seg",
     {{"inference.min_score", "0.55"},
      {"inference.nms_iou", "0.60"},
      {"inference.max_detections", "50"}}},
    {"yolo26-pose",
     {{"inference.min_score", "0.30"},
      {"inference.nms_iou", "0.60"},
      {"inference.max_detections", "50"}}},
    {"ssd-mobilenet-v2",
     {{"inference.min_score", "0.55"},
      {"inference.nms_iou", "0.60"},
      {"inference.max_detections", "100"}}},
};

// The metadata type and data key of each ID that sends metadata, and its label file.
struct MetadataCase {
  std::string model_id;
  std::string type;
  std::string key;
  std::string labels_file; // Empty: the results carry no label from a file.
};
const std::vector<MetadataCase> kMetadataCases = {
    {"yolo26", "object-detection", "objects", "coco80.txt"},
    {"yolo26-seg", "segmentation", "segments", "coco80.txt"},
    {"yolo26-pose", "pose-estimation", "poses", ""},
    {"ssd-mobilenet-v2", "object-detection", "objects", "coco91.txt"},
};
const std::vector<std::pair<std::string, std::string>> kResultLines = {
    {"resnet-50", R"(class_id=\d+ score=-?\d+\.\d{3})"},
    {"midas-small", R"(depth min=-?\d+\.\d{3} max=-?\d+\.\d{3})"},
};

int video_port() {
  return env_int_or_default("SIMANEAT_APPS_TEST_INSIGHT_VIDEO_PORT", 9000);
}

int metadata_port() {
  return env_int_or_default("SIMANEAT_APPS_TEST_INSIGHT_METADATA_PORT", 9100);
}

// Relative to the working directory, the Apps root, as shipped.
fs::path labels_dir() {
  return "support/labels";
}

// The test's config, from the shipped one with the model ID's package, label file, and
// thresholds, then `inference`. The paths take the shipped forms, so the test runs the app's path
// handling. Empty when the package is missing.
fs::path write_config(const std::string& test_name, const std::string& model_id,
                      const ConfigScalars& inference) {
  const char* models_dir = env_or_null("SIMANEAT_APPS_TEST_MODELS_DIR");
  const fs::path package =
      fs::path(models_dir != nullptr ? models_dir : "models") / kPackages.at(model_id);
  if (!fs::is_regular_file(package)) {
    return {};
  }
  const std::string output_dir = create_test_output_dir(kExampleName, test_name);
  if (output_dir.empty()) {
    throw std::runtime_error("cannot create the output folder of " + test_name);
  }
  const fs::path config_dir = fs::path(output_dir).parent_path();
  const std::string path = fs::relative(fs::absolute(package), fs::absolute(config_dir)).string();
  // The app runs in this test's working directory, so only a path joined to the config file finds
  // the model.
  if (fs::exists(path)) {
    throw std::runtime_error("the working directory also finds " + path);
  }
  // This test is the Insight receiver, so the example publishes to loopback.
  ConfigScalars overrides = {
      {"model.id", model_id},
      {"model.path", path},
      {"output.insight.host", "127.0.0.1"},
      {"output.insight.video_port_base", std::to_string(video_port())},
      {"output.insight.metadata_port_base", std::to_string(metadata_port())}};
  for (const auto& metadata : kMetadataCases) {
    if (metadata.model_id == model_id && !metadata.labels_file.empty()) {
      overrides["model.labels"] = (labels_dir() / metadata.labels_file).string();
    }
  }
  if (kThresholds.contains(model_id)) {
    overrides.insert(kThresholds.at(model_id).begin(), kThresholds.at(model_id).end());
  }
  for (const auto& [key, value] : inference) {
    overrides[key] = value;
  }
  return write_e2e_config(kExampleName, config_dir / "config.yaml", overrides);
}

// The Insight video port, bound on loopback; -1 when it could not be bound.
int bind_video_port(int port) {
  const int video = ::socket(AF_INET, SOCK_DGRAM, 0);
  sockaddr_in address{};
  address.sin_family = AF_INET;
  address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  address.sin_port = htons(static_cast<uint16_t>(port));
  if (video < 0 || ::bind(video, reinterpret_cast<sockaddr*>(&address), sizeof(address)) != 0) {
    if (video >= 0) {
      ::close(video);
    }
    return -1;
  }
  return video;
}

// What the example sent, as Insight would receive it.
struct Received {
  ProcessResult result;
  std::vector<MetadataJsonMessage> messages;
  std::vector<unsigned char> packet; // The first video packet.
};

// Runs the example as Insight would receive it: the exit, its output, the metadata messages, and
// the first video packet. With `interrupt`, the example gets SIGINT after the first message.
// Returns why the run could not be judged, or "".
std::string run_example(const std::string& binary, const fs::path& config,
                        const std::string& metadata_type, const std::string& data_key,
                        bool interrupt, Received& received) {
  MetadataJsonListenerOptions options;
  options.base_port = metadata_port();
  options.num_ports = 1;
  options.metadata_type = metadata_type;
  options.data_array_key = data_key;
  MetadataJsonListener listener(options);
  const int video = bind_video_port(video_port());
  if (!listener.ok() || video < 0) {
    if (video >= 0) {
      ::close(video);
    }
    return "could not bind the Insight ports " + listener.error();
  }
  // Read while the example runs, so the socket buffer never drops a message.
  std::atomic<bool> running{true};
  std::atomic<bool> received_one{false};
  std::vector<std::string> errors;
  std::thread reader([&] {
    while (running) {
      // Wait up to 200 ms for a datagram, then read every one already queued: a frame with many
      // segments or poses arrives as several chunks.
      MetadataJsonListenerResult round;
      (void)listener.poll_messages(round, 200);
      listener.read_ready(round);
      received.messages.insert(received.messages.end(), round.messages.begin(),
                               round.messages.end());
      if (!round.error.empty()) {
        errors.push_back(round.error);
      }
      if (!round.messages.empty()) {
        received_one = true;
      }
    }
  });
  received.result = spawn_until(
      binary, {"--config", config.string()}, [&] { return interrupt && received_one; },
      env_int_or_default("SIMANEAT_APPS_TEST_TIMEOUT_MS", 180000));
  running = false;
  reader.join();
  remove_dir(config.parent_path().string());
  const auto rest = listener.drain_pending();
  received.messages.insert(received.messages.end(), rest.messages.begin(), rest.messages.end());
  if (!rest.error.empty()) {
    errors.push_back(rest.error);
  }
  unsigned char packet[65536];
  const auto size = ::recv(video, packet, sizeof(packet), MSG_DONTWAIT);
  if (size > 0) {
    received.packet.assign(packet, packet + size);
  }
  ::close(video);
  return errors.empty() ? "" : "invalid metadata: " + errors.front();
}

std::string h264_video_problem(const std::vector<unsigned char>& packet) {
  if (!(packet.size() > 12U && (packet[0] >> 6) == 2)) {
    return "no RTP video reached Insight";
  }
  return (packet[1] & 0x7F) == kH264PayloadType ? "" : "the video is not H.264";
}

// Why `entry` is not a result the model can send, or "" when it is.
std::string entry_problem(const MetadataCase& metadata, const nlohmann::json& entry,
                          const std::set<std::string>& labels) {
  const double min_score = std::stod(kThresholds.at(metadata.model_id).at("inference.min_score"));
  if (entry.at("confidence").get<double>() < min_score) {
    return "confidence below inference.min_score";
  }
  if (metadata.type == "pose-estimation") {
    const auto& keypoints = entry.at("keypoints");
    bool names = keypoints.size() == pose_egress::kCocoKeypointNames.size();
    for (std::size_t k = 0; names && k < keypoints.size(); ++k) {
      names = keypoints[k].at("name") == pose_egress::kCocoKeypointNames[k];
    }
    return names ? "" : "not the 17 COCO keypoints";
  }
  // coco91.txt names its unused class IDs N/A, which no COCO object has.
  const std::string label = entry.at("label").get<std::string>();
  if (labels.count(label) == 0U || label == "N/A") {
    return "label not a class of the label file";
  }
  if (metadata.type == "segmentation" &&
      (entry.at("mask_format") != "polygon" || entry.at("mask").size() < 3U)) {
    return "mask not a polygon of three or more points";
  }
  return "";
}

// Empty when every message has a timestamp and a frame ID above the one before, every entry is
// one the model can send, and some entry is a person, else the problem.
std::string messages_problem(const MetadataCase& metadata,
                             const std::vector<MetadataJsonMessage>& messages) {
  std::set<std::string> labels;
  if (!metadata.labels_file.empty()) {
    const auto list = sima_examples::load_labels(labels_dir() / metadata.labels_file);
    labels.insert(list.begin(), list.end());
  }
  long long previous_frame_id = -1;
  bool person = false;
  for (const auto& message : messages) {
    if (message.timestamp_ms < 0) {
      return "a message without a timestamp";
    }
    if (message.frame_id.empty()) {
      return "a message without a frame ID";
    }
    const long long frame_id = std::stoll(message.frame_id);
    if (frame_id <= previous_frame_id) {
      return "frame IDs out of order: " + message.frame_id + " after " +
             std::to_string(previous_frame_id);
    }
    previous_frame_id = frame_id;
    // A named payload: a range-for over parse(...).at(...) would iterate a destroyed temporary.
    const nlohmann::json payload = nlohmann::json::parse(message.payload);
    for (const auto& entry : payload.at("data").at(metadata.key)) {
      if (const std::string problem = entry_problem(metadata, entry, labels); !problem.empty()) {
        return problem + ": " + entry.dump();
      }
      person = person || entry.at("label") == "person";
    }
  }
  return person ? "" : "no " + metadata.key + " labelled person; is a person in view?";
}

// Prints the test's verdict; returns 0 when it passed, else 1.
int report(const std::string& test_name, const std::string& problem, const ProcessResult& result) {
  if (!problem.empty()) {
    std::cerr << "[FAIL] " << test_name << ": " << problem << "\nstdout:\n"
              << result.stdout_text << "\nstderr:\n"
              << result.stderr_text << "\n";
    return 1;
  }
  std::cout << "[OK] " << test_name << "\n";
  return 0;
}

int test_sends_video_and_metadata(const std::string& binary, const MetadataCase& metadata) {
  const std::string name = "test_sends_video_and_metadata_" + metadata.model_id;
  const fs::path config =
      write_config(name, metadata.model_id, {{"inference.frames", std::to_string(kFrames)}});
  if (config.empty()) {
    return skip_or_fail("missing model package: " + kPackages.at(metadata.model_id));
  }
  Received received;
  std::string problem =
      run_example(binary, config, metadata.type, metadata.key, /*interrupt=*/false, received);
  if (problem.empty()) {
    problem = exit_problem(received.result);
  }
  if (problem.empty() &&
      received.result.stdout_text.find("mipi-multi-model " + metadata.model_id + ": sent " +
                                       std::to_string(kFrames) + " results to Insight") ==
          std::string::npos) {
    problem = "the output lacks the closing line";
  }
  if (problem.empty()) {
    problem = h264_video_problem(received.packet);
  }
  // Every result sends one message, even with nothing found.
  if (problem.empty() && received.messages.size() != static_cast<std::size_t>(kFrames)) {
    problem = "sent " + std::to_string(received.messages.size()) + " messages, not " +
              std::to_string(kFrames);
  }
  if (problem.empty()) {
    problem = messages_problem(metadata, received.messages);
  }
  return report(name, problem, received.result);
}

int test_sends_video_and_prints_results(const std::string& binary, const std::string& model_id,
                                        const std::string& result_line) {
  const std::string name = "test_sends_video_and_prints_results_" + model_id;
  const fs::path config =
      write_config(name, model_id, {{"inference.frames", std::to_string(kPrintedFrames)}});
  if (config.empty()) {
    return skip_or_fail("missing model package: " + kPackages.at(model_id));
  }
  Received received;
  std::string problem =
      run_example(binary, config, "object-detection", "objects", /*interrupt=*/false, received);
  if (problem.empty()) {
    problem = exit_problem(received.result);
  }
  const std::string& stdout_text = received.result.stdout_text;
  if (problem.empty() &&
      stdout_text.find("mipi-multi-model " + model_id + ": processed " +
                       std::to_string(kPrintedFrames) + " results") == std::string::npos) {
    problem = "the output lacks the closing line";
  }
  int lines = 0;
  std::istringstream stdout_lines(stdout_text);
  for (std::string line; std::getline(stdout_lines, line);) {
    lines += std::regex_match(line, std::regex(result_line)) ? 1 : 0;
  }
  if (problem.empty() && (lines < 2 || lines > kMaxResultLines)) {
    problem = "printed " + std::to_string(lines) + " result lines";
  }
  if (problem.empty()) {
    problem = h264_video_problem(received.packet);
  }
  if (problem.empty() && !received.messages.empty()) {
    problem = "classification and depth results are printed, not sent";
  }
  return report(name, problem, received.result);
}

int test_min_score_near_one_sends_empty_results(const std::string& binary) {
  const std::string name = "test_min_score_near_one_sends_empty_results";
  // The highest min_score Core takes: its box decode rejects 1 when it builds the model.
  const fs::path config = write_config(
      name, "yolo26",
      {{"inference.frames", std::to_string(kFrames)}, {"inference.min_score", "0.999"}});
  if (config.empty()) {
    return skip_or_fail("missing model package: " + kPackages.at("yolo26"));
  }
  Received received;
  std::string problem =
      run_example(binary, config, "object-detection", "objects", /*interrupt=*/false, received);
  if (problem.empty()) {
    problem = exit_problem(received.result);
  }
  if (problem.empty() && received.messages.size() != static_cast<std::size_t>(kFrames)) {
    problem = "sent " + std::to_string(received.messages.size()) + " messages, not " +
              std::to_string(kFrames);
  }
  if (problem.empty() &&
      std::any_of(received.messages.begin(), received.messages.end(),
                  [](const MetadataJsonMessage& message) { return message.object_count != 0; })) {
    problem = "a box passed min_score 0.999";
  }
  return report(name, problem, received.result);
}

int test_sigint_stops_the_run_cleanly(const std::string& binary) {
  const std::string name = "test_sigint_stops_the_run_cleanly";
  const fs::path config = write_config(name, "yolo26", {{"inference.frames", "0"}});
  if (config.empty()) {
    return skip_or_fail("missing model package: " + kPackages.at("yolo26"));
  }
  Received received;
  std::string problem =
      run_example(binary, config, "object-detection", "objects", /*interrupt=*/true, received);
  if (problem.empty() && received.messages.empty()) {
    problem = "no metadata before the stop";
  }
  if (problem.empty()) {
    problem = exit_problem(received.result);
  }
  // exit_problem also accepts 130, the shell's code for a SIGINT exit; the example returns 0.
  if (problem.empty() && received.result.exit_code != 0) {
    problem = "exit code " + std::to_string(received.result.exit_code);
  }
  if (problem.empty() &&
      !std::regex_search(
          received.result.stdout_text,
          std::regex(R"(mipi-multi-model yolo26: sent [1-9]\d* results to Insight)"))) {
    problem = "the output lacks the closing line";
  }
  return report(name, problem, received.result);
}

} // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "[ERR] usage: " << argv[0] << " <example-binary>\n";
    return 2;
  }
  const std::string binary = argv[1];
  std::vector<int> codes;
  for (const auto& metadata : kMetadataCases) {
    codes.push_back(test_sends_video_and_metadata(binary, metadata));
  }
  for (const auto& [model_id, result_line] : kResultLines) {
    codes.push_back(test_sends_video_and_prints_results(binary, model_id, result_line));
  }
  codes.push_back(test_min_score_near_one_sends_empty_results(binary));
  codes.push_back(test_sigint_stops_the_run_cleanly(binary));
  if (std::find(codes.begin(), codes.end(), 1) != codes.end()) {
    return 1;
  }
  // A test whose package is missing was skipped; the suite is skipped when every test was.
  return std::all_of(codes.begin(), codes.end(), [](int code) { return code == kSkipCode; })
             ? kSkipCode
             : 0;
}
