// End-to-end test: one to four RTSP streams reach Insight as video, 2D landmarks, and the 3D
// world view, each on its own channel. tests/python/test_e2e.py runs the same test in Python.

#include "sima_examples/testing/metadata_json_listener.h"
#include "sima_examples/testing/source_cases.h"
#include "sima_examples/testing/test_config.h"
#include "sima_examples/testing/test_process.h"

#include <nlohmann/json.hpp>

#include <arpa/inet.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <filesystem>
#include <iostream>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace fs = std::filesystem;
using namespace sima_examples::testing;

namespace {

constexpr const char* kExampleName = "multi-stream-blazepose3d";
constexpr const char* kDetector = "yolo26m_w8a8_mpk.tar.gz";
constexpr const char* kBlazePose = "blazepose_ghum_heavy_w16a16_mpk.tar.gz";
constexpr int kFrames = 60;
constexpr double kMinScore = 0.30;          // The shipped inference.min_score.
constexpr double kPresenceThreshold = 0.50; // The shipped app.presence_threshold.
const std::vector<std::string> kLandmarkNames = {
    "nose",        "left_eye_inner",  "left_eye",        "left_eye_outer", "right_eye_inner",
    "right_eye",   "right_eye_outer", "left_ear",        "right_ear",      "mouth_left",
    "mouth_right", "left_shoulder",   "right_shoulder",  "left_elbow",     "right_elbow",
    "left_wrist",  "right_wrist",     "left_pinky",      "right_pinky",    "left_index",
    "right_index", "left_thumb",      "right_thumb",     "left_hip",       "right_hip",
    "left_knee",   "right_knee",      "left_ankle",      "right_ankle",    "left_heel",
    "right_heel",  "left_foot_index", "right_foot_index"};

std::vector<std::string> names(const nlohmann::json& points) {
  std::vector<std::string> found;
  for (const auto& point : points) {
    found.push_back(point.at("name").get<std::string>());
  }
  return found;
}

// Why one sent pose breaks the README's metadata, or an empty string.
std::string pose_problem(const nlohmann::json& pose) {
  if (names(pose.at("keypoints")) != kLandmarkNames) {
    return "keypoints are not the 33 named body landmarks";
  }
  if (names(pose.at("world_keypoints")) != kLandmarkNames) {
    return "world_keypoints are not the 33 named body landmarks";
  }
  for (const auto& point : pose.at("keypoints")) {
    const double confidence = point.at("confidence").get<double>();
    if (confidence < 0.0 || confidence > 1.0) {
      return "a landmark confidence is outside 0 to 1";
    }
  }
  const double presence = pose.at("presence").get<double>();
  if (presence < kPresenceThreshold || presence > 1.0) {
    return "presence is below app.presence_threshold";
  }
  const double confidence = pose.at("confidence").get<double>();
  if (confidence < kMinScore || confidence > 1.0) {
    return "person confidence is below inference.min_score";
  }
  if (pose.at("bbox").at(2).get<int>() <= 0 || pose.at("bbox").at(3).get<int>() <= 0) {
    return "bbox is empty";
  }
  return "";
}

// Binds the Insight video ports; each socket reports whether an RTP packet arrived.
std::vector<int> bind_video_ports(int base_port, int count) {
  std::vector<int> sockets;
  for (int index = 0; index < count; ++index) {
    const int video = ::socket(AF_INET, SOCK_DGRAM, 0);
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    address.sin_port = htons(static_cast<uint16_t>(base_port + index));
    if (video < 0 || ::bind(video, reinterpret_cast<sockaddr*>(&address), sizeof(address)) != 0) {
      for (int open : sockets) {
        ::close(open);
      }
      return {};
    }
    sockets.push_back(video);
  }
  return sockets;
}

bool received_rtp(int video) {
  unsigned char packet[65536];
  const auto size = ::recv(video, packet, sizeof(packet), MSG_DONTWAIT);
  return size > 12 && (packet[0] >> 6) == 2;
}

// What the example sent, as Insight would receive it.
struct Received {
  ProcessResult result;
  std::vector<MetadataJsonMessage> messages;
  std::set<int> video_streams;
};

fs::path write_config(const std::string& output_dir, const std::string& models_dir,
                      const std::vector<std::string>& urls, const std::string& codec,
                      int video_port, int metadata_port) {
  return write_e2e_config(kExampleName, fs::path(output_dir).parent_path() / "config.yaml",
                          {{"input.codec", codec},
                           {"inference.frames", std::to_string(kFrames)},
                           {"output.insight.host", "127.0.0.1"},
                           {"output.insight.video_port_base", std::to_string(video_port)},
                           {"output.insight.metadata_port_base", std::to_string(metadata_port)}},
                          {{"input.source", urls}},
                          {{"model",
                            {{{"id", "detector"}, {"path", models_dir + "/" + kDetector}},
                             {{"id", "pose"}, {"path", models_dir + "/" + kBlazePose}}}}});
}

// Runs the example with Insight's ports bound; false with a [FAIL] line when the ports could not
// be bound or a metadata datagram was invalid.
bool run_example(const std::string& binary, const fs::path& config_path, int streams,
                 int video_port, int metadata_port, Received& received) {
  MetadataJsonListenerOptions options;
  options.base_port = metadata_port;
  options.num_ports = streams;
  options.contracts = {{"pose-estimation", "poses", 0},
                       {"auxiliary-visualization", "payload.poses", 0}};
  MetadataJsonListener listener(options);
  const std::vector<int> videos = bind_video_ports(video_port, streams);
  if (!listener.ok() || videos.empty()) {
    std::cerr << "[FAIL] could not bind the Insight ports " << listener.error() << "\n";
    return false;
  }
  // Read while the example runs, so the socket buffers never drop a message.
  std::atomic<bool> running{true};
  std::vector<std::string> errors;
  std::thread reader([&] {
    while (running) {
      // Wait up to 200 ms for a datagram, then read every one already queued: a frame's poses
      // arrive as several chunks.
      MetadataJsonListenerResult round;
      (void)listener.poll_messages(round, 200);
      listener.read_ready(round);
      received.messages.insert(received.messages.end(), round.messages.begin(),
                               round.messages.end());
      if (!round.error.empty()) {
        errors.push_back(round.error);
      }
    }
  });
  received.result = spawn_and_wait(binary, {"--config", config_path.string()},
                                   env_int_or_default("SIMANEAT_APPS_TEST_TIMEOUT_MS", 180000));
  running = false;
  reader.join();
  const auto rest = listener.drain_pending();
  received.messages.insert(received.messages.end(), rest.messages.begin(), rest.messages.end());
  if (!rest.error.empty()) {
    errors.push_back(rest.error);
  }
  for (int index = 0; index < streams; ++index) {
    if (received_rtp(videos[static_cast<std::size_t>(index)])) {
      received.video_streams.insert(index);
    }
    ::close(videos[static_cast<std::size_t>(index)]);
  }
  if (!errors.empty()) {
    std::cerr << "[FAIL] invalid metadata: " << errors.front() << "\nstderr:\n"
              << received.result.stderr_text << "\n";
    return false;
  }
  return true;
}

// The poses each stream sent, after checking every frame's two messages; empty with a [FAIL]
// line when a message breaks the README's metadata.
std::optional<std::map<int, int>> sent_poses(const std::vector<MetadataJsonMessage>& messages,
                                             int metadata_port, const std::string& label) {
  std::map<std::pair<int, std::string>, std::map<std::string, nlohmann::json>> frames;
  for (const auto& message : messages) {
    frames[{message.port, message.frame_id}][message.metadata_type] =
        nlohmann::json::parse(message.payload);
  }
  std::map<int, int> poses;
  for (const auto& [frame, pair] : frames) {
    if (pair.size() != 2U) {
      std::cerr << "[FAIL] " << label << ": frame " << frame.second << " on port " << frame.first
                << " lacks one of its two messages\n";
      return std::nullopt;
    }
    const auto& overlay = pair.at("pose-estimation");
    const auto& view = pair.at("auxiliary-visualization");
    const std::string stream = "stream" + std::to_string(frame.first - metadata_port);
    if (overlay.at("timestamp") != view.at("timestamp") ||
        overlay.at("data").at("stream_id") != stream || view.at("data").at("stream_id") != stream ||
        view.at("data").at("renderer") != "blazepose-3d") {
      std::cerr << "[FAIL] " << label << ": frame " << frame.second
                << " has mismatched messages or stream IDs\n";
      return std::nullopt;
    }
    nlohmann::json world = nlohmann::json::array();
    for (const auto& pose : overlay.at("data").at("poses")) {
      const std::string problem = pose_problem(pose);
      if (!problem.empty()) {
        std::cerr << "[FAIL] " << label << ": " << problem << ": " << pose.dump() << "\n";
        return std::nullopt;
      }
      world.push_back({{"id", pose.at("id")},
                       {"presence", pose.at("presence")},
                       {"keypoints", pose.at("world_keypoints")}});
    }
    if (view.at("data").at("payload").at("poses") != world) {
      std::cerr << "[FAIL] " << label << ": the world view does not repeat the world landmarks\n";
      return std::nullopt;
    }
    poses[frame.first - metadata_port] += static_cast<int>(world.size());
  }
  return poses;
}

bool has(const std::string& text, const std::string& part, const std::string& label) {
  if (text.find(part) == std::string::npos) {
    std::cerr << "[FAIL] " << label << ": output lacks '" << part << "'\n" << text << "\n";
    return false;
  }
  return true;
}

int run_case(const std::string& binary, const std::string& models_dir,
             const MultiStreamSourceCase& source_case) {
  const std::string label = "rtsp_" + source_case.codec;
  const std::vector<std::string> urls(source_case.urls.begin(),
                                      source_case.urls.begin() +
                                          std::min<std::size_t>(source_case.urls.size(), 4));
  const int count = static_cast<int>(urls.size());
  const std::string output_dir = create_test_output_dir(kExampleName, "test_" + label);
  if (output_dir.empty()) {
    return 1;
  }
  // This test is the Insight receiver, so the example publishes to loopback.
  const int video_port = env_int_or_default("SIMANEAT_APPS_TEST_INSIGHT_VIDEO_PORT", 9000);
  const int metadata_port = env_int_or_default("SIMANEAT_APPS_TEST_INSIGHT_METADATA_PORT", 9100);
  Received received;
  const bool ran = run_example(
      binary,
      write_config(output_dir, models_dir, urls, source_case.codec, video_port, metadata_port),
      count, video_port, metadata_port, received);
  remove_dir(output_dir);
  if (!ran) {
    return 1;
  }
  if (!exit_problem(received.result).empty()) {
    std::cerr << "[FAIL] " << label << ": " << exit_problem(received.result) << "\nstdout:\n"
              << received.result.stdout_text << "\nstderr:\n"
              << received.result.stderr_text << "\n";
    return 1;
  }
  for (int index = 0; index < count; ++index) {
    if (!has(received.result.stdout_text,
             "stream " + std::to_string(index) + ": frames=" + std::to_string(kFrames), label)) {
      return 1;
    }
  }
  if (static_cast<int>(received.video_streams.size()) != count) {
    std::cerr << "[FAIL] " << label << ": a stream's video did not reach its channel\n";
    return 1;
  }
  const auto poses = sent_poses(received.messages, metadata_port, label);
  if (!poses) {
    return 1;
  }
  int total = 0;
  for (const auto& [stream, count_of_stream] : *poses) {
    total += count_of_stream;
  }
  if (static_cast<int>(poses->size()) != count) {
    std::cerr << "[FAIL] " << label << ": a stream's landmarks did not reach its channel\n";
    return 1;
  }
  // The test streams show people, so the example finds some.
  if (total == 0) {
    std::cerr << "[FAIL] " << label << ": no frame carried a pose\n";
    return 1;
  }
  std::cout << "[OK] " << label << " sent " << kFrames << " frames on " << count << " streams with "
            << total << " poses\n";
  return 0;
}

int run_dropped_camera_case(const std::string& binary, const std::string& models_dir,
                            const std::string& url) {
  const std::string label = "a camera that never answers";
  const std::string output_dir = create_test_output_dir(kExampleName, "test_dropped_camera");
  if (output_dir.empty()) {
    return 1;
  }
  const int video_port = env_int_or_default("SIMANEAT_APPS_TEST_INSIGHT_VIDEO_PORT", 9000);
  const int metadata_port = env_int_or_default("SIMANEAT_APPS_TEST_INSIGHT_METADATA_PORT", 9100);
  // Nothing listens on port 1, so the second camera fails at once.
  Received received;
  const bool ran =
      run_example(binary,
                  write_config(output_dir, models_dir, {url, "rtsp://127.0.0.1:1/no-camera"},
                               "h264", video_port, metadata_port),
                  2, video_port, metadata_port, received);
  remove_dir(output_dir);
  if (!ran) {
    return 1;
  }
  if (!exit_problem(received.result).empty()) {
    std::cerr << "[FAIL] " << label << ": " << exit_problem(received.result) << "\nstderr:\n"
              << received.result.stderr_text << "\n";
    return 1;
  }
  const auto poses = sent_poses(received.messages, metadata_port, label);
  if (!has(received.result.stderr_text, "[warn] stream 1 stopped", label) ||
      !has(received.result.stdout_text, "stream 0: frames=" + std::to_string(kFrames), label) ||
      !has(received.result.stdout_text, "stream 1: frames=0", label) || !poses) {
    return 1;
  }
  if (received.video_streams != std::set<int>{0} || poses->size() != 1U || !poses->count(0)) {
    std::cerr << "[FAIL] " << label << ": only stream 0 should reach Insight\n";
    return 1;
  }
  std::cout << "[OK] " << label << " stops only itself\n";
  return 0;
}

} // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "[ERR] usage: " << argv[0] << " <example-binary>\n";
    return 2;
  }
  const std::string binary = argv[1];
  const char* models_dir_raw = env_or_null("SIMANEAT_APPS_TEST_MODELS_DIR");
  // Absolute, because the example resolves a relative model path from its config's folder.
  const std::string models_dir =
      fs::absolute(models_dir_raw != nullptr ? models_dir_raw : "models").string();
  if (!fs::is_regular_file(fs::path(models_dir) / kDetector) ||
      !fs::is_regular_file(fs::path(models_dir) / kBlazePose)) {
    return skip_or_fail(std::string(kDetector) + " and " + kBlazePose +
                        " not found under SIMANEAT_APPS_TEST_MODELS_DIR");
  }
  const int cases_rc = run_multistream_source_cases(
      "Multi-stream BlazePose 3D",
      {{"h264", rtsp_h264_urls_from_env()}, {"h265", rtsp_h265_urls_from_env()}}, 1,
      [&](const MultiStreamSourceCase& source_case) {
        return run_case(binary, models_dir, source_case);
      });
  const auto h264_urls = rtsp_h264_urls_from_env();
  if (h264_urls.empty()) {
    return cases_rc;
  }
  return run_dropped_camera_case(binary, models_dir, h264_urls.front()) != 0 ? 1 : cases_rc;
}
