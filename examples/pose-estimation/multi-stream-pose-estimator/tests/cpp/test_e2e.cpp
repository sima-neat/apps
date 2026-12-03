// End-to-end test: two to four RTSP streams reach Insight as video and poses, each stream on its
// own channel. tests/python/test_e2e.py runs the same test in Python.

#include "sima_examples/testing/metadata_json_listener.h"
#include "sima_examples/testing/source_cases.h"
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
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
using namespace sima_examples::testing;

namespace {

constexpr const char* kExampleName = "multi-stream-pose-estimator";
constexpr int kFrames = 60;
const std::vector<std::string> kKeypointNames = {
    "nose",           "left_eye",   "right_eye",   "left_ear",   "right_ear",   "left_shoulder",
    "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hip",
    "right_hip",      "left_knee",  "right_knee",  "left_ankle", "right_ankle"};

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

fs::path write_config(const std::string& output_dir, const std::string& model_path,
                      const std::vector<std::string>& urls, const std::string& codec,
                      int video_port, int metadata_port) {
  return write_e2e_config(kExampleName, fs::path(output_dir).parent_path() / "config.yaml",
                          {{"model.path", model_path},
                           {"input.codec", codec},
                           {"inference.frames", std::to_string(kFrames)},
                           {"output.insight.host", "127.0.0.1"},
                           {"output.insight.video_port_base", std::to_string(video_port)},
                           {"output.insight.metadata_port_base", std::to_string(metadata_port)}},
                          {{"input.source", urls}});
}

// Runs the example with Insight's ports bound; false with a [FAIL] line when the ports could not
// be bound or a metadata datagram was invalid.
bool run_example(const std::string& binary, const fs::path& config_path, int streams,
                 int video_port, int metadata_port, Received& received) {
  MetadataJsonListenerOptions options;
  options.base_port = metadata_port;
  options.num_ports = streams;
  options.metadata_type = "pose-estimation";
  options.data_array_key = "poses";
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
      // Wait up to 200 ms for a datagram, then read every one already queued: a frame with many
      // poses arrives as several chunks.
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

// The poses each stream sent, after checking every pose; empty with a [FAIL] line when a pose
// breaks the README's metadata.
std::optional<std::map<int, int>> sent_poses(const std::vector<MetadataJsonMessage>& messages,
                                             int metadata_port, const std::string& label) {
  std::map<int, int> poses;
  for (const auto& message : messages) {
    const auto payload = nlohmann::json::parse(message.payload);
    const int index = message.port - metadata_port;
    for (const auto& pose : payload.at("data").at("poses")) {
      const double confidence = pose.at("confidence").get<double>();
      const bool box =
          pose.at("bbox").at(2).get<double>() > 0.0 && pose.at("bbox").at(3).get<double>() > 0.0;
      bool keypoints = pose.at("keypoints").size() == kKeypointNames.size();
      for (std::size_t k = 0; keypoints && k < kKeypointNames.size(); ++k) {
        const auto& point = pose.at("keypoints").at(k);
        const double point_confidence = point.at("confidence").get<double>();
        keypoints = point.at("name") == kKeypointNames[k] && point_confidence >= 0.0 &&
                    point_confidence <= 1.0;
      }
      if (pose.at("label") != "person" || pose.contains("id") || confidence < 0.0 ||
          confidence > 1.0 || !box || !keypoints) {
        std::cerr << "[FAIL] " << label << ": unexpected pose " << pose.dump() << "\n";
        return std::nullopt;
      }
    }
    poses[index] += static_cast<int>(payload.at("data").at("poses").size());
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

int run_case(const std::string& binary, const std::string& model_path, std::size_t model_count,
             const MultiStreamSourceCase& source_case) {
  const std::string label = model_case_label(
      "rtsp_" + source_case.codec + "_" +
          std::to_string(std::min<std::size_t>(source_case.urls.size(), 4)) + "_streams",
      model_path, model_count);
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
      write_config(output_dir, model_path, urls, source_case.codec, video_port, metadata_port),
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
  if (static_cast<int>(received.video_streams.size()) != count) {
    std::cerr << "[FAIL] " << label << ": a stream's video did not reach its channel\n";
    return 1;
  }
  // Every frame sends a message, even without poses, so each stream sends kFrames.
  std::map<int, int> per_stream;
  for (const auto& message : received.messages) {
    ++per_stream[message.port - metadata_port];
  }
  for (int index = 0; index < count; ++index) {
    if (per_stream[index] != kFrames) {
      std::cerr << "[FAIL] " << label << ": stream " << index << " sent " << per_stream[index]
                << " pose messages, not " << kFrames << "\n";
      return 1;
    }
  }
  const auto poses = sent_poses(received.messages, metadata_port, label);
  if (!poses) {
    return 1;
  }
  int total = 0;
  for (int index = 0; index < count; ++index) {
    const int stream_poses = poses->count(index) != 0U ? poses->at(index) : 0;
    if (!has(received.result.stdout_text,
             "stream " + std::to_string(index) + ": frames=" + std::to_string(kFrames) +
                 " poses=" + std::to_string(stream_poses),
             label)) {
      return 1;
    }
    total += stream_poses;
  }
  // The test streams show people, so several streams find some; one stream's 60 frames may not.
  if (count > 1 && total == 0) {
    std::cerr << "[FAIL] " << label << ": no frame carried a pose\n";
    return 1;
  }
  std::cout << "[OK] " << label << " sent " << kFrames << " frames on " << count << " streams with "
            << total << " poses\n";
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
  int rc = 0;
  // The scope's model, then its variants when the run asks for them.
  const std::vector<std::string> model_paths =
      available_model_paths(configured_model_paths(kExampleName, models_dir), rc);
  if (model_paths.empty()) {
    return skip_or_fail(
        "YOLO26 Pose model (.tar.gz) not found under SIMANEAT_APPS_TEST_MODELS_DIR");
  }
  const std::vector<std::string> h264_urls = rtsp_h264_urls_from_env();
  for (const std::string& model_path : model_paths) {
    const auto run = [&](const MultiStreamSourceCase& source_case) {
      return run_case(binary, model_path, model_paths.size(), source_case);
    };
    rc |= run_multistream_source_cases("Multi-stream pose estimator",
                                       {{"h264", h264_urls}, {"h265", rtsp_h265_urls_from_env()}},
                                       2, run);
    // One stream takes its own path: Core names its samples after the decoder, not the stream.
    if (!h264_urls.empty()) {
      rc |= run_multistream_source_cases("One-stream pose estimator",
                                         {{"h264", {h264_urls.front()}}}, 1, run);
    }
  }
  return rc;
}
