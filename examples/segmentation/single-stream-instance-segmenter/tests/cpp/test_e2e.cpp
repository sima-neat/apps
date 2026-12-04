// End-to-end test: one RTSP stream reaches Insight as video and segmentation outlines.
// tests/python/test_e2e.py runs the same test in Python.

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
#include <fstream>
#include <iostream>
#include <map>
#include <regex>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
using namespace sima_examples::testing;

namespace {

constexpr const char* kExampleName = "single-stream-instance-segmenter";
constexpr int kFrames = 40;
// Low enough that the smaller packages find objects in the test streams.
constexpr double kMinScore = 0.25;
// VideoSender forwards the stream as received: RTP H.264 (96), H.265 (98), or JPEG (26).
const std::map<std::string, int> kPayloadTypes = {{"h264", 96}, {"h265", 98}, {"mjpeg", 26}};

std::set<std::string> coco_labels() {
  std::set<std::string> labels;
  std::ifstream file("support/labels/coco80.txt");
  for (std::string line; std::getline(file, line);) {
    labels.insert(line);
  }
  return labels;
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

// Runs the example with Insight's ports bound; false with a [FAIL] line when the ports could not
// be bound or a metadata datagram was invalid.
bool run_example(const std::string& binary, const fs::path& config_path, int video_port,
                 int metadata_port, Received& received) {
  MetadataJsonListenerOptions options;
  options.base_port = metadata_port;
  options.num_ports = 1;
  options.metadata_type = "segmentation";
  options.data_array_key = "segments";
  MetadataJsonListener listener(options);
  const int video = bind_video_port(video_port);
  if (!listener.ok() || video < 0) {
    std::cerr << "[FAIL] could not bind the Insight ports " << listener.error() << "\n";
    if (video >= 0) {
      ::close(video);
    }
    return false;
  }
  // Read while the example runs, so the socket buffer never drops a message.
  std::atomic<bool> running{true};
  std::vector<std::string> errors;
  std::thread reader([&] {
    while (running) {
      // Wait up to 200 ms for a datagram, then read every one already queued: a frame with many
      // segments arrives as several chunks.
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
  unsigned char packet[65536];
  const auto size = ::recv(video, packet, sizeof(packet), MSG_DONTWAIT);
  if (size > 0) {
    received.packet.assign(packet, packet + size);
  }
  ::close(video);
  if (!errors.empty()) {
    std::cerr << "[FAIL] invalid metadata: " << errors.front() << "\nstderr:\n"
              << received.result.stderr_text << "\n";
    return false;
  }
  return true;
}

// Empty when every segment is valid, else the problem. `frame_width` is the stream's width.
std::string segments_problem(const std::vector<MetadataJsonMessage>& messages, int frame_width) {
  static const std::set<std::string> labels = coco_labels();
  int count = 0;
  int right_edge = 0;
  long long last_frame = -1;
  for (const auto& message : messages) {
    const long long frame = std::stoll(message.frame_id);
    if (frame <= last_frame) {
      return "frame " + message.frame_id + " does not follow frame " + std::to_string(last_frame);
    }
    last_frame = frame;
    // A named payload: a range-for over parse(...).at(...) would iterate a destroyed temporary.
    const nlohmann::json payload = nlohmann::json::parse(message.payload);
    for (const auto& segment : payload.at("data").at("segments")) {
      const double confidence = segment.at("confidence").get<double>();
      const auto& bbox = segment.at("bbox");
      const int x = bbox.at(0).get<int>();
      const int y = bbox.at(1).get<int>();
      const int width = bbox.at(2).get<int>();
      const int height = bbox.at(3).get<int>();
      bool inside = width > 0 && height > 0;
      // The outline lies inside its box, in frame pixels.
      for (const auto& point : segment.at("mask")) {
        const int px = point.at(0).get<int>();
        const int py = point.at(1).get<int>();
        inside = inside && px >= x && px < x + width && py >= y && py < y + height;
      }
      if (labels.count(segment.at("label").get<std::string>()) == 0U || confidence < kMinScore ||
          confidence > 1.0 || segment.at("mask_format") != "polygon" ||
          segment.at("mask").size() < 3U || !inside) {
        return "unexpected segment " + segment.dump();
      }
      ++count;
      right_edge = std::max(right_edge, x + width);
    }
  }
  // The test streams show people, so the example segments some.
  if (count == 0) {
    return "no frame carried a segment";
  }
  // The test streams show cars across the frame, so boxes reach past 60% of its width.
  return right_edge * 10 > frame_width * 6 ? "" : "boxes stop short";
}

int run_case(const std::string& binary, const std::string& model_path,
             const StreamSourceCase& source_case, const std::string& url,
             const std::string& label) {
  const std::string output_dir = create_test_output_dir(kExampleName, "test_" + label);
  if (output_dir.empty()) {
    return 1;
  }
  // This test is the Insight receiver, so the example publishes to loopback.
  const int video_port = env_int_or_default("SIMANEAT_APPS_TEST_INSIGHT_VIDEO_PORT", 9000);
  const int metadata_port = env_int_or_default("SIMANEAT_APPS_TEST_INSIGHT_METADATA_PORT", 9100);
  const fs::path config =
      write_e2e_config(kExampleName, fs::path(output_dir).parent_path() / (label + ".yaml"),
                       {{"model.path", model_path},
                        {"input.source", url},
                        {"input.codec", source_case.codec},
                        {"inference.frames", std::to_string(kFrames)},
                        {"inference.min_score", std::to_string(kMinScore)},
                        {"output.insight.host", "127.0.0.1"},
                        {"output.insight.video_port_base", std::to_string(video_port)},
                        {"output.insight.metadata_port_base", std::to_string(metadata_port)}});
  Received received;
  const bool ran = run_example(binary, config, video_port, metadata_port, received);
  remove_dir(output_dir);
  if (!ran) {
    return 1;
  }
  const std::string& stdout_text = received.result.stdout_text;
  std::string problem = exit_problem(received.result);
  if (problem.empty() && stdout_text.find("sent " + std::to_string(kFrames) +
                                          " results to Insight") == std::string::npos) {
    problem = "the output lacks the closing line";
  }
  if (problem.empty() && !(received.packet.size() > 12U && (received.packet[0] >> 6) == 2)) {
    problem = "no RTP video reached Insight";
  }
  if (problem.empty() && (received.packet[1] & 0x7F) != kPayloadTypes.at(source_case.codec)) {
    problem = "the video is not the stream as received";
  }
  // Every result sends one message, even without segments.
  if (problem.empty() && static_cast<int>(received.messages.size()) != kFrames) {
    problem = "sent " + std::to_string(received.messages.size()) + " messages, not " +
              std::to_string(kFrames);
  }
  std::smatch size;
  if (problem.empty() && !std::regex_search(stdout_text, size, std::regex(R"(\((\d+)x\d+@)"))) {
    problem = "the startup line lacks the frame size";
  }
  if (problem.empty()) {
    problem = segments_problem(received.messages, std::stoi(size[1].str()));
  }
  if (!problem.empty()) {
    std::cerr << "[FAIL] " << label << ": " << problem << "\nstdout:\n"
              << stdout_text << "\nstderr:\n"
              << received.result.stderr_text << "\n";
    return 1;
  }
  std::cout << "[OK] " << label << " sent " << kFrames << " results\n";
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
  // Absolute, because the example resolves a relative model.path from its config's folder.
  const std::string models_dir =
      fs::absolute(models_dir_raw != nullptr ? models_dir_raw : "models").string();
  int rc = 0;
  const std::vector<std::string> model_paths =
      available_model_paths(configured_model_paths(kExampleName, models_dir), rc);
  if (model_paths.empty()) {
    return skip_or_fail("configured segmentation model not found under "
                        "SIMANEAT_APPS_TEST_MODELS_DIR");
  }
  const int cases_rc = run_single_stream_source_cases(
      "Single-stream instance segmenter",
      {
          {"rtsp_h264", "SIMANEAT_TEST_RTSP_H264_URL", "rtsp", "h264", 0, true},
          {"rtsp_h265", "SIMANEAT_TEST_RTSP_H265_URL", "rtsp", "h265", 0, true},
          {"rtsp_mjpeg", "SIMANEAT_TEST_RTSP_MJPEG_URL", "rtsp", "mjpeg", 0, true},
      },
      [&](const StreamSourceCase& source_case, const std::string& url) {
        int case_rc = 0;
        for (const std::string& model_path : model_paths) {
          if (run_case(binary, model_path, source_case, url,
                       model_case_label(source_case.name, model_path, model_paths.size())) != 0) {
            case_rc = 1;
          }
        }
        return case_rc;
      });
  return rc != 0 ? 1 : cases_rc;
}
