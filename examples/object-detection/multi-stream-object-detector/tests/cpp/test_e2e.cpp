// End-to-end tests: RTSP streams reach Insight as video and detection metadata, each on its own
// channel. tests/python/test_e2e.py runs the same checks in Python.
#include "sima_examples/rtsp_probe.h"
#include "sima_examples/testing/metadata_json_listener.h"
#include "sima_examples/testing/source_cases.h"
#include "sima_examples/testing/test_config.h"
#include "sima_examples/testing/test_process.h"

#include <nlohmann/json.hpp>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <regex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
using namespace sima_examples::testing;

namespace {

constexpr const char* kExampleName = "multi-stream-object-detector";
constexpr int kFrames = 150;
// Above the shipped 0.30, so the boxes show that the example applies inference.min_score.
constexpr double kMinScore = 0.4;
// The box and rate checks run on the suite's model only. The w16a16 variants run slower.
constexpr const char* kDefaultModel = "yolo26m_w8a8_mpk.tar.gz";
// Each stream's results per second with the suite's model: 80% of a 25 fps source.
constexpr double kMinStreamFps = 20.0;
// inference.max_detections in the configured case.
constexpr int kMaxDetections = 3;

using Clock = std::chrono::steady_clock;

// RTP payload types: H.264 96 and H.265 98.
int payload_type(const std::string& codec) {
  return codec == "h264" ? 96 : 98;
}

std::string regex_escape(const std::string& text) {
  static const std::regex special(R"([.^$|()\[\]{}*+?\\])");
  return std::regex_replace(text, special, R"(\$&)");
}

std::set<std::string> read_labels() {
  std::set<std::string> labels;
  // The tests run from the apps root, where the shipped model.labels path starts too.
  std::ifstream input("support/labels/coco80.txt");
  for (std::string line; std::getline(input, line);) {
    if (!line.empty()) {
      labels.insert(line);
    }
  }
  return labels;
}

// Receives one stream's video and keeps each packet's RTP payload type until `stop` is set.
class VideoDrain {
public:
  VideoDrain(int port, const std::atomic<bool>& stop) {
    fd_ = ::socket(AF_INET, SOCK_DGRAM, 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    timeval timeout{0, 200000};
    ::setsockopt(fd_, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
    ok_ = fd_ >= 0 && ::bind(fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0;
    if (ok_) {
      thread_ = std::thread([this, &stop] {
        std::vector<unsigned char> packet(65536);
        for (;;) {
          const auto size = ::recv(fd_, packet.data(), packet.size(), 0);
          if (size >= 2) {
            payload_types_.insert(packet[1] & 0x7F);
          } else if (stop) {
            return;
          }
        }
      });
    }
  }
  ~VideoDrain() {
    if (thread_.joinable()) {
      thread_.join();
    }
    if (fd_ >= 0) {
      ::close(fd_);
    }
  }
  bool ok() const {
    return ok_;
  }
  // Call after `stop` is set.
  const std::set<int>& payload_types() {
    if (thread_.joinable()) {
      thread_.join();
    }
    return payload_types_;
  }

private:
  int fd_ = -1;
  bool ok_ = false;
  std::set<int> payload_types_;
  std::thread thread_;
};

std::string object_problem(const nlohmann::json& obj, const std::set<std::string>& labels) {
  if (obj.size() != 4 || !obj.contains("id") || !obj.contains("label") ||
      !obj.contains("confidence") || !obj.contains("bbox")) {
    return "unexpected keys";
  }
  if (labels.count(obj["label"].get<std::string>()) == 0) {
    return "label is not a COCO class";
  }
  const double confidence = obj["confidence"].get<double>();
  if (confidence < kMinScore || confidence > 1.0) {
    return "confidence outside [min_score, 1]";
  }
  return "";
}

// `configured`: the config sets input.width, input.height, input.fps, and
// inference.max_detections.
int run_case(const std::string& binary, const std::string& model_path,
             const MultiStreamSourceCase& source_case, int streams, bool video_enabled,
             bool configured, const std::string& label) {
  const std::string output_dir =
      create_test_output_dir(kExampleName, "test_streams_reach_their_insight_channels_" + label);
  if (output_dir.empty()) {
    return 1;
  }
  const int video_port = env_int_or_default("SIMANEAT_APPS_TEST_INSIGHT_VIDEO_PORT", 9000);
  const int metadata_port = env_int_or_default("SIMANEAT_APPS_TEST_INSIGHT_METADATA_PORT", 9100);
  const int timeout_ms = env_int_or_default("SIMANEAT_APPS_TEST_TIMEOUT_MS", 180000);
  const fs::path config_dir = fs::path(output_dir).parent_path();
  const fs::path config_path = config_dir / "config.yaml";
  // Four streams open the two URLs twice each. The configured case opens the first URL only.
  std::vector<std::string> sources;
  for (int index = 0; index < streams; ++index) {
    sources.push_back(source_case.urls[configured ? 0 : static_cast<std::size_t>(index % 2)]);
  }
  const fs::path relative_model = fs::relative(fs::absolute(model_path), fs::absolute(config_dir));
  // The app runs from the Apps root, so only a path joined to the config file finds the model.
  if (fs::exists(fs::current_path() / relative_model)) {
    std::cerr << "[FAIL] " << label << " model.path " << relative_model
              << " also resolves from the cwd\n";
    return 1;
  }
  ConfigScalars overrides = {{"model.path", relative_model.string()},
                             {"input.codec", source_case.codec},
                             {"inference.frames", std::to_string(kFrames)},
                             {"inference.min_score", std::to_string(kMinScore)},
                             // This test is the Insight receiver, so the example sends to loopback.
                             {"output.insight.host", "127.0.0.1"},
                             {"output.video_enabled", video_enabled ? "true" : "false"},
                             {"output.insight.video_port_base", std::to_string(video_port)},
                             {"output.insight.metadata_port_base", std::to_string(metadata_port)}};
  std::string stream_size = "\\d+x\\d+@\\d+";
  if (configured) {
    sima_examples::RtspStreamInfo probed;
    try {
      // The packaged config receives RTSP over TCP.
      probed = sima_examples::probe_rtsp_stream_info(sources.front(), true);
    } catch (const std::exception& error) {
      std::cerr << "[FAIL] " << label << " " << error.what() << "\n";
      return 1;
    }
    overrides["input.width"] = std::to_string(probed.width);
    overrides["input.height"] = std::to_string(probed.height);
    overrides["input.fps"] = std::to_string(probed.fps);
    overrides["inference.max_detections"] = std::to_string(kMaxDetections);
    stream_size = std::to_string(probed.width) + "x" + std::to_string(probed.height) + "@" +
                  std::to_string(probed.fps);
  }
  write_e2e_config(kExampleName, config_path, overrides, {{"input.source", sources}});

  MetadataJsonListenerOptions metadata_options;
  metadata_options.host = "127.0.0.1";
  metadata_options.base_port = metadata_port;
  metadata_options.num_ports = streams;
  MetadataJsonListener listener(metadata_options);
  if (!listener.ok()) {
    std::cerr << "[FAIL] " << label << " cannot bind the metadata ports: " << listener.error()
              << "\n";
    return 1;
  }
  std::atomic<bool> stop{false};
  std::vector<std::unique_ptr<VideoDrain>> videos;
  for (int index = 0; index < streams; ++index) {
    videos.push_back(std::make_unique<VideoDrain>(video_port + index, stop));
    if (!videos.back()->ok()) {
      std::cerr << "[FAIL] " << label << " cannot bind video port " << video_port + index << "\n";
      stop = true;
      return 1;
    }
  }

  // Read during the run, so no message waits long enough to overflow the socket buffer.
  MetadataJsonListenerResult metadata;
  std::map<int, std::vector<Clock::time_point>> arrivals;
  const auto read_metadata = [&] {
    const std::size_t before = metadata.messages.size();
    // Wait up to 100 ms for a datagram, then read every one already queued: a message above 1200
    // bytes arrives as several chunks.
    listener.poll_messages(metadata, 100);
    listener.read_ready(metadata);
    for (std::size_t i = before; i < metadata.messages.size(); ++i) {
      arrivals[metadata.messages[i].port - metadata_port].push_back(Clock::now());
    }
    return false; // The application stops by itself after inference.frames.
  };
  const ProcessResult result =
      spawn_until(binary, {"--config", config_path.string()}, read_metadata, timeout_ms);
  const auto rest = listener.drain_pending();
  metadata.messages.insert(metadata.messages.end(), rest.messages.begin(), rest.messages.end());
  stop = true;

  std::vector<std::string> problems;
  if (const std::string problem = exit_problem(result); !problem.empty()) {
    problems.push_back(problem);
  }
  for (const std::string& error : {metadata.error, rest.error}) {
    if (!error.empty()) {
      problems.push_back("metadata listener: " + error);
    }
  }
  const auto labels = read_labels();
  const bool default_model = fs::path(model_path).filename() == kDefaultModel;
  int boxes = 0;
  std::size_t most_boxes = 0;
  for (int index = 0; index < streams; ++index) {
    const std::string stream = "stream " + std::to_string(index);
    const std::regex start_line(
        "\\[" + stream + "\\] rtsp=" + regex_escape(sources[static_cast<std::size_t>(index)]) +
        " stream=" + stream_size + " insight=127\\.0\\.0\\.1 video=" +
        (video_enabled ? std::to_string(video_port + index) : "disabled") +
        " metadata=" + std::to_string(metadata_port + index) + "\n");
    if (!std::regex_search(result.stdout_text, start_line)) {
      problems.push_back(stream + " did not print its source and ports");
    }
    if (result.stdout_text.find("[" + stream + "] processed=" + std::to_string(kFrames)) ==
        std::string::npos) {
      problems.push_back(stream + " did not report processed=" + std::to_string(kFrames));
    }
    const std::set<int> expected_types =
        video_enabled ? std::set<int>{payload_type(source_case.codec)} : std::set<int>{};
    if (videos[static_cast<std::size_t>(index)]->payload_types() != expected_types) {
      problems.push_back(
          stream + " video RTP payload types differ from " +
          (video_enabled ? std::to_string(payload_type(source_case.codec)) : std::string("none")));
    }
    int messages = 0;
    long long previous_frame_id = -1;
    std::string identity_problem;
    for (const auto& message : metadata.messages) {
      if (message.port != metadata_port + index) {
        continue;
      }
      ++messages;
      // Insight pairs each result with its frame. A repeated or older frame ID on one channel means
      // a result of another stream or a stale frame reached it.
      long long frame_id = -1;
      try {
        frame_id = std::stoll(message.frame_id);
      } catch (const std::exception&) {
      }
      if (identity_problem.empty() && frame_id <= previous_frame_id) {
        identity_problem = stream + " frame '" + message.frame_id + "' after " +
                           std::to_string(previous_frame_id) + ": frame IDs must increase";
      }
      previous_frame_id = frame_id;
      if (message.metadata_type != "object-detection") {
        problems.push_back(stream + " frame " + message.frame_id + ": type " +
                           message.metadata_type);
      }
      const auto payload = nlohmann::json::parse(message.payload);
      // Core tags each frame with its link's stream_id, so a result sent to another stream's
      // channel shows here. With one source, Core names the decoder instead.
      if (streams > 1 && payload.at("stream_id") != "stream" + std::to_string(index)) {
        problems.push_back(stream + " frame " + message.frame_id + ": stream_id " +
                           payload.at("stream_id").dump());
      }
      const auto& objects = payload.at("data").at("objects");
      most_boxes = std::max(most_boxes, objects.size());
      if (configured && objects.size() > static_cast<std::size_t>(kMaxDetections)) {
        problems.push_back(stream + " frame " + message.frame_id + ": " +
                           std::to_string(objects.size()) + " boxes");
      }
      for (const auto& obj : objects) {
        if (const std::string problem = object_problem(obj, labels); !problem.empty()) {
          problems.push_back(stream + " frame " + message.frame_id + ": " + problem + " " +
                             obj.dump());
        }
        ++boxes;
      }
    }
    if (!identity_problem.empty()) {
      problems.push_back(identity_problem);
    }
    // UDP on loopback may drop a message under load, so allow a few to go missing.
    if (messages < kFrames * 95 / 100) {
      problems.push_back(stream + ": " + std::to_string(messages) + " of " +
                         std::to_string(kFrames) + " messages arrived");
    }
    const auto& times = arrivals[index];
    const std::size_t first = times.size() / 10;
    if (times.size() - first <= 10) {
      problems.push_back(stream + ": " + std::to_string(times.size() - first) +
                         " messages arrived during the run");
      continue;
    }
    const double seconds = std::chrono::duration<double>(times.back() - times[first]).count();
    const double fps = static_cast<double>(times.size() - first - 1) / seconds;
    std::cout << label << " " << stream << ": " << messages << " messages, " << fps
              << " results/s\n";
    if (default_model && fps < kMinStreamFps) {
      problems.push_back(stream + ": " + std::to_string(fps) + " results/s");
    }
  }
  std::cout << label << ": " << boxes << " boxes checked, at most " << most_boxes
            << " in one frame\n";
  if (default_model && boxes == 0) {
    problems.push_back("no boxes arrived");
  }
  remove_dir(output_dir);
  for (const auto& problem : problems) {
    std::cerr << "[FAIL] " << label << " " << problem << "\n";
  }
  if (!problems.empty()) {
    std::cerr << "[FAIL] " << label << " application exit code " << result.exit_code
              << "\nstdout:\n"
              << result.stdout_text << "\nstderr:\n"
              << result.stderr_text << "\n";
  } else {
    std::cout << "[OK] " << label << " reached its Insight channels\n";
  }
  return problems.empty() ? 0 : 1;
}

} // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "[ERR] usage: " << argv[0] << " <example-binary>\n";
    return 2;
  }
  const std::string binary = argv[1];
  const char* models_dir_raw = env_or_null("SIMANEAT_APPS_TEST_MODELS_DIR");
  const std::string models_dir = models_dir_raw ? models_dir_raw : "models";
  int rc = 0;
  const std::vector<std::string> model_paths =
      available_model_paths(configured_model_paths(kExampleName, models_dir), rc);
  if (model_paths.empty()) {
    return skip_or_fail("configured detector model not found under SIMANEAT_APPS_TEST_MODELS_DIR");
  }

  const std::vector<MultiStreamSourceCase> source_cases = {
      {"h264", rtsp_h264_urls_from_env()},
      {"h265", rtsp_h265_urls_from_env()},
  };
  const int cases_rc = run_multistream_source_cases(
      "multi-stream object detector", source_cases, 2,
      [&](const MultiStreamSourceCase& source_case) {
        int case_rc = 0;
        for (const std::string& model_path : model_paths) {
          const std::string label =
              model_case_label(source_case.codec, model_path, model_paths.size());
          if (run_case(binary, model_path, source_case, 2, true, false, label) != 0) {
            case_rc = 1;
          }
          if (source_case.codec != "h264") {
            continue;
          }
          // Four streams, as the shipped config has.
          if (run_case(binary, model_path, source_case, 4, true, false, label + "-four-streams") !=
              0) {
            case_rc = 1;
          }
          if (run_case(binary, model_path, source_case, 2, false, false,
                       label + "-metadata-only") != 0) {
            case_rc = 1;
          }
          // Core candidate: with one source, Core names the sample after the decoder instead
          // of the link's stream_id, so the index is 0 here.
          if (run_case(binary, model_path, source_case, 1, true, false, label + "-one-stream") !=
              0) {
            case_rc = 1;
          }
          // Nonzero input.width, input.height, and input.fps skip the app's probe and set
          // source_fps and the CapsRaw rate. CI's H.264 source runs at 25 fps, a whole number,
          // so the declared rate is the stream's own.
          if (run_case(binary, model_path, source_case, 2, true, true, label + "-configured") !=
              0) {
            case_rc = 1;
          }
        }
        return case_rc;
      });
  return rc != 0 ? rc : cases_rc;
}
