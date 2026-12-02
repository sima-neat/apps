// End-to-end test: two to four RTSP streams reach Insight as video and tracks, each stream on its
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

constexpr const char* kExampleName = "multi-stream-tracker";
constexpr const char* kDetector = "yolo26m_w8a8_mpk.tar.gz";
constexpr int kFrames = 60;
const std::set<std::string> kClasses = {"person", "car"}; // The shipped app.tracking.classes.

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

// The shipped app.tracking.classes, which the config writer copies only when given: C++
// string() reads each value as written.
ConfigEntries shipped_classes() {
  std::vector<ConfigScalars> entries;
  for (const auto& entry :
       example_common_config(kExampleName).mapping_list("app.tracking.classes")) {
    ConfigScalars values;
    for (const std::string key :
         {"class", "high_score_threshold", "low_score_threshold", "new_track_threshold",
          "match_iou_threshold", "low_match_iou_threshold", "max_missing_frames",
          "min_confirmed_hits", "position_noise", "velocity_noise"}) {
      values[key] = entry.string(key);
    }
    entries.push_back(values);
  }
  return {{"app.tracking.classes", entries}};
}

fs::path write_config(const std::string& output_dir, const std::string& models_dir,
                      const std::vector<std::string>& urls, const std::string& codec,
                      int video_port, int metadata_port) {
  return write_e2e_config(kExampleName, fs::path(output_dir).parent_path() / "config.yaml",
                          {{"model.path", models_dir + "/" + kDetector},
                           {"input.codec", codec},
                           {"inference.frames", std::to_string(kFrames)},
                           {"output.insight.host", "127.0.0.1"},
                           {"output.insight.video_port_base", std::to_string(video_port)},
                           {"output.insight.metadata_port_base", std::to_string(metadata_port)}},
                          {{"input.source", urls}}, shipped_classes());
}

// Runs the example with Insight's ports bound; false with a [FAIL] line when the ports could not
// be bound or a metadata datagram was invalid.
bool run_example(const std::string& binary, const fs::path& config_path, int streams,
                 int video_port, int metadata_port, Received& received) {
  MetadataJsonListenerOptions options;
  options.base_port = metadata_port;
  options.num_ports = streams;
  options.metadata_type = "tracking";
  options.data_array_key = "tracks";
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
      // tracks arrives as several chunks.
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

// The tracks each stream sent, after checking every message against its stream; empty with a
// [FAIL] line when a message breaks the README's metadata.
std::optional<std::map<int, int>> sent_tracks(const std::vector<MetadataJsonMessage>& messages,
                                              int metadata_port, const std::string& label) {
  std::map<int, int> tracks;
  std::map<int, std::map<std::string, std::string>> labels_by_id;
  for (const auto& message : messages) {
    const auto payload = nlohmann::json::parse(message.payload);
    const int index = message.port - metadata_port;
    if (payload.at("stream_index").get<int>() != index) {
      std::cerr << "[FAIL] " << label << ": port " << message.port << " carries stream "
                << payload.at("stream_index") << "\n";
      return std::nullopt;
    }
    for (const auto& track : payload.at("data").at("tracks")) {
      const std::string id = track.at("id").get<std::string>();
      const std::string name = track.at("label").get<std::string>();
      const double confidence = track.at("confidence").get<double>();
      const bool numeric_id =
          !id.empty() && std::all_of(id.begin(), id.end(), ::isdigit) && std::stoi(id) > 0;
      // A track keeps its class: an ID never changes label within a stream.
      const bool same_class = labels_by_id[index].emplace(id, name).first->second == name;
      // The serializer clips a box to the frame, so only an empty box is wrong here.
      const bool box =
          track.at("bbox").at(2).get<double>() > 0.0 && track.at("bbox").at(3).get<double>() > 0.0;
      if (kClasses.count(name) == 0U || !numeric_id || !same_class || confidence < 0.0 ||
          confidence > 1.0 || !box) {
        std::cerr << "[FAIL] " << label << ": unexpected track " << track.dump() << "\n";
        return std::nullopt;
      }
    }
    tracks[index] += static_cast<int>(payload.at("data").at("tracks").size());
  }
  return tracks;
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
  // Every tracked frame sends a message, even without tracks, so each stream sends kFrames.
  std::map<int, int> per_stream;
  for (const auto& message : received.messages) {
    ++per_stream[message.port - metadata_port];
  }
  for (int index = 0; index < count; ++index) {
    if (per_stream[index] != kFrames) {
      std::cerr << "[FAIL] " << label << ": stream " << index << " sent " << per_stream[index]
                << " tracking messages, not " << kFrames << "\n";
      return 1;
    }
  }
  const auto tracks = sent_tracks(received.messages, metadata_port, label);
  if (!tracks) {
    return 1;
  }
  int total = 0;
  for (const auto& [stream, count_of_stream] : *tracks) {
    total += count_of_stream;
  }
  // The test streams show people, so the example tracks some.
  if (total == 0) {
    std::cerr << "[FAIL] " << label << ": no frame carried a track\n";
    return 1;
  }
  std::cout << "[OK] " << label << " sent " << kFrames << " frames on " << count << " streams with "
            << total << " tracks\n";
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
  if (!fs::is_regular_file(fs::path(models_dir) / kDetector)) {
    return skip_or_fail(std::string(kDetector) + " not found under SIMANEAT_APPS_TEST_MODELS_DIR");
  }
  return run_multistream_source_cases(
      "Multi-stream tracker",
      {{"h264", rtsp_h264_urls_from_env()}, {"h265", rtsp_h265_urls_from_env()}}, 2,
      [&](const MultiStreamSourceCase& source_case) {
        return run_case(binary, models_dir, source_case);
      });
}
