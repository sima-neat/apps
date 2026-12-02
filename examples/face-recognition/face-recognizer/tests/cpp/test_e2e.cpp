// Copyright 2026 SiMa Technologies, Inc.
// SPDX-License-Identifier: Apache-2.0

// End-to-end test: a face stream reaches Insight as video and named face boxes.
// tests/python/test_e2e.py runs the same checks in Python.
//
// The stream comes from the two gallery photos and a photo of other people, as tests/README.md
// describes, so the test proves the pipeline, not the recognition of a new photo of a person.

#include "sima_examples/testing/metadata_json_listener.h"
#include "sima_examples/testing/test_config.h"
#include "sima_examples/testing/test_process.h"

#include <nlohmann/json.hpp>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <map>
#include <regex>
#include <set>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
using namespace sima_examples::testing;

namespace {

constexpr const char* kExampleName = "face-recognizer";
constexpr const char* kFacesUrl = "SIMANEAT_TEST_RTSP_FACES_URL";
// The face stream is 20 s long, so 30 s of results at 30 fps cover every scene once.
constexpr int kFrames = 900;
// Results per second, provisional until the DevKit run: a third of the 30 fps source.
constexpr double kMinFps = 10.0;
constexpr int kH264PayloadType = 96;
// The gallery: each person's photo, which the face stream also shows.
const std::map<std::string, std::string> kPeople = {{"PersonA", "000000493864.jpg"},
                                                    {"PersonB", "000000116439.jpg"}};

// Receives the video and keeps each packet's RTP payload type until `stop` is set.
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

} // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "[ERR] usage: " << argv[0] << " <example-binary>\n";
    return 2;
  }
  const char* url = env_or_null(kFacesUrl);
  if (url == nullptr) {
    return skip_or_fail(std::string("set ") + kFacesUrl +
                        " to the face stream that tests/README.md describes");
  }
  const char* models_raw = env_or_null("SIMANEAT_APPS_TEST_MODELS_DIR");
  const fs::path models_dir = models_raw != nullptr ? models_raw : "models";
  const fs::path detector = models_dir / "scrfd_2.5g_bnkps.mla_mpk.tar.gz";
  const fs::path arcface = models_dir / "w600k_r50.surgery_mpk.tar.gz";
  for (const auto& model : {detector, arcface}) {
    if (!fs::exists(model)) {
      return skip_or_fail("missing model: " + model.string());
    }
  }
  const std::string output_dir = create_test_output_dir(kExampleName, "test_face_stream");
  if (output_dir.empty()) {
    return 1;
  }
  const char* apps_root = env_or_null("APPS_ROOT");
  const fs::path coco = fs::path(apps_root != nullptr ? apps_root : ".") / "assets/datasets/coco";
  const fs::path gallery_dir = fs::path(output_dir) / "gallery";
  for (const auto& [name, photo] : kPeople) {
    std::error_code error;
    fs::create_directories(gallery_dir / name, error);
    fs::copy_file(coco / photo, gallery_dir / name / photo, fs::copy_options::overwrite_existing,
                  error);
    if (error) {
      std::cerr << "[FAIL] cannot copy " << (coco / photo).string() << ": " << error.message()
                << "\n";
      return 1;
    }
  }
  const int video_port = env_int_or_default("SIMANEAT_APPS_TEST_INSIGHT_VIDEO_PORT", 9000);
  const int metadata_port = env_int_or_default("SIMANEAT_APPS_TEST_INSIGHT_METADATA_PORT", 9100);
  const int timeout_ms = env_int_or_default("SIMANEAT_APPS_TEST_TIMEOUT_MS", 180000);
  const fs::path config_path =
      write_e2e_config(kExampleName, fs::path(output_dir).parent_path() / "config.yaml",
                       {
                           {"model.path", detector.string()},
                           {"input.source", url},
                           {"input.codec", "h264"},
                           {"inference.frames", std::to_string(kFrames)},
                           // This test is the Insight receiver, so the example sends to loopback.
                           {"output.insight.host", "127.0.0.1"},
                           {"output.insight.video_port_base", std::to_string(video_port)},
                           {"output.insight.metadata_port_base", std::to_string(metadata_port)},
                           {"app.embedding_model_path", arcface.string()},
                           {"app.gallery_dir", gallery_dir.string()},
                       });

  MetadataJsonListenerOptions listener_options;
  listener_options.base_port = metadata_port;
  MetadataJsonListener listener(listener_options);
  if (!listener.ok()) {
    std::cerr << "[FAIL] cannot bind metadata port " << metadata_port << "\n";
    return 1;
  }
  std::atomic<bool> stop{false};
  VideoDrain video(video_port, stop);
  if (!video.ok()) {
    std::cerr << "[FAIL] cannot bind video port " << video_port << "\n";
    stop = true;
    return 1;
  }
  // Read during the run, so no message waits long enough to overflow the socket buffer.
  MetadataJsonListenerResult metadata;
  const auto read_metadata = [&] {
    // Wait up to 100 ms for a datagram, then read every one already queued: a message above 1200
    // bytes arrives as several chunks.
    listener.poll_messages(metadata, 100);
    listener.read_ready(metadata);
    return false; // The application stops by itself after inference.frames.
  };
  const ProcessResult result =
      spawn_until(argv[1], {"--config", config_path.string()}, read_metadata, timeout_ms);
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
  if (result.stdout_text.find("gallery=PersonA,PersonB people=2 ") == std::string::npos) {
    problems.push_back("the gallery is not PersonA and PersonB");
  }
  std::smatch rate;
  const std::regex processed("processed=" + std::to_string(kFrames) + " fps=([0-9.]+)\n");
  if (!std::regex_search(result.stdout_text, rate, processed)) {
    problems.push_back("the run did not report processed=" + std::to_string(kFrames));
  } else if (std::stod(rate[1].str()) < kMinFps) {
    problems.push_back(rate[1].str() + " results/s");
  }
  if (video.payload_types() != std::set<int>{kH264PayloadType}) {
    problems.push_back("video RTP payload types differ from H.264");
  }
  // UDP on loopback may drop a message under load, so allow a few to go missing.
  if (metadata.messages.size() < static_cast<std::size_t>(kFrames * 95 / 100)) {
    problems.push_back(std::to_string(metadata.messages.size()) + " of " + std::to_string(kFrames) +
                       " messages arrived");
  }
  // Every face is a gallery person or unknown, and the stream shows all three.
  std::set<std::string> labels;
  for (const auto& message : metadata.messages) {
    for (const auto& face : nlohmann::json::parse(message.payload).at("data").at("objects")) {
      labels.insert(face.at("label").get<std::string>());
    }
  }
  if (labels != std::set<std::string>{"PersonA", "PersonB", "unknown"}) {
    std::string seen;
    for (const auto& label : labels) {
      seen += " " + label;
    }
    problems.push_back("labels seen:" + seen);
  }

  for (const auto& problem : problems) {
    std::cerr << "[FAIL] " << problem << "\n";
  }
  if (!problems.empty()) {
    std::cerr << "stdout:\n" << result.stdout_text << "\nstderr:\n" << result.stderr_text << "\n";
    return 1;
  }
  std::cout << "[OK] face stream reached Insight with PersonA, PersonB, and unknown\n";
  return 0;
}
