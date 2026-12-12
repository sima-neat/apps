// Copyright 2026 SiMa Technologies, Inc.
// SPDX-License-Identifier: Apache-2.0

// End-to-end tests: an RTSP stream reaches Insight as video and named face boxes.
// tests/python/test_e2e.py runs the same checks in Python.
//
// The face case needs the stream tests/README.md describes, made from the two gallery photos and
// a photo of other people, so it proves the pipeline, not the recognition of a new photo of a
// person.

#include "sima_examples/testing/metadata_json_listener.h"
#include "sima_examples/testing/source_cases.h"
#include "sima_examples/testing/test_config.h"
#include "sima_examples/testing/test_process.h"
#include "sima_examples/rtsp_probe.h"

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
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
using namespace sima_examples::testing;

namespace {

using Clock = std::chrono::steady_clock;

constexpr const char* kExampleName = "face-recognizer";
constexpr const char* kFacesUrl = "SIMANEAT_TEST_RTSP_FACES_URL";
// The face stream is 20 s long, so 600 results cover every scene at least once, while the
// server loops the file.
constexpr int kFaceFrames = 600;
constexpr int kRtspFrames = 150;
// Results per second: 80% of the 25 fps test streams, and 80% of the 30 a DevKit gave on the
// 30 fps face stream.
constexpr double kMinRtspFps = 20.0;
constexpr double kMinFaceFps = 24.0;
// The gallery: each person's photo, which the face stream also shows.
const std::map<std::string, std::string> kPeople = {{"PersonA", "000000389812.jpg"},
                                                    {"PersonB", "000000172877.jpg"}};
const std::set<std::string> kLabels = {"PersonA", "PersonB", "unknown"};

struct Case {
  std::string name;
  std::string codec;
  bool faces = false;
  // Writes the probed size and rate into input.width, input.height, and input.fps.
  bool configured = false;
};

// RTP payload types: H.264 96 and H.265 98.
int payload_type(const std::string& codec) {
  return codec == "h264" ? 96 : 98;
}

// Receives the video and keeps each packet's RTP payload type until it is destroyed or asked
// for the payload types.
class VideoDrain {
public:
  explicit VideoDrain(int port) {
    fd_ = ::socket(AF_INET, SOCK_DGRAM, 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    timeval timeout{0, 200000};
    ::setsockopt(fd_, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
    ok_ = fd_ >= 0 && ::bind(fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0;
    if (ok_) {
      thread_ = std::thread([this] {
        std::vector<unsigned char> packet(65536);
        for (;;) {
          const auto size = ::recv(fd_, packet.data(), packet.size(), 0);
          if (size >= 2) {
            payload_types_.insert(packet[1] & 0x7F);
          } else if (stop_) {
            return;
          }
        }
      });
    }
  }
  ~VideoDrain() {
    finish();
    if (fd_ >= 0) {
      ::close(fd_);
    }
  }
  bool ok() const {
    return ok_;
  }
  // Stops the drain once the socket is empty, then returns what it received.
  const std::set<int>& payload_types() {
    finish();
    return payload_types_;
  }

private:
  void finish() {
    stop_ = true;
    if (thread_.joinable()) {
      thread_.join();
    }
  }

  int fd_ = -1;
  bool ok_ = false;
  std::atomic<bool> stop_{false};
  std::set<int> payload_types_;
  std::thread thread_;
};

// Runs one case and returns its problems.
std::vector<std::string> run_case(const Case& test, const std::string& url,
                                  const std::string& binary, const fs::path& models_dir,
                                  const fs::path& apps_root) {
  const fs::path faces = apps_root / "assets/datasets/faces";
  const int frames = test.faces ? kFaceFrames : kRtspFrames;
  const double min_fps = test.faces ? kMinFaceFps : kMinRtspFps;
  const std::string output_dir = create_test_output_dir(kExampleName, "test_" + test.name);
  if (output_dir.empty()) {
    return {"cannot create the output folder"};
  }
  const fs::path config_dir = fs::path(output_dir).parent_path();
  const fs::path gallery_dir = fs::path(output_dir) / "gallery";
  for (const auto& [name, photo] : kPeople) {
    std::error_code error;
    fs::create_directories(gallery_dir / name, error);
    fs::copy_file(faces / photo, gallery_dir / name / photo, fs::copy_options::overwrite_existing,
                  error);
    if (error) {
      return {"cannot copy " + (faces / photo).string() + ": " + error.message()};
    }
  }
  // The app runs from the Apps root, so only a path joined to the config file finds a model.
  const auto relative = [&](const fs::path& model) {
    return fs::relative(fs::absolute(model), fs::absolute(config_dir)).string();
  };
  ConfigScalars size;
  if (test.configured) {
    // The packaged config receives RTSP over TCP.
    const auto stream = sima_examples::probe_rtsp_stream_info(url, true);
    size = {{"input.width", std::to_string(stream.width)},
            {"input.height", std::to_string(stream.height)},
            {"input.fps", std::to_string(stream.fps)}};
  }
  const int video_port = env_int_or_default("SIMANEAT_APPS_TEST_INSIGHT_VIDEO_PORT", 9000);
  const int metadata_port = env_int_or_default("SIMANEAT_APPS_TEST_INSIGHT_METADATA_PORT", 9100);
  const int timeout_ms = env_int_or_default("SIMANEAT_APPS_TEST_TIMEOUT_MS", 180000);
  ConfigScalars overrides = {
      {"input.source", url},
      {"input.codec", test.codec},
      {"inference.frames", std::to_string(frames)},
      // This test is the Insight receiver, so the example sends to loopback.
      {"output.insight.host", "127.0.0.1"},
      {"output.insight.video_port_base", std::to_string(video_port)},
      {"output.insight.metadata_port_base", std::to_string(metadata_port)},
      // A relative gallery_dir starts at the app's working directory, which is this test's.
      {"app.gallery_dir", fs::relative(fs::absolute(gallery_dir), fs::current_path()).string()},
  };
  overrides.insert(size.begin(), size.end());
  const fs::path config_path = write_e2e_config(
      kExampleName, config_dir / "config.yaml", overrides, {},
      {{"model",
        {{{"id", "detector"}, {"path", relative(models_dir / "scrfd_2.5g_bnkps.mla_mpk.tar.gz")}},
         {{"id", "embedding"}, {"path", relative(models_dir / "w600k_r50.surgery_mpk.tar.gz")}}}}});
  const double min_score = example_common_config(kExampleName).number("inference.min_score");

  MetadataJsonListenerOptions listener_options;
  listener_options.base_port = metadata_port;
  MetadataJsonListener listener(listener_options);
  if (!listener.ok()) {
    return {"cannot bind metadata port " + std::to_string(metadata_port)};
  }
  VideoDrain video(video_port);
  if (!video.ok()) {
    return {"cannot bind video port " + std::to_string(video_port)};
  }
  // Read during the run, so no message waits long enough to overflow the socket buffer.
  MetadataJsonListenerResult metadata;
  std::vector<Clock::time_point> arrivals;
  const auto read_metadata = [&] {
    // Wait up to 100 ms for a datagram, then read every one already queued: a message above 1200
    // bytes arrives as several chunks.
    const std::size_t before = metadata.messages.size();
    listener.poll_messages(metadata, 100);
    listener.read_ready(metadata);
    arrivals.insert(arrivals.end(), metadata.messages.size() - before, Clock::now());
    return false; // The application stops by itself after inference.frames.
  };
  const ProcessResult result =
      spawn_until(binary, {"--config", config_path.string()}, read_metadata, timeout_ms);
  const auto rest = listener.drain_pending();
  metadata.messages.insert(metadata.messages.end(), rest.messages.begin(), rest.messages.end());

  std::vector<std::string> problems;
  if (const std::string problem = exit_problem(result); !problem.empty()) {
    problems.push_back(problem);
  }
  for (const std::string& error : {metadata.error, rest.error}) {
    if (!error.empty()) {
      problems.push_back("metadata listener: " + error);
    }
  }
  // The only proof that the gallery folder rules ran: one person per folder.
  if (result.stdout_text.find("gallery=PersonA,PersonB people=2 ") == std::string::npos &&
      result.stdout_text.find("gallery=PersonB,PersonA people=2 ") == std::string::npos) {
    problems.push_back("the gallery is not PersonA and PersonB");
  }
  if (test.configured &&
      result.stdout_text.find("stream=" + size["input.width"] + "x" + size["input.height"] + "@" +
                              size["input.fps"] + " ") == std::string::npos) {
    problems.push_back("the start line does not show the configured size and rate");
  }
  if (result.stdout_text.find("processed=" + std::to_string(frames) + " ") == std::string::npos) {
    problems.push_back("the run did not report processed=" + std::to_string(frames));
  }
  if (video.payload_types() != std::set<int>{payload_type(test.codec)}) {
    problems.push_back("video RTP payload types differ from " + test.codec);
  }
  // UDP on loopback may drop a message under load, so allow a few to go missing.
  if (metadata.messages.size() < static_cast<std::size_t>(frames * 95 / 100)) {
    problems.push_back(std::to_string(metadata.messages.size()) + " of " + std::to_string(frames) +
                       " messages arrived");
  }
  // The rate the receiver sees, after the first tenth of the run warms up.
  const std::size_t first = arrivals.size() / 10;
  if (arrivals.size() - first <= 10) {
    problems.push_back(std::to_string(arrivals.size() - first) +
                       " messages arrived during the run");
  } else {
    const double seconds = std::chrono::duration<double>(arrivals.back() - arrivals[first]).count();
    const double fps = static_cast<double>(arrivals.size() - first - 1) / seconds;
    std::cout << test.name << ": " << fps << " results/s\n";
    if (fps < min_fps) {
      problems.push_back(std::to_string(fps) + " results/s");
    }
  }
  std::set<std::string> labels;
  int both = 0;
  for (const auto& message : metadata.messages) {
    std::map<std::string, int> named;
    std::map<std::string, double> left_edges;
    // Parsed into a named value: a range-for over parse(...).at(...) would iterate a destroyed
    // temporary.
    nlohmann::json payload;
    try {
      payload = nlohmann::json::parse(message.payload);
      for (const auto& face : payload.at("data").at("objects")) {
        const auto label = face.at("label").get<std::string>();
        labels.insert(label);
        // Every sent face passed the configured inference.min_score.
        if (face.at("confidence").get<double>() < min_score) {
          problems.push_back("frame " + message.frame_id + ": a face below inference.min_score");
        }
        if (kPeople.count(label) == 1) {
          ++named[label];
          left_edges[label] = face.at("bbox").at(0).get<double>();
        }
      }
    } catch (const std::exception& error) {
      problems.push_back("frame " + message.frame_id + ": bad message: " + error.what());
      continue;
    }
    // A person shows at most once per frame, so a name on two faces is a wrong match.
    for (const auto& [label, count] : named) {
      if (count > 1) {
        problems.push_back("frame " + message.frame_id + ": " + label + " named twice");
      }
    }
    // PersonA stands left of PersonB whenever both are in view, so swapped names fail here.
    if (test.faces && left_edges.size() == 2U) {
      ++both;
      if (left_edges["PersonA"] >= left_edges["PersonB"]) {
        problems.push_back("frame " + message.frame_id + ": PersonA is right of PersonB");
      }
    }
  }
  std::string seen;
  for (const auto& label : labels) {
    seen += " " + label;
  }
  // The face stream shows all three.
  if (test.faces && labels != kLabels) {
    problems.push_back("labels seen:" + seen);
  }
  if (test.faces && both == 0) {
    problems.push_back("no message named both people");
  }
  if (!problems.empty()) {
    std::cerr << "stdout:\n" << result.stdout_text << "\nstderr:\n" << result.stderr_text << "\n";
  }
  return problems;
}

} // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "[ERR] usage: " << argv[0] << " <example-binary>\n";
    return 2;
  }
  const char* models_raw = env_or_null("SIMANEAT_APPS_TEST_MODELS_DIR");
  const fs::path models_dir = models_raw != nullptr ? models_raw : "models";
  for (const char* model : {"scrfd_2.5g_bnkps.mla_mpk.tar.gz", "w600k_r50.surgery_mpk.tar.gz"}) {
    if (!fs::exists(models_dir / model)) {
      return skip_or_fail("missing model: " + (models_dir / model).string());
    }
  }
  // The gallery photos come from the Apps root, the test's working directory unless APPS_ROOT
  // names it.
  const char* root = env_or_null("APPS_ROOT");
  const fs::path apps_root = fs::absolute(root != nullptr ? root : ".");
  const auto run = [&](const Case& test, const std::string& url) {
    const auto problems = run_case(test, url, argv[1], models_dir, apps_root);
    for (const auto& problem : problems) {
      std::cerr << "[FAIL] " << test.name << ": " << problem << "\n";
    }
    if (problems.empty()) {
      std::cout << "[OK] " << test.name << "\n";
    }
    return problems.empty() ? 0 : 1;
  };
  const int rtsp_rc = run_single_stream_source_cases(
      kExampleName,
      {{"rtsp_h264", "SIMANEAT_TEST_RTSP_H264_URL", "rtsp", "h264"},
       {"rtsp_h264_configured", "SIMANEAT_TEST_RTSP_H264_URL", "rtsp", "h264"},
       {"rtsp_h265", "SIMANEAT_TEST_RTSP_H265_URL", "rtsp", "h265"}},
      [&](const StreamSourceCase& source, const std::string& url) {
        return run({source.name, source.codec, false, source.name == "rtsp_h264_configured"}, url);
      });
  // CI does not serve the face stream yet, and strict e2e fails on any skip, so the face case
  // runs only when its variable is set, even under --strict.
  const char* faces_url = env_or_null(kFacesUrl);
  if (faces_url == nullptr) {
    std::cerr << "[SKIP] set " << kFacesUrl << " to run the face-stream e2e\n";
    return rtsp_rc;
  }
  const int faces_rc = run({"faces", "h264", true}, faces_url);
  // A face-stream run without the RTSP streams is a pass, not "no stream URLs configured".
  return faces_rc != 0 ? 1 : (rtsp_rc == kSkipCode ? 0 : rtsp_rc);
}
