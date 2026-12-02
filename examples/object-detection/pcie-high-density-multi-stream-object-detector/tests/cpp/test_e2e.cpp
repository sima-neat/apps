// Runs on the PCIe host with the card attached: run.sh starts both programs as the README does, and
// each stream's boxes, and its video when enabled, reach its Insight channel at the profile's rate.
#include "sima_examples/config.h"
#include "sima_examples/labels.h"
#include "sima_examples/testing/metadata_json_listener.h"
#include "sima_examples/testing/test_config.h"

#include <nlohmann/json.hpp>

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <optional>
#include <regex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
using nlohmann::json;
using namespace sima_examples::testing;

namespace {

using Clock = std::chrono::steady_clock;

constexpr const char* kExample = "pcie-high-density-multi-stream-object-detector";
constexpr int kSkipCode = 77;
// run.sh's default card address, user, and SSH key, and its card runtime directory under the card
// user's home.
constexpr const char* kDefaultCardHost = "10.0.0.2";
constexpr const char* kCardUser = "sima";
constexpr const char* kSshIdentity = ".ssh/sima_neat_pcie_ed25519";
constexpr const char* kCardDirtyFile = "tmp/pcie-high-density/card.dirty";
// The window starts once every stream has sent a result and the warm-up has passed.
constexpr auto kWarmup = std::chrono::seconds(5);
constexpr auto kWindow = std::chrono::seconds(20);
constexpr double kMinRateFraction = 0.9;
constexpr double kMinPairedFraction = 0.95;
// Ctrl-C must stop the launcher within this. Past it the test still waits up to kStopGrace, so
// run.sh can stop the card program, before it kills the launcher.
constexpr auto kStopLimit = std::chrono::seconds(30);
constexpr auto kStopGrace = std::chrono::seconds(120);
// A keyframe arrives as a burst of packets; Linux caps the size at net.core.rmem_max.
constexpr int kVideoReceiveBuffer = 8 << 20;

struct Case {
  std::string name;
  std::string profile;
  bool video_enabled;
};

const std::vector<Case> kCases = {
    {"20_streams_with_video", "config.yaml", true},
    {"20_streams_without_video", "config.yaml", false},
};

std::string env_text(const char* key) {
  const char* value = std::getenv(key);
  return value ? value : "";
}

int env_int(const char* key, int default_value) {
  const std::string value = env_text(key);
  return value.empty() ? default_value : std::stoi(value);
}

// The first URL rtsp_h264_urls_from_env() reads. test_process.cpp, which holds that helper, needs
// OpenCV, which the host build does not otherwise require.
std::string first_h264_url() {
  std::istringstream urls(env_text("SIMANEAT_TEST_RTSP_H264_URLS"));
  for (std::string url; std::getline(urls, url, ',');) {
    url.erase(0, url.find_first_not_of(" \t\r\n"));
    url.erase(url.find_last_not_of(" \t\r\n") + 1);
    if (!url.empty()) {
      return url;
    }
  }
  return env_text("SIMANEAT_TEST_RTSP_H264_URL");
}

// skip_or_fail() of test_process.h: a failure when SIMANEAT_APPS_TEST_REQUIRE_E2E=1, else a skip.
int skip_or_fail(const std::string& reason) {
  if (env_text("SIMANEAT_APPS_TEST_REQUIRE_E2E") == "1") {
    std::cerr << "[FAIL] " << reason << "\n";
    return 1;
  }
  std::cerr << "[SKIP] " << reason << "\n";
  return kSkipCode;
}

// SIMANEAT_APPS_TEST_OUTPUT_DIR/cpp/<example>/<case>, or sandbox-test/ in the working directory,
// as create_test_output_dir() places it, emptied.
fs::path case_dir(const std::string& name) {
  const std::string root = env_text("SIMANEAT_APPS_TEST_OUTPUT_DIR");
  const fs::path dir = fs::absolute(root.empty() ? fs::path("sandbox-test") : fs::path(root)) /
                       "cpp" / kExample / name;
  fs::remove_all(dir);
  fs::create_directories(dir);
  return dir;
}

// SIGINT and SIGQUIT start at their default action: a test harness may start this test with them
// ignored, and bash cannot trap a signal that was ignored when it started.
pid_t start_process(const std::vector<std::string>& args, const fs::path& log) {
  std::vector<char*> argv;
  for (const auto& arg : args) {
    argv.push_back(const_cast<char*>(arg.c_str()));
  }
  argv.push_back(nullptr);
  const int log_fd = ::open(log.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
  if (log_fd < 0) {
    throw std::runtime_error("cannot write " + log.string());
  }
  const pid_t pid = ::fork();
  if (pid == 0) {
    ::setpgid(0, 0);
    struct sigaction action {};
    action.sa_handler = SIG_DFL;
    ::sigaction(SIGINT, &action, nullptr);
    ::sigaction(SIGQUIT, &action, nullptr);
    sigset_t none;
    sigemptyset(&none);
    ::sigprocmask(SIG_SETMASK, &none, nullptr);
    const int null_fd = ::open("/dev/null", O_RDONLY);
    ::dup2(null_fd, STDIN_FILENO);
    ::dup2(log_fd, STDOUT_FILENO);
    ::dup2(log_fd, STDERR_FILENO);
    ::execvp(argv[0], argv.data());
    ::_exit(127);
  }
  ::close(log_fd);
  if (pid < 0) {
    throw std::runtime_error("cannot start " + args.front());
  }
  ::setpgid(pid, pid);
  return pid;
}

// The exit code of `pid` if it exits within `timeout`, 128 + the signal when a signal ended it.
std::optional<int> wait_exit(pid_t pid, Clock::duration timeout) {
  const auto deadline = Clock::now() + timeout;
  for (;;) {
    int status = 0;
    if (::waitpid(pid, &status, WNOHANG) == pid) {
      return WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
    }
    if (Clock::now() >= deadline) {
      return std::nullopt;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }
}

std::string read_file(const fs::path& path) {
  std::ifstream file(path);
  return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

// Receives one stream's RTP video and keeps the packet count and each packet's RTP timestamp.
class VideoCapture {
public:
  explicit VideoCapture(int port) {
    fd_ = ::socket(AF_INET, SOCK_DGRAM, 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<std::uint16_t>(port));
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    timeval timeout{0, 200000};
    ::setsockopt(fd_, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
    ::setsockopt(fd_, SOL_SOCKET, SO_RCVBUF, &kVideoReceiveBuffer, sizeof(kVideoReceiveBuffer));
    if (fd_ < 0 || ::bind(fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
      return;
    }
    thread_ = std::thread([this] {
      std::vector<unsigned char> packet(65536);
      while (!stop_) {
        if (::recv(fd_, packet.data(), packet.size(), 0) >= 12) {
          ++packets_;
          timestamps_.insert(static_cast<std::uint32_t>(packet[4]) << 24 |
                             static_cast<std::uint32_t>(packet[5]) << 16 |
                             static_cast<std::uint32_t>(packet[6]) << 8 | packet[7]);
        }
      }
    });
  }
  ~VideoCapture() {
    finish();
    if (fd_ >= 0) {
      ::close(fd_);
    }
  }
  VideoCapture(const VideoCapture&) = delete;
  VideoCapture& operator=(const VideoCapture&) = delete;

  bool ok() const {
    return thread_.joinable();
  }
  // Stops receiving. packets() and timestamps() are read after this.
  void finish() {
    stop_ = true;
    if (thread_.joinable()) {
      thread_.join();
    }
  }
  std::size_t packets() const {
    return packets_;
  }
  const std::set<std::uint32_t>& timestamps() const {
    return timestamps_;
  }

private:
  int fd_ = -1;
  std::atomic<bool> stop_{false};
  std::size_t packets_ = 0;
  std::set<std::uint32_t> timestamps_;
  std::thread thread_;
};

// Insight's pairing: the message's timestamp on the 90 kHz RTP clock is within 1 ms of a video
// frame's RTP timestamp.
bool pairs(std::int64_t timestamp_ms, const std::set<std::uint32_t>& rtp_timestamps) {
  const auto ticks = static_cast<std::uint32_t>(timestamp_ms * 90);
  return std::any_of(rtp_timestamps.begin(), rtp_timestamps.end(), [&](std::uint32_t rtp) {
    return std::llabs(static_cast<long long>(ticks) - static_cast<long long>(rtp)) <= 90;
  });
}

// What a stream's metadata port received.
struct StreamMetadata {
  std::size_t messages = 0;
  std::size_t bad_messages = 0;
  std::string first_problem;
  // The timestamps of the messages that arrived during the measured window.
  std::vector<std::int64_t> window_timestamps_ms;
};

// Why `payload`, received on stream `index`'s port, is not a result the example may send, or "".
std::string message_problem(const json& payload, int index, const std::set<std::string>& labels,
                            double min_score) {
  const std::string stream_id = "stream" + std::to_string(index);
  if (payload.at("stream_index") != index || payload.at("stream_id") != stream_id) {
    return "stream_index " + payload.at("stream_index").dump() + " and stream_id " +
           payload.at("stream_id").dump() + ", expected " + std::to_string(index) + " and \"" +
           stream_id + "\"";
  }
  for (const auto& object : payload.at("data").at("objects")) {
    const std::string label = object.at("label").get<std::string>();
    if (labels.count(label) == 0) {
      return "label \"" + label + "\" is not in the label file";
    }
    const double confidence = object.at("confidence").get<double>();
    if (confidence < min_score || confidence > 1.0) {
      return "confidence " + std::to_string(confidence) + " outside [" + std::to_string(min_score) +
             ", 1]";
    }
  }
  return "";
}

// Why the card is not clean after the launcher stopped, or "": a card program still running, or
// the card.dirty marker run.sh leaves after it had to kill one.
std::string card_problem(const fs::path& dir, const std::string& card_host) {
  const fs::path log = dir / "card-check.log";
  const std::string remote =
      std::string("pgrep -f '[p]cie-high-density-multi-stream-object-detector' && exit 1; ") +
      "head -n1 " + kCardDirtyFile + " 2>/dev/null && exit 2; exit 0";
  const pid_t pid = start_process({"ssh", "-i", env_text("HOME") + "/" + kSshIdentity, "-p", "22",
                                   "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
                                   std::string(kCardUser) + "@" + card_host, remote},
                                  log);
  const auto code = wait_exit(pid, std::chrono::seconds(30));
  if (!code) {
    ::kill(-pid, SIGKILL);
    wait_exit(pid, std::chrono::seconds(5));
    return "the card check over SSH did not finish within 30 s";
  }
  const std::string output = read_file(log);
  switch (*code) {
  case 0:
    return "";
  case 1:
    return "the card program is still running after the launcher stopped, PIDs: " + output;
  case 2:
    return std::string(kCardDirtyFile) + " exists after the launcher stopped: " + output;
  default:
    return "the card check over SSH exited " + std::to_string(*code) + ": " + output;
  }
}

int run_case(const Case& test_case, const std::string& url, const std::string& card_host,
             const std::string& card_model, const std::string& card_binary) {
  const fs::path dir = case_dir(test_case.name);
  const fs::path config_path = dir / "config.yaml";
  const fs::path launcher_log = dir / "launcher.log";
  const fs::path app_root = PCIE_HIGH_DENSITY_APP_ROOT;
  const auto profile = sima_examples::Config::load(app_root / "src" / "common" / test_case.profile);
  const int streams = static_cast<int>(profile.string_list("input.source").size());
  const int fps = profile.integer("input.fps");
  const double min_score = profile.number("inference.min_score");
  const auto label_list = sima_examples::load_labels(profile.string("model.labels"));
  const std::set<std::string> labels(label_list.begin(), label_list.end());
  const int video_port = env_int("SIMANEAT_APPS_TEST_INSIGHT_VIDEO_PORT", 9000);
  const int metadata_port = env_int("SIMANEAT_APPS_TEST_INSIGHT_METADATA_PORT", 9100);
  const auto timeout = std::chrono::milliseconds(env_int("SIMANEAT_APPS_TEST_TIMEOUT_MS", 300000));

  // write_e2e_config() starts from config.yaml; the profile's own values replace all of them.
  ConfigScalars scalars = profile.scalars();
  scalars["model.path"] = card_model;
  scalars["output.video_enabled"] = test_case.video_enabled ? "true" : "false";
  // This test is the Insight receiver.
  scalars["output.insight.host"] = "127.0.0.1";
  scalars["output.insight.video_port_base"] = std::to_string(video_port);
  scalars["output.insight.metadata_port_base"] = std::to_string(metadata_port);
  write_e2e_config(
      kExample, config_path, scalars,
      {{"input.source", std::vector<std::string>(static_cast<std::size_t>(streams), url)}});

  const std::string label = test_case.name;
  MetadataJsonListenerOptions options;
  options.base_port = metadata_port;
  options.num_ports = streams;
  MetadataJsonListener listener(options);
  if (!listener.ok()) {
    std::cerr << "[FAIL] " << label << " cannot bind the metadata ports: " << listener.error()
              << "\n";
    return 1;
  }
  std::vector<std::unique_ptr<VideoCapture>> videos;
  for (int index = 0; index < streams; ++index) {
    videos.push_back(std::make_unique<VideoCapture>(video_port + index));
    if (!videos.back()->ok()) {
      std::cerr << "[FAIL] " << label << " cannot bind video port " << video_port + index << "\n";
      return 1;
    }
  }

  std::vector<std::string> launcher = {(app_root / "run.sh").string(),
                                       "--config",
                                       config_path.string(),
                                       "--card-host",
                                       card_host,
                                       "--host-binary",
                                       PCIE_HIGH_DENSITY_HOST_BINARY};
  if (!card_binary.empty()) {
    launcher.insert(launcher.end(), {"--card-binary", card_binary});
  }
  const auto started_at = Clock::now();
  const pid_t pid = start_process(launcher, launcher_log);

  // Read during the run, so no message waits long enough to overflow a socket buffer.
  std::vector<StreamMetadata> metadata(static_cast<std::size_t>(streams));
  std::size_t messages_with_objects = 0;
  std::string listener_error;
  std::optional<Clock::time_point> window_start;
  std::atomic<bool> window_done{false};
  std::atomic<bool> launcher_done{false};
  std::thread reader([&] {
    const auto record = [&](const MetadataJsonMessage& message, Clock::time_point now) {
      const int index = message.port - metadata_port;
      auto& stream = metadata[static_cast<std::size_t>(index)];
      ++stream.messages;
      std::string problem;
      try {
        problem = message_problem(json::parse(message.payload), index, labels, min_score);
      } catch (const std::exception& error) {
        problem = error.what();
      }
      if (!problem.empty() && stream.bad_messages++ == 0) {
        stream.first_problem = "frame " + message.frame_id + ": " + problem;
      }
      if (message.object_count > 0) {
        ++messages_with_objects;
      }
      if (window_start && now >= *window_start && now < *window_start + kWindow) {
        stream.window_timestamps_ms.push_back(message.timestamp_ms);
      }
    };
    MetadataJsonListenerResult result;
    while (!launcher_done) {
      // Wait up to 100 ms for a datagram, then read every one already queued on any port.
      listener.poll_messages(result, 100);
      listener.read_ready(result);
      const auto now = Clock::now();
      for (const auto& message : result.messages) {
        record(message, now);
      }
      // The listener scans its kept messages for every datagram, so keep none.
      result.messages.clear();
      if (!window_start && std::all_of(metadata.begin(), metadata.end(),
                                       [](const auto& stream) { return stream.messages > 0; })) {
        window_start = now + kWarmup;
      }
      if (window_start && now >= *window_start + kWindow) {
        window_done = true;
      }
    }
    const auto rest = listener.drain_pending();
    for (const auto& message : rest.messages) {
      record(message, Clock::now());
    }
    listener_error = !result.error.empty() ? result.error : rest.error;
  });

  std::vector<std::string> problems;
  std::optional<int> exit_code;
  while (!window_done && !exit_code && Clock::now() - started_at < timeout) {
    exit_code = wait_exit(pid, std::chrono::milliseconds(100));
  }
  if (exit_code) {
    problems.push_back("the launcher exited " + std::to_string(*exit_code) +
                       " before the measured window ended");
  } else {
    if (!window_done) {
      problems.push_back("no measured window within " + std::to_string(timeout.count()) + " ms");
    }
    // Ctrl-C in a terminal: SIGINT to the launcher's process group.
    ::kill(-pid, SIGINT);
    const auto stop_at = Clock::now();
    exit_code = wait_exit(pid, kStopGrace);
    const auto stop_s = std::chrono::duration<double>(Clock::now() - stop_at).count();
    if (!exit_code) {
      ::kill(-pid, SIGKILL);
      exit_code = wait_exit(pid, std::chrono::seconds(10));
      problems.push_back("the launcher did not stop within " + std::to_string(kStopGrace.count()) +
                         " s of SIGINT and was killed; the host and card programs may still run");
    } else if (Clock::now() - stop_at > kStopLimit) {
      problems.push_back("the launcher took " + std::to_string(stop_s) +
                         " s to stop after SIGINT, " + "over " +
                         std::to_string(kStopLimit.count()) + " s");
    }
    // run.sh traps SIGINT with exit 130 and keeps that status after it stops both programs.
    if (exit_code && *exit_code != 0 && *exit_code != 130) {
      problems.push_back("the launcher exited " + std::to_string(*exit_code) +
                         " after SIGINT, expected 0 or 130");
    }
    std::cout << label << ": launcher stopped " << stop_s << " s after SIGINT, exit "
              << (exit_code ? std::to_string(*exit_code) : "none") << "\n";
  }
  launcher_done = true;
  reader.join();
  for (auto& video : videos) {
    video->finish();
  }

  const std::string log_text = read_file(launcher_log);
  std::smatch final_line;
  if (!std::regex_search(log_text, final_line,
                         std::regex(R"(\[host\] final .*results_matched=(\d+))"))) {
    problems.push_back("the launcher output has no \"[host] final\" line");
  } else if (std::stoull(final_line[1].str()) == 0) {
    problems.push_back("the host's final line reports results_matched=0");
  }
  if (const std::string problem = card_problem(dir, card_host); !problem.empty()) {
    problems.push_back(problem);
  }
  if (!listener_error.empty()) {
    problems.push_back("metadata listener: " + listener_error);
  }
  if (messages_with_objects == 0) {
    problems.push_back("no message had an object");
  }

  const double window_s = std::chrono::duration<double>(kWindow).count();
  const double min_rate = kMinRateFraction * fps;
  double lowest_rate = -1;
  double lowest_paired = -1;
  std::size_t fewest_packets = 0;
  for (int index = 0; index < streams; ++index) {
    const auto& stream = metadata[static_cast<std::size_t>(index)];
    auto& video = *videos[static_cast<std::size_t>(index)];
    const std::string name = "stream " + std::to_string(index);
    if (stream.bad_messages > 0) {
      problems.push_back(name + ": " + std::to_string(stream.bad_messages) + " of " +
                         std::to_string(stream.messages) + " messages are wrong, first " +
                         stream.first_problem);
    }
    const double rate = static_cast<double>(stream.window_timestamps_ms.size()) / window_s;
    lowest_rate = lowest_rate < 0 ? rate : std::min(lowest_rate, rate);
    if (rate < min_rate) {
      problems.push_back(name + ": " + std::to_string(rate) + " results/s over " +
                         std::to_string(kWindow.count()) + " s, below " + std::to_string(min_rate) +
                         " (90 % of input.fps " + std::to_string(fps) + ")");
    }
    fewest_packets = index == 0 ? video.packets() : std::min(fewest_packets, video.packets());
    if (!test_case.video_enabled) {
      if (video.packets() > 0) {
        problems.push_back(name + ": " + std::to_string(video.packets()) +
                           " packets on video port " + std::to_string(video_port + index) +
                           " with output.video_enabled false");
      }
      continue;
    }
    if (video.packets() == 0) {
      problems.push_back(name + ": no RTP packet on video port " +
                         std::to_string(video_port + index));
      continue;
    }
    const auto paired = std::count_if(
        stream.window_timestamps_ms.begin(), stream.window_timestamps_ms.end(),
        [&](std::int64_t timestamp_ms) { return pairs(timestamp_ms, video.timestamps()); });
    const std::size_t window_messages = stream.window_timestamps_ms.size();
    const double paired_fraction =
        window_messages == 0 ? 0.0 : static_cast<double>(paired) / window_messages;
    lowest_paired = lowest_paired < 0 ? paired_fraction : std::min(lowest_paired, paired_fraction);
    if (paired_fraction < kMinPairedFraction) {
      problems.push_back(name + ": " + std::to_string(paired) + " of " +
                         std::to_string(window_messages) +
                         " window messages pair with a video RTP timestamp, below 95 %");
    }
  }
  std::cout << label << ": " << streams << " streams, lowest " << lowest_rate
            << " results/s per stream over " << kWindow.count() << " s (floor " << min_rate << "), "
            << messages_with_objects << " messages with objects, fewest video packets "
            << fewest_packets;
  if (test_case.video_enabled) {
    std::cout << ", lowest paired fraction " << lowest_paired;
  }
  std::cout << "\n";

  for (const auto& problem : problems) {
    std::cerr << "[FAIL] " << label << " " << problem << "\n";
  }
  if (!problems.empty()) {
    std::cerr << "[FAIL] " << label << " launcher output: " << launcher_log.string() << "\n";
    return 1;
  }
  fs::remove_all(dir);
  std::cout << "[OK] " << label << "\n";
  return 0;
}

} // namespace

int main() {
  const std::string url = first_h264_url();
  if (url.empty()) {
    return skip_or_fail("set SIMANEAT_TEST_RTSP_H264_URLS or SIMANEAT_TEST_RTSP_H264_URL");
  }
  const std::string card_model = env_text("SIMANEAT_APPS_PCIE_CARD_MODEL");
  if (card_model.empty()) {
    return skip_or_fail(
        "set SIMANEAT_APPS_PCIE_CARD_MODEL to the model package's path on the card");
  }
  const std::string card_binary = env_text("SIMANEAT_APPS_PCIE_CARD_BINARY");
  const std::string card_host_env = env_text("SIMANEAT_APPS_PCIE_CARD_HOST");
  const std::string card_host = card_host_env.empty() ? kDefaultCardHost : card_host_env;
  int rc = 0;
  for (const Case& test_case : kCases) {
    try {
      if (run_case(test_case, url, card_host, card_model, card_binary) != 0) {
        rc = 1;
      }
    } catch (const std::exception& error) {
      std::cerr << "[FAIL] " << test_case.name << " " << error.what() << "\n";
      rc = 1;
    }
  }
  return rc;
}
