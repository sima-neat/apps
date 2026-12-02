#include "sima_examples/testing/test_process.h"

#include <array>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <signal.h>
#include <sstream>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

namespace fs = std::filesystem;

namespace sima_examples::testing {

const char* env_or_null(const char* key) {
  const char* value = std::getenv(key);
  return (value && *value) ? value : nullptr;
}

int env_int_or_default(const char* key, int default_value) {
  const char* raw = env_or_null(key);
  if (!raw)
    return default_value;
  return std::atoi(raw);
}

namespace {

std::vector<std::string> split_csv(const std::string& raw) {
  std::vector<std::string> out;
  std::istringstream ss(raw);
  std::string token;
  while (std::getline(ss, token, ',')) {
    const std::size_t start = token.find_first_not_of(" \t\r\n");
    if (start == std::string::npos) {
      continue;
    }
    const std::size_t end = token.find_last_not_of(" \t\r\n");
    out.push_back(token.substr(start, end - start + 1));
  }
  return out;
}

} // namespace

std::vector<std::string> rtsp_h264_urls_from_env() {
  if (const char* urls = env_or_null("SIMANEAT_TEST_RTSP_H264_URLS")) {
    return split_csv(urls);
  }
  if (const char* url = env_or_null("SIMANEAT_TEST_RTSP_H264_URL")) {
    return {url};
  }
  return {};
}

std::vector<std::string> rtsp_h265_urls_from_env() {
  if (const char* urls = env_or_null("SIMANEAT_TEST_RTSP_H265_URLS")) {
    return split_csv(urls);
  }
  if (const char* url = env_or_null("SIMANEAT_TEST_RTSP_H265_URL")) {
    return {url};
  }
  return {};
}

std::vector<std::string> rtsp_mjpeg_urls_from_env() {
  if (const char* urls = env_or_null("SIMANEAT_TEST_RTSP_MJPEG_URLS")) {
    return split_csv(urls);
  }
  if (const char* url = env_or_null("SIMANEAT_TEST_RTSP_MJPEG_URL")) {
    return {url};
  }
  return {};
}

const char* env_or_skip(const char* key, const char* description) {
  const char* value = env_or_null(key);
  if (value)
    return value;

  if (require_e2e_mode()) {
    std::cerr << "[FAIL] " << key << " is required (" << description
              << ") but not set. Set it or unset SIMANEAT_APPS_TEST_REQUIRE_E2E.\n";
    std::exit(1);
  }

  std::cerr << "[SKIP] set " << key << " (" << description << ") to run this test\n";
  std::exit(kSkipCode);
}

bool require_e2e_mode() {
  const char* require = env_or_null("SIMANEAT_APPS_TEST_REQUIRE_E2E");
  return require && std::string(require) == "1";
}

int skip_or_fail(const std::string& reason) {
  if (require_e2e_mode()) {
    std::cerr << "[FAIL] " << reason << "\n";
    return 1;
  }
  std::cerr << "[SKIP] " << reason << "\n";
  return kSkipCode;
}

// ---------------------------------------------------------------------------
// Process management
// ---------------------------------------------------------------------------

namespace {

bool child_exited(pid_t pid, int& status_out) {
  const pid_t rc = ::waitpid(pid, &status_out, WNOHANG);
  return rc == pid;
}

// Stop the child the way an operator would: SIGINT, which every application
// here handles, then SIGTERM and SIGKILL only if it ignores that. Reports the
// wait status and the signal that finally ended it.
void stop_child(pid_t pid, int& status_out, int& signal_out) {
  status_out = 0;
  signal_out = 0;
  if (pid <= 0)
    return;
  const struct {
    int signal;
    int grace_ticks; // 100 ms each
  } steps[] = {{SIGINT, 100}, {SIGTERM, 50}};
  for (const auto& step : steps) {
    (void)::kill(pid, step.signal);
    signal_out = step.signal;
    for (int i = 0; i < step.grace_ticks; ++i) {
      if (child_exited(pid, status_out))
        return;
      ::usleep(100000);
    }
  }
  (void)::kill(pid, SIGKILL);
  signal_out = SIGKILL;
  (void)::waitpid(pid, &status_out, 0);
}

int exit_code_from_status(int status) {
  return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

std::string read_fd(int fd) {
  std::string result;
  std::array<char, 4096> buf;
  while (true) {
    const ssize_t n = ::read(fd, buf.data(), buf.size());
    if (n <= 0)
      break;
    result.append(buf.data(), static_cast<size_t>(n));
  }
  return result;
}

std::string shell_quote(const std::string& value) {
  std::string quoted = "'";
  for (char c : value) {
    if (c == '\'') {
      quoted += "'\\''";
    } else {
      quoted += c;
    }
  }
  quoted += "'";
  return quoted;
}

std::string command_line(const std::string& binary, const std::vector<std::string>& args) {
  std::string command = shell_quote(binary);
  for (const auto& arg : args) {
    command += " " + shell_quote(arg);
  }
  return command;
}

fs::path artifact_dir_from_config_arg(const std::vector<std::string>& args) {
  for (std::size_t i = 0; i + 1 < args.size(); ++i) {
    if (args[i] != "--config") {
      continue;
    }
    const fs::path config_path(args[i + 1]);
    const fs::path parent = config_path.parent_path();
    if (!parent.empty() && fs::exists(parent)) {
      return parent;
    }
  }
  return {};
}

void write_process_artifacts(const fs::path& dir, const std::string& command,
                             const ProcessResult& result) {
  const char* write_logs = env_or_null("SIMANEAT_APPS_TEST_WRITE_PROCESS_LOGS");
  if (dir.empty() || (write_logs && std::string(write_logs) == "0")) {
    return;
  }
  std::ofstream(dir / "command.txt") << command << "\n";
  std::ofstream(dir / "stdout.log") << result.stdout_text;
  std::ofstream(dir / "stderr.log") << result.stderr_text;
}

} // namespace

ProcessResult spawn_and_wait(const std::string& binary, const std::vector<std::string>& args,
                             int timeout_ms) {
  const fs::path artifact_dir = artifact_dir_from_config_arg(args);
  const std::string command = command_line(binary, args);
  int stdout_pipe[2];
  int stderr_pipe[2];
  if (::pipe(stdout_pipe) < 0 || ::pipe(stderr_pipe) < 0) {
    ProcessResult result{-1, "", std::string("pipe failed: ") + std::strerror(errno)};
    write_process_artifacts(artifact_dir, command, result);
    return result;
  }

  std::vector<std::string> arg_storage;
  arg_storage.push_back(binary);
  for (auto& a : args) {
    arg_storage.push_back(a);
  }

  std::vector<char*> child_argv;
  child_argv.reserve(arg_storage.size() + 1);
  for (auto& s : arg_storage) {
    child_argv.push_back(s.data());
  }
  child_argv.push_back(nullptr);

  const pid_t pid = ::fork();
  if (pid < 0) {
    ProcessResult result{-1, "", std::string("fork failed: ") + std::strerror(errno)};
    write_process_artifacts(artifact_dir, command, result);
    return result;
  }

  if (pid == 0) {
    // Child
    ::close(stdout_pipe[0]);
    ::close(stderr_pipe[0]);
    ::dup2(stdout_pipe[1], STDOUT_FILENO);
    ::dup2(stderr_pipe[1], STDERR_FILENO);
    ::close(stdout_pipe[1]);
    ::close(stderr_pipe[1]);
    ::execv(binary.c_str(), child_argv.data());
    _exit(127);
  }

  // Parent
  ::close(stdout_pipe[1]);
  ::close(stderr_pipe[1]);

  // Wait with timeout
  int elapsed_ms = 0;
  int status = 0;
  while (!child_exited(pid, status)) {
    if (timeout_ms > 0 && elapsed_ms >= timeout_ms) {
      int stop_status = 0;
      int stop_signal = 0;
      stop_child(pid, stop_status, stop_signal);
      auto out = read_fd(stdout_pipe[0]);
      auto err = read_fd(stderr_pipe[0]);
      ::close(stdout_pipe[0]);
      ::close(stderr_pipe[0]);
      err += "\n[test_process] killed after timeout (" + std::to_string(timeout_ms) + "ms)";
      ProcessResult result{-1, std::move(out), std::move(err)};
      write_process_artifacts(artifact_dir, command, result);
      return result;
    }
    ::usleep(50000); // 50ms
    elapsed_ms += 50;
  }

  auto out = read_fd(stdout_pipe[0]);
  auto err = read_fd(stderr_pipe[0]);
  ::close(stdout_pipe[0]);
  ::close(stderr_pipe[0]);

  int exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
  ProcessResult result{exit_code, std::move(out), std::move(err)};
  write_process_artifacts(artifact_dir, command, result);
  return result;
}

// test_frames.cpp declares these for its saved-frame checks and spawn_until_output_files().
namespace detail {

bool is_output_file(const fs::directory_entry& entry) {
  return entry.is_regular_file() && entry.path().filename() != "config.yaml";
}

// The one loop behind spawn_until() and spawn_until_output_files(): fork, poll
// `ready` while the child runs, stop it once ready, or report a timeout.
ProcessResult spawn_until_ready(const std::string& binary, const std::vector<std::string>& args,
                                const std::function<bool()>& ready,
                                const std::function<void()>& on_stopped, int timeout_ms) {
  const fs::path artifact_dir = artifact_dir_from_config_arg(args);
  const std::string command = command_line(binary, args);
  int stdout_pipe[2];
  int stderr_pipe[2];
  if (::pipe(stdout_pipe) < 0 || ::pipe(stderr_pipe) < 0) {
    ProcessResult result{-1, "", std::string("pipe failed: ") + std::strerror(errno)};
    write_process_artifacts(artifact_dir, command, result);
    return result;
  }

  std::vector<std::string> arg_storage;
  arg_storage.push_back(binary);
  for (auto& a : args) {
    arg_storage.push_back(a);
  }

  std::vector<char*> child_argv;
  child_argv.reserve(arg_storage.size() + 1);
  for (auto& s : arg_storage) {
    child_argv.push_back(s.data());
  }
  child_argv.push_back(nullptr);

  const pid_t pid = ::fork();
  if (pid < 0) {
    ProcessResult result{-1, "", std::string("fork failed: ") + std::strerror(errno)};
    write_process_artifacts(artifact_dir, command, result);
    return result;
  }

  if (pid == 0) {
    ::close(stdout_pipe[0]);
    ::close(stderr_pipe[0]);
    ::dup2(stdout_pipe[1], STDOUT_FILENO);
    ::dup2(stderr_pipe[1], STDERR_FILENO);
    ::close(stdout_pipe[1]);
    ::close(stderr_pipe[1]);
    ::execv(binary.c_str(), child_argv.data());
    _exit(127);
  }

  ::close(stdout_pipe[1]);
  ::close(stderr_pipe[1]);

  // Wall-clock time, not a count of iterations: `ready` may block (a listener poll, for
  // instance), and the timeout must still mean what the caller said.
  const auto started = std::chrono::steady_clock::now();
  const auto timed_out = [&] {
    if (timeout_ms <= 0) {
      return false;
    }
    const auto elapsed = std::chrono::steady_clock::now() - started;
    return std::chrono::duration_cast<std::chrono::milliseconds>(elapsed).count() >= timeout_ms;
  };
  int status = 0;
  while (!child_exited(pid, status)) {
    if (timed_out()) {
      int stop_status = 0;
      int stop_signal = 0;
      stop_child(pid, stop_status, stop_signal);
      auto out = read_fd(stdout_pipe[0]);
      auto err = read_fd(stderr_pipe[0]);
      ::close(stdout_pipe[0]);
      ::close(stderr_pipe[0]);
      err += "\n[test_process] killed after timeout (" + std::to_string(timeout_ms) + "ms)";
      ProcessResult result{-1, std::move(out), std::move(err)};
      write_process_artifacts(artifact_dir, command, result);
      return result;
    }
    // Readiness reached after the deadline passed is not readiness: `ready` may block,
    // and the next iteration reports the timeout instead.
    if (ready() && !timed_out()) {
      int stop_status = 0;
      int stop_signal = 0;
      stop_child(pid, stop_status, stop_signal);
      if (on_stopped) {
        on_stopped();
      }
      auto out = read_fd(stdout_pipe[0]);
      auto err = read_fd(stderr_pipe[0]);
      ::close(stdout_pipe[0]);
      ::close(stderr_pipe[0]);
      // The real exit status, not a stand-in 0: whether the application shut
      // down cleanly is part of what the suite proves. See exit_problem().
      ProcessResult result{exit_code_from_status(stop_status), std::move(out), std::move(err)};
      result.stopped_by_harness = true;
      result.stop_signal = stop_signal;
      write_process_artifacts(artifact_dir, command, result);
      return result;
    }
    ::usleep(100000);
  }

  auto out = read_fd(stdout_pipe[0]);
  auto err = read_fd(stderr_pipe[0]);
  ::close(stdout_pipe[0]);
  ::close(stderr_pipe[0]);

  int exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
  ProcessResult result{exit_code, std::move(out), std::move(err)};
  write_process_artifacts(artifact_dir, command, result);
  return result;
}

} // namespace detail

ProcessResult spawn_until(const std::string& binary, const std::vector<std::string>& args,
                          const std::function<bool()>& ready, int timeout_ms) {
  return detail::spawn_until_ready(binary, args, ready, nullptr, timeout_ms);
}

// ---------------------------------------------------------------------------
// Filesystem helpers
// ---------------------------------------------------------------------------

std::string create_test_output_dir(const std::string& example_name, const std::string& test_name) {
  const char* out_root_raw = env_or_null("SIMANEAT_APPS_TEST_OUTPUT_DIR");
  const char* apps_root_raw = env_or_null("APPS_ROOT");
  const fs::path base_root = out_root_raw
                                 ? fs::path(out_root_raw)
                                 : fs::path(apps_root_raw ? apps_root_raw : ".") / "sandbox-test";
  const fs::path run_dir = base_root / "cpp" / example_name / test_name;
  const fs::path out_dir = run_dir / "out";
  std::error_code ec;
  fs::remove_all(run_dir, ec);
  if (ec) {
    std::cerr << "[ERR] failed to clear output directory '" << run_dir.string()
              << "': " << ec.message() << "\n";
    return "";
  }
  fs::create_directories(out_dir, ec);
  if (ec) {
    std::cerr << "[ERR] failed to create output directory '" << out_dir.string()
              << "': " << ec.message() << "\n";
    return "";
  }
  return out_dir.string();
}

std::string create_test_scratch_dir(const std::string& example_name, const std::string& test_name) {
  const fs::path run_dir =
      fs::temp_directory_path() / "neat-apps-test-scratch" / "cpp" / example_name / test_name;
  std::error_code ec;
  fs::remove_all(run_dir, ec);
  if (ec) {
    std::cerr << "[ERR] failed to clear scratch directory '" << run_dir.string()
              << "': " << ec.message() << "\n";
    return "";
  }
  fs::create_directories(run_dir, ec);
  if (ec) {
    std::cerr << "[ERR] failed to create scratch directory '" << run_dir.string()
              << "': " << ec.message() << "\n";
    return "";
  }
  return run_dir.string();
}

void remove_dir(const std::string& path) {
  const char* keep_raw = env_or_null("SIMANEAT_APPS_TEST_KEEP_OUTPUT");
  const fs::path target(path);
  const bool is_scratch = target.string().find("neat-apps-test-scratch") != std::string::npos;
  if (keep_raw && std::string(keep_raw) == "1" && !is_scratch) {
    return;
  }
  std::error_code ec;
  fs::remove_all(target.filename() == "out" ? target.parent_path() : target, ec);
}

int count_output_files(const std::string& dir) {
  int count = 0;
  std::error_code ec;
  for (fs::recursive_directory_iterator entry(dir, ec), end; entry != end && !ec;
       entry.increment(ec)) {
    if (detail::is_output_file(*entry))
      ++count;
  }
  return count;
}

bool all_output_files_nonempty(const std::string& dir) {
  std::error_code ec;
  for (fs::recursive_directory_iterator entry(dir, ec), end; entry != end && !ec;
       entry.increment(ec)) {
    if (detail::is_output_file(*entry) && entry->file_size() == 0)
      return false;
  }
  return true;
}

std::string exit_problem(const ProcessResult& result) {
  if (!result.stopped_by_harness) {
    return result.exit_code == 0 ? "" : "exit code " + std::to_string(result.exit_code);
  }
  if (result.stop_signal != SIGINT) {
    return "ignored SIGINT and had to be stopped with " +
           std::string(result.stop_signal == SIGKILL ? "SIGKILL" : "SIGTERM") + " (exit " +
           std::to_string(result.exit_code) + "); its shutdown path never ran";
  }
  if (result.exit_code == 0 || result.exit_code == 130) {
    return "";
  }
  if (result.exit_code < 0) {
    return "died from SIGINT instead of shutting down cleanly";
  }
  return "exited " + std::to_string(result.exit_code) +
         " after SIGINT instead of shutting down cleanly (expected 0 or 130)";
}

} // namespace sima_examples::testing
