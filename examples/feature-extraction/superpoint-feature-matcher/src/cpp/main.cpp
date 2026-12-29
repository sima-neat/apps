// Copyright 2026 SiMa Technologies, Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Matches a live stream's SuperPoint Open keypoints to a reference frame with LightGlue (SiMa).
// The first frame with 512 keypoints becomes the reference. SuperPoint Open runs on every later
// frame, LightGlue matches its keypoints to the reference's, and Insight receives the reference on
// the left and the live frame on the right, with one line per match colored by its score.

#include "neat.h"
#include "sima_examples/config.h"
#include "sima_examples/example_utils.h"
#include "sima_examples/pull_status.h"
#include "sima_examples/rtsp_probe.h"
#include "sima_examples/stop_signals.h"
#include "utils/lightglue.h"
#include "utils/nv12_compose.h"

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <exception>
#include <filesystem>
#include <functional>
#include <future>
#include <iostream>
#include <map>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace fs = std::filesystem;
namespace neat = simaai::neat;
namespace groups = simaai::neat::nodes::groups;

namespace {

const std::vector<std::string> kModelIds = {"superpoint_open", "lightglue_sima"};
const std::map<std::string, std::string> kInputTypes = {
    {"rtsp", "rtsp"}, {"http", "http"}, {"usb", "usb"}, {"mipi", "mipi"}};
const std::map<std::string, groups::RtspCodec> kRtspCodecs = {
    {"h264", groups::RtspCodec::H264},
    {"h265", groups::RtspCodec::H265},
    {"mjpeg", groups::RtspCodec::MJPEG},
};
constexpr int kSourceTimeoutMs = 20000;
constexpr int kModelTimeoutMs = 10000;
// Frames waiting between two stages; a full queue holds back the stage before it.
constexpr std::size_t kStageQueueDepth = 2;
// Frames drawn at once, each on its own worker.
constexpr std::size_t kRenderWorkers = 3;

// A frame's NV12 pixels and its features, empty when it has fewer than 512 keypoints.
struct Frame {
  cv::Mat nv12;
  std::optional<matcher::Features> features;
};

// A bounded queue between two stages. After close, get returns the waiting items and then nothing.
// After abort, put returns false and get returns nothing.
template <typename T> class StageQueue {
public:
  bool put(T item) {
    std::unique_lock lock(mutex_);
    changed_.wait(lock, [&] { return aborted_ || items_.size() < kStageQueueDepth; });
    if (aborted_) {
      return false;
    }
    items_.push_back(std::move(item));
    changed_.notify_all();
    return true;
  }

  std::optional<T> get() {
    std::unique_lock lock(mutex_);
    changed_.wait(lock, [&] { return aborted_ || closed_ || !items_.empty(); });
    if (aborted_ || items_.empty()) {
      return std::nullopt;
    }
    T item = std::move(items_.front());
    items_.pop_front();
    changed_.notify_all();
    return item;
  }

  void close() {
    std::lock_guard lock(mutex_);
    closed_ = true;
    changed_.notify_all();
  }

  void abort() {
    std::lock_guard lock(mutex_);
    aborted_ = true;
    changed_.notify_all();
  }

private:
  std::mutex mutex_;
  std::condition_variable changed_;
  std::deque<T> items_;
  bool closed_ = false;
  bool aborted_ = false;
};

// The queues and flag the three stages share.
struct StageLinks {
  StageQueue<cv::Mat> captured;    // Stage 1 to 2: each frame's NV12 pixels.
  StageQueue<Frame> matched;       // Stage 2 to 3.
  std::atomic<bool> failed{false}; // A stage threw; the others stop.
};

// Threads that draw frames for the whole run. The destructor joins them, also when a stage throws.
class RenderPool {
public:
  RenderPool() {
    for (std::size_t i = 0; i < kRenderWorkers; ++i) {
      workers_.emplace_back([this](std::stop_token stop) { work(stop); });
    }
  }

  std::future<matcher::Rendered> submit(std::function<matcher::Rendered()> draw) {
    std::packaged_task<matcher::Rendered()> task(std::move(draw));
    auto rendered = task.get_future();
    {
      std::lock_guard lock(mutex_);
      tasks_.push_back(std::move(task));
    }
    ready_.notify_one();
    return rendered;
  }

private:
  void work(std::stop_token stop) {
    while (true) {
      std::packaged_task<matcher::Rendered()> task;
      {
        std::unique_lock lock(mutex_);
        if (!ready_.wait(lock, stop, [&] { return !tasks_.empty(); })) {
          return;
        }
        task = std::move(tasks_.front());
        tasks_.pop_front();
      }
      task(); // An exception goes to the frame's future.
    }
  }

  std::mutex mutex_;
  std::condition_variable_any ready_;
  std::deque<std::packaged_task<matcher::Rendered()>> tasks_;
  // Last, so that the threads end before the members they use.
  std::vector<std::jthread> workers_;
};

fs::path parse_args(int argc, char** argv) {
  const fs::path adjacent_config = fs::path(argv[0]).parent_path() / "config.yaml";
  fs::path config_path = fs::exists(adjacent_config)
                             ? adjacent_config
                             : sima_examples::default_config_path(SIMANEAT_APPS_EXAMPLE_SOURCE_DIR);
  const std::string usage = "usage: " + std::string(argv[0]) + " [--config <path>]";
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--help" || arg == "-h") {
      std::cout << usage << "\n";
      std::exit(0);
    }
    if (arg != "--config" || i + 1 >= argc) {
      throw std::runtime_error(usage);
    }
    config_path = argv[++i];
  }
  return config_path;
}

// The SuperPoint Open and LightGlue (SiMa) packages the two `model` entries name.
std::vector<std::string> model_paths(const sima_examples::Config& config,
                                     const fs::path& config_dir) {
  const auto models = config.mapping_list("model");
  sima_examples::require(models.size() == kModelIds.size(),
                         "model must list two entries: " + kModelIds[0] + ", then " + kModelIds[1]);
  std::vector<std::string> paths;
  for (std::size_t i = 0; i < models.size(); ++i) {
    const std::string entry = "model[" + std::to_string(i) + "]";
    const std::string id = models[i].string("id");
    sima_examples::require(id == kModelIds[i],
                           entry + ".id must be " + kModelIds[i] + ", got '" + id + "'");
    const fs::path path = config_dir / models[i].string("path");
    sima_examples::require(fs::is_regular_file(path),
                           entry + ".path does not exist: " + path.string());
    paths.push_back(path.string());
  }
  return paths;
}

// input.fps, or, when it is 0, the rate an RTSP or HTTP stream reports. The encoder needs it
// before the first frame.
int stream_fps(const sima_examples::Config& config, const std::string& input_type) {
  const int configured = config.integer("input.fps");
  if (configured > 0 || input_type == "usb" || input_type == "mipi") {
    return configured;
  }
  const std::string url = config.string("input.source");
  if (input_type == "rtsp") {
    return sima_examples::probe_rtsp_stream_info(
               url, config.boolean("input.rtsp.tcp"),
               {config.integer("input.width"), config.integer("input.height"), configured})
        .fps;
  }
  const cv::VideoCapture capture(url);
  const int fps = capture.isOpened() ? cvRound(capture.get(cv::CAP_PROP_FPS)) : 0;
  sima_examples::require(fps > 0, "could not read the frame rate of " + url + "; set input.fps");
  return fps;
}

groups::RtspDecodedInputOptions rtsp_options(const sima_examples::Config& config, int fps) {
  groups::RtspDecodedInputOptions options;
  options.url = config.string("input.source");
  options.codec = config.choice("input.codec", kRtspCodecs);
  options.tcp = config.boolean("input.rtsp.tcp");
  options.latency_ms = config.integer("input.rtsp.latency_ms");
  // H.264 and H.265 caps take only a configured rate: a probed 30 fails to negotiate on a
  // 30000/1001 stream.
  options.source_fps =
      options.codec == groups::RtspCodec::MJPEG ? fps : config.integer("input.fps");
  return options;
}

groups::HttpMjpegDecodedInputOptions http_options(const sima_examples::Config& config, int fps) {
  groups::HttpMjpegDecodedInputOptions options;
  options.url = config.string("input.source");
  options.ssl_strict = config.boolean("app.ssl_strict");
  options.source_fps = fps;
  return options;
}

// One of the camera's MJPEG modes, exactly: width, height, and frame rate.
neat::UsbCameraInputOptions usb_camera_options(const sima_examples::Config& config) {
  neat::UsbCameraInputOptions options;
  options.camera_name = config.string("input.source");
  options.width = static_cast<std::uint32_t>(config.integer("input.width"));
  options.height = static_cast<std::uint32_t>(config.integer("input.height"));
  options.framerate_num = static_cast<std::uint32_t>(config.integer("input.fps"));
  return options;
}

neat::SimaDecodeOptions usb_decode_options(const sima_examples::Config& config,
                                           neat::FormatTag decoded_format) {
  neat::SimaDecodeOptions options;
  options.type = neat::SimaDecodeType::MJPEG;
  options.out_format = decoded_format;
  options.dec_width = config.integer("input.width");
  options.dec_height = config.integer("input.height");
  options.dec_fps = config.integer("input.fps");
  return options;
}

neat::CameraInputOptions mipi_camera_options(const sima_examples::Config& config) {
  neat::CameraInputOptions options;
  // Left unset, libcamera opens its default camera.
  if (const std::string name = config.string("input.source"); !name.empty()) {
    options.camera_name = name;
  }
  options.width = static_cast<std::uint32_t>(config.integer("input.width"));
  options.height = static_cast<std::uint32_t>(config.integer("input.height"));
  options.framerate_num = static_cast<std::uint32_t>(config.integer("input.fps"));
  return options;
}

// Only the newest frames wait, so a slow consumer skips frames instead of falling behind.
neat::OutputOptions newest_frames() {
  auto options = neat::OutputOptions::Latest();
  options.max_buffers = 2;
  return options;
}

neat::RunOptions source_run_options() {
  neat::RunOptions options;
  options.preset = neat::RunPreset::Realtime;
  options.queue_depth = 2;
  options.output_memory = neat::OutputMemory::ZeroCopy;
  return options;
}

// SuperPoint Open on the frame's luma, stretched to the model input, with its best 512 keypoints
// and their descriptors decoded.
neat::Model::Options superpoint_options(int width, int height) {
  neat::Model::Options options;
  options.preprocess.kind = neat::InputKind::Image;
  options.preprocess.input_max_width = width;
  options.preprocess.input_max_height = height;
  options.preprocess.resize.mode = neat::ResizeMode::Stretch;
  options.preprocess.resize.enable = neat::AutoFlag::On;
  options.preprocess.color_convert.input_format = neat::PreprocessColorFormat::GRAY8;
  // The default mean 0 and stddev 1, marked explicit, turn normalization on: pixels / 255.
  options.preprocess.normalize.has_explicit_stats = true;
  options.decode_type = neat::BoxDecodeType::SuperPoint;
  // The decode LightGlue (SiMa) was tuned for.
  options.superpoint.profile = neat::SuperPointProfile::MagicLeapDemoV1;
  options.score_threshold = matcher::kScoreThreshold;
  options.top_k = matcher::kKeypoints;
  return options;
}

// LightGlue takes keypoint features, not images.
neat::Model::Options lightglue_options() {
  neat::Model::Options options;
  options.preprocess.kind = neat::InputKind::Tensor;
  options.preprocess.resize.enable = neat::AutoFlag::Off;
  options.preprocess.color_convert.enable = neat::AutoFlag::Off;
  options.preprocess.normalize.enable = neat::AutoFlag::Off;
  return options;
}

// Two frames in each model, so that its stages overlap, and none dropped.
neat::RunOptions pipelined_run_options() {
  neat::RunOptions options;
  options.queue_depth = 2;
  options.overflow_policy = neat::OverflowPolicy::Block;
  return options;
}

neat::InputOptions composed_input_options(int width, int height, int fps) {
  neat::InputOptions options;
  options.payload_type = neat::PayloadType::Image;
  options.format = neat::FormatTag::NV12;
  options.width = width;
  options.height = height;
  options.fps_n = fps;
  return options;
}

// The composed frames go to Insight as H.264.
groups::VideoSenderOptions video_options(const sima_examples::Config& config, int width, int height,
                                         int fps) {
  const int bitrate_kbps = config.integer("output.insight.bitrate_kbps");
  neat::SimaEncodeOptions encode;
  encode.fps = fps;
  encode.bitrate_kbps = bitrate_kbps;
  encode.level = matcher::encoder_level(width, height, fps, bitrate_kbps);
  auto options = groups::VideoSenderOptions::FromRaw(encode);
  options.host = config.string("output.insight.host");
  options.video_port_base = config.integer("output.insight.video_port_base");
  return options;
}

// The frame SuperPoint's keypoints are in (sima-neat/core#1328).
cv::Size model_input_size(const neat::Model& superpoint) {
  const auto contract = superpoint.resolved_preprocess_plan().mla_contract;
  const cv::Size size(contract.width, contract.height);
  sima_examples::require(size == matcher::kModelInputSize,
                         "SuperPoint input is " + std::to_string(size.width) + "x" +
                             std::to_string(size.height) + "; LightGlue needs 640x480");
  return size;
}

// A decoded NV12 or NV16 frame as one NV12 matrix.
cv::Mat frame_nv12(const neat::Tensor& tensor) {
  if (const auto nv12 = tensor.map_nv12_read()) {
    const auto* data = static_cast<const std::uint8_t*>(nv12->mapping.data);
    const auto& view = nv12->view;
    return matcher::nv12_from_planes(
        data, nv12->mapping.size_bytes, view.width, view.height,
        static_cast<std::size_t>(view.y - data), static_cast<std::size_t>(view.y_stride),
        static_cast<std::size_t>(view.uv - data), static_cast<std::size_t>(view.uv_stride),
        /*nv16=*/false);
  }
  const neat::Plane* y = tensor.try_plane(neat::PlaneRole::Y);
  const neat::Plane* uv = tensor.try_plane(neat::PlaneRole::UV);
  sima_examples::require(tensor.image_format() == neat::ImageSpec::PixelFormat::NV16 && y && uv &&
                             !y->strides_bytes.empty() && !uv->strides_bytes.empty(),
                         "unsupported decoded frame format: " + tensor.debug_string());
  // Core candidate: Core has no mapped NV16 view, so the payload is copied to the host first.
  const std::vector<std::uint8_t> payload = tensor.copy_payload_bytes();
  return matcher::nv12_from_planes(
      payload.data(), payload.size(), tensor.width(), tensor.height(),
      static_cast<std::size_t>(y->byte_offset), static_cast<std::size_t>(y->strides_bytes[0]),
      static_cast<std::size_t>(uv->byte_offset), static_cast<std::size_t>(uv->strides_bytes[0]),
      /*nv16=*/true);
}

// The newest decoded frame, in NV12.
cv::Mat pull_frame(neat::Run& source_run) {
  neat::Sample sample;
  neat::PullError error;
  const auto status = source_run.pull("frame", kSourceTimeoutMs, sample, &error);
  sima_examples::require(
      sima_examples::pull_status_has_sample(status, "frame", error, source_run.last_error()),
      "no frame arrived from input.source: none for " + std::to_string(kSourceTimeoutMs) + " ms");
  return frame_nv12(neat::tensors_from_sample(sample).front());
}

// The frame's Y plane, the gray image SuperPoint reads.
neat::Tensor luma_tensor(const cv::Mat& nv12) {
  return neat::Tensor::from_cv_mat(matcher::luma_plane(nv12), neat::ImageSpec::PixelFormat::GRAY8);
}

// A Float32 tensor of kKeypoints rows as a CV_32F matrix.
cv::Mat keypoint_rows(const neat::Tensor& tensor) {
  return cv::Mat(sima_examples::tensor_to_floats(tensor), /*copyData=*/true)
      .reshape(1, matcher::kKeypoints);
}

// The frame's 512 best keypoints, or nothing when SuperPoint found fewer.
std::optional<matcher::Features> decode_features(const neat::TensorList& outputs) {
  const auto decoded = neat::decode_superpoint(outputs).at(0);
  const auto& shape = decoded.keypoints.shape;
  if (shape.empty() || shape[0] < matcher::kKeypoints) {
    return std::nullopt;
  }
  sima_examples::require(shape[0] == matcher::kKeypoints,
                         "SuperPoint returned more than 512 keypoints");
  return matcher::Features{keypoint_rows(decoded.keypoints), keypoint_rows(decoded.descriptors)};
}

// One image's half of LightGlue's inputs: its keypoints' encoding and descriptors.
neat::TensorList lightglue_inputs(const matcher::Features& features) {
  neat::TensorList inputs;
  for (const cv::Mat& rows :
       {matcher::lightglue_encoding(features.keypoints), features.descriptors}) {
    const cv::Mat contiguous = rows.isContinuous() ? rows : rows.clone();
    const float* values = contiguous.ptr<float>();
    inputs.push_back(neat::Tensor::from_vector(
        std::vector<float>(values, values + contiguous.total()), {1, 1, rows.rows, rows.cols}));
  }
  return inputs;
}

// LightGlue's inputs: the reference's half, then the live frame's.
neat::TensorList paired_inputs(neat::TensorList reference, const neat::TensorList& live) {
  reference.insert(reference.end(), live.begin(), live.end());
  return reference;
}

neat::Plane image_plane(neat::PlaneRole role, std::int64_t offset, int rows, int width, int pitch) {
  neat::Plane plane;
  plane.role = role;
  plane.byte_offset = offset;
  plane.shape = {rows, width};
  plane.strides_bytes = {pitch, 1};
  return plane;
}

// An NV12 matrix as an EV74 tensor in the encoder's layout, padded where it is not aligned.
neat::Tensor encoder_tensor(const cv::Mat& nv12) {
  const int height = matcher::nv12_height(nv12);
  const int width = nv12.cols;
  const auto [padded, pitch, rows] = matcher::pad_nv12_for_encoder(nv12);
  neat::Tensor tensor = neat::Tensor::from_cv_mat_view(padded, neat::ImageSpec::PixelFormat::GRAY8);
  // Core candidate: from_cv_mat_view does not describe padded NV12 planes, so they are set here.
  tensor.semantic.image = neat::ImageSpec{neat::ImageSpec::PixelFormat::NV12, ""};
  tensor.shape = {height, width};
  tensor.strides_bytes = {pitch, 1};
  tensor.planes = {
      image_plane(neat::PlaneRole::Y, 0, height, width, pitch),
      image_plane(neat::PlaneRole::UV, std::int64_t{pitch} * rows, height / 2, width, pitch)};
  return tensor.cvu();
}

// The first frame with 512 keypoints, or nothing when the run stops first.
std::optional<Frame> capture_reference(neat::Run& source_run,
                                       neat::Model::Runner& superpoint_runner,
                                       const std::atomic<bool>& stop) {
  while (!stop) {
    const cv::Mat nv12 = pull_frame(source_run);
    auto features = decode_features(
        superpoint_runner.run(neat::TensorList{luma_tensor(nv12)}, kModelTimeoutMs));
    if (features) {
      return Frame{nv12, std::move(features)};
    }
  }
  return std::nullopt;
}

// Stage 1: each newest frame's luma into SuperPoint and its pixels to stage 2, until `frames`
// (0: no limit) or a stop signal.
void capture_frames(neat::Run& source_run, neat::Model::Runner& superpoint_runner, int frames,
                    const std::atomic<bool>& stop, StageLinks& links) {
  for (int count = 0; !stop && !links.failed && (frames == 0 || count < frames); ++count) {
    cv::Mat nv12 = pull_frame(source_run);
    if (!superpoint_runner.push(neat::TensorList{luma_tensor(nv12)})) {
      throw std::runtime_error("SuperPoint rejected a frame");
    }
    if (!links.captured.put(std::move(nv12))) {
      return;
    }
  }
  links.captured.close();
  superpoint_runner.close_input();
}

// Stage 2: each frame's SuperPoint features into LightGlue, beside the reference's.
void match_frames(neat::Model::Runner& superpoint_runner, neat::Model::Runner& lightglue_runner,
                  const neat::TensorList& reference_inputs, StageLinks& links) {
  while (auto nv12 = links.captured.get()) {
    const neat::TensorList outputs = superpoint_runner.pull(kModelTimeoutMs).tensors;
    if (outputs.empty()) {
      if (links.failed) {
        return;
      }
      throw std::runtime_error("SuperPoint returned no output for " +
                               std::to_string(kModelTimeoutMs) + " ms");
    }
    auto features = decode_features(outputs);
    if (features &&
        !lightglue_runner.push(paired_inputs(reference_inputs, lightglue_inputs(*features)))) {
      throw std::runtime_error("LightGlue rejected a frame");
    }
    if (!links.matched.put(Frame{std::move(*nv12), std::move(features)})) {
      return;
    }
  }
  lightglue_runner.close_input();
  links.matched.close();
}

// One frame's matches drawn beside the reference. `scores` is empty for a frame not matched.
matcher::Rendered render(const Frame& reference, const Frame& frame,
                         const std::vector<float>& scores, cv::Point2f point_scale, float threshold,
                         double fps, bool sample_inliers) {
  if (!frame.features) {
    const std::string status =
        "LightGlue: fewer than " + std::to_string(matcher::kKeypoints) + " keypoints, not matched";
    return {matcher::compose_frame(reference.nv12, frame.nv12, {}, {}, status), {}, {}};
  }
  const auto lines =
      matcher::match_lines(matcher::lightglue_matches(scores, threshold), *reference.features,
                           *frame.features, point_scale, reference.nv12.cols);
  const int count = static_cast<int>(lines.endpoints.size());
  const std::string status = cv::format("LightGlue: %d matches, %.1f fps", count, fps);
  matcher::Rendered rendered{matcher::compose_frame(reference.nv12, frame.nv12, lines,
                                                    matcher::color_steps(lines.scores, threshold),
                                                    status),
                             count,
                             {}};
  if (sample_inliers) {
    rendered.inlier_ratio = matcher::inlier_ratio(lines.endpoints);
  }
  return rendered;
}

// Stage 3: each frame's matches drawn beside the reference on worker threads, and sent to Insight
// in order.
void publish_frames(const sima_examples::Config& config, neat::Model::Runner& lightglue_runner,
                    neat::Run& insight_run, const Frame& reference, cv::Point2f point_scale,
                    matcher::MatchStats& stats, StageLinks& links) {
  const auto threshold = static_cast<float>(config.number("app.match_threshold"));
  const fs::path save_dir = config.string("output.dir");
  const int save_every = config.integer("output.save_every");
  const auto send = [&](const matcher::Rendered& rendered) {
    if (!insight_run.push(neat::TensorList{encoder_tensor(rendered.canvas)})) {
      throw std::runtime_error("Insight video push failed");
    }
    stats.record(rendered, sima_examples::time_ms() / 1000.0);
    if (!save_dir.empty() && save_every > 0 && stats.frames % save_every == 0) {
      const fs::path path = save_dir / cv::format("frame_%06d.jpg", stats.frames);
      cv::Mat bgr;
      cv::cvtColor(rendered.canvas, bgr, cv::COLOR_YUV2BGR_NV12);
      sima_examples::require(cv::imwrite(path.string(), bgr), "could not save " + path.string());
    }
  };

  RenderPool pool;
  std::deque<std::future<matcher::Rendered>> rendering;
  for (int received = 0; auto frame = links.matched.get(); ++received) {
    std::vector<float> scores;
    if (frame->features) {
      const neat::TensorList outputs = lightglue_runner.pull(kModelTimeoutMs).tensors;
      if (outputs.empty()) {
        if (links.failed) {
          return;
        }
        throw std::runtime_error("LightGlue returned no output for " +
                                 std::to_string(kModelTimeoutMs) + " ms");
      }
      // Copied, so that the runner reuses its output while the workers draw.
      scores = sima_examples::tensor_to_floats(outputs.front());
    }
    const bool sample_inliers = received % matcher::kInlierSampleInterval == 0;
    rendering.push_back(
        pool.submit([&reference, point_scale, threshold, sample_inliers, frame = std::move(*frame),
                     scores = std::move(scores), fps = stats.recent_fps()] {
          return render(reference, frame, scores, point_scale, threshold, fps, sample_inliers);
        }));
    if (rendering.size() == kRenderWorkers) {
      send(rendering.front().get());
      rendering.pop_front();
    }
  }
  for (; !rendering.empty(); rendering.pop_front()) {
    send(rendering.front().get());
  }
}

int run_app(const fs::path& config_path) {
  const auto config = sima_examples::Config::load(config_path);
  const auto packages = model_paths(config, fs::absolute(config_path).parent_path());
  const std::string input_type = config.choice("input.type", kInputTypes);
  const int fps = stream_fps(config, input_type);
  if (const std::string dir = config.string("output.dir"); !dir.empty()) {
    fs::create_directories(dir);
  }
  // Frames run in parallel on the example's own threads, so each OpenCV call uses one.
  cv::setNumThreads(1);
  const std::atomic<bool>& stop = sima_examples::stop_on_signals();

  neat::Graph source("source");
  if (input_type == "rtsp") {
    source.add(groups::RtspDecodedInput(rtsp_options(config, fps)));
  } else if (input_type == "http") {
    source.add(groups::HttpMjpegDecodedInput(http_options(config, fps)));
  } else if (input_type == "usb") {
    const auto camera_options = usb_camera_options(config);
    const auto camera = neat::usb_camera_info(camera_options);
    source.add(neat::nodes::UsbCameraInput(camera_options, camera));
    source.add(neat::nodes::SimaDecode(usb_decode_options(config, camera.decoded_format)));
  } else {
    source.add(neat::nodes::CameraInput(mipi_camera_options(config)));
  }
  source.add(neat::nodes::Output("frame", newest_frames()));

  // When a step throws, the destructors close the runs in reverse order.
  neat::Run source_run = source.build(source_run_options());
  const cv::Mat first = pull_frame(source_run);
  const int width = first.cols;
  const int height = matcher::nv12_height(first);

  neat::Model superpoint(packages[0], superpoint_options(width, height));
  const cv::Size model_size = model_input_size(superpoint);
  const cv::Point2f point_scale(static_cast<float>(width) / static_cast<float>(model_size.width),
                                static_cast<float>(height) / static_cast<float>(model_size.height));
  auto superpoint_runner =
      superpoint.build(neat::TensorList{luma_tensor(first)}, {}, pipelined_run_options());
  const auto reference = capture_reference(source_run, superpoint_runner, stop);
  if (!reference) {
    return 0;
  }

  // The reference's inputs are made once and sent with every live frame's.
  const neat::TensorList reference_inputs = lightglue_inputs(*reference->features);
  neat::Model lightglue(packages[1], lightglue_options());
  auto lightglue_runner = lightglue.build(paired_inputs(reference_inputs, reference_inputs), {},
                                          pipelined_run_options());

  neat::Graph insight("insight");
  insight.add(neat::nodes::Input(composed_input_options(2 * width, height, fps)));
  insight.add(groups::VideoSender(video_options(config, 2 * width, height, fps)));
  const cv::Mat seed = cv::Mat::zeros(first.rows, 2 * width, CV_8UC1);
  neat::Run insight_run = insight.build(neat::TensorList{encoder_tensor(seed)});

  const std::string receiver = config.string("output.insight.host") + ":" +
                               std::to_string(config.integer("output.insight.video_port_base"));
  std::cout << "source=" << input_type << " stream=" << width << "x" << height << "@" << fps
            << " matcher=LightGlue insight=" << receiver << std::endl;

  matcher::MatchStats stats;
  StageLinks links;
  std::exception_ptr first_error;
  std::once_flag error_once;
  // Runs one stage. Its error stops the others and is thrown after they end.
  const auto run_stage = [&](const auto& stage) {
    try {
      stage();
    } catch (...) {
      std::call_once(error_once, [&] { first_error = std::current_exception(); });
      links.failed = true;
      links.captured.abort();
      links.matched.abort();
      superpoint_runner.close_input();
      lightglue_runner.close_input();
    }
  };
  {
    const std::jthread matching(run_stage, [&] {
      match_frames(superpoint_runner, lightglue_runner, reference_inputs, links);
    });
    const std::jthread publishing(run_stage, [&] {
      publish_frames(config, lightglue_runner, insight_run, *reference, point_scale, stats, links);
    });
    run_stage([&] {
      capture_frames(source_run, superpoint_runner, config.integer("inference.frames"), stop,
                     links);
    });
  }
  if (first_error) {
    std::rethrow_exception(first_error);
  }
  insight_run.close();
  lightglue_runner.close();
  superpoint_runner.close();
  source_run.close();

  // std::endl flushes the summary even if the process later ends without flushing stdout
  // (sima-neat/apps#673).
  std::cout << stats.summary() << " video_sender=" << receiver << std::endl;
  return 0;
}

} // namespace

int main(int argc, char** argv) {
  try {
    return run_app(parse_args(argc, argv));
  } catch (const std::exception& error) {
    std::cerr << "[ERR] " << error.what() << "\n";
    return 1;
  }
}
