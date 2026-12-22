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

// Tracks people in one to four RTSP streams with YOLO26 and BlazePose Heavy. Every stream's
// video, the 2D landmarks over it, and the 3D world landmarks go to Insight, one channel per
// stream.

#include "utils/pose.h"

#include "neat.h"
#include "sima_examples/config.h"
#include "sima_examples/example_utils.h"
#include "sima_examples/pull_status.h"
#include "sima_examples/rtsp_probe.h"
#include "sima_examples/stop_signals.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <map>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace fs = std::filesystem;
namespace neat = simaai::neat;
namespace groups = simaai::neat::nodes::groups;

namespace {

// How long a round with no new frame waits on one camera before it polls them all again.
constexpr int kIdleWaitMs = 5;
constexpr int kMaxDetections = 100; // Boxes YOLO26 keeps per frame, before the person filter.
// How long one model call may wait; past it, run() throws and the application stops instead of
// hanging.
constexpr int kInferenceTimeoutMs = 5000;

const std::map<std::string, groups::RtspCodec> kRtspCodecs = {
    {"h264", groups::RtspCodec::H264},
    {"h265", groups::RtspCodec::H265},
};
const std::map<std::string, neat::SimaDecodeType> kDecodeTypes = {
    {"h264", neat::SimaDecodeType::H264},
    {"h265", neat::SimaDecodeType::H265},
};

fs::path parse_args(int argc, char** argv) {
  const fs::path adjacent_config = fs::path(argv[0]).parent_path() / "config.yaml";
  fs::path config_path = fs::exists(adjacent_config)
                             ? adjacent_config
                             : sima_examples::default_config_path(SIMANEAT_APPS_EXAMPLE_SOURCE_DIR);
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--config" && i + 1 < argc) {
      config_path = argv[++i];
    } else {
      throw std::runtime_error("usage: " + std::string(argv[0]) + " [--config <path>]");
    }
  }
  return config_path;
}

// YOLO26 on decoded NV12 frames of any stream, with the boxes decoded.
neat::Model::Options detector_options(const sima_examples::Config& config,
                                      const std::vector<sima_examples::RtspStreamInfo>& streams) {
  neat::Model::Options options;
  options.preprocess.kind = neat::InputKind::Image;
  options.preprocess.color_convert.input_format = neat::PreprocessColorFormat::NV12;
  for (const auto& stream : streams) {
    options.preprocess.input_max_width = std::max(options.preprocess.input_max_width, stream.width);
    options.preprocess.input_max_height =
        std::max(options.preprocess.input_max_height, stream.height);
  }
  options.preprocess.preset = neat::NormalizePreset::COCO_YOLO;
  options.decode_type = neat::BoxDecodeType::YoloV26;
  options.score_threshold = config.number("inference.min_score");
  options.nms_iou_threshold = config.number("inference.nms_iou");
  options.top_k = kMaxDetections;
  return options;
}

// BlazePose on the host's RGB person crops.
neat::Model::Options pose_options() {
  neat::Model::Options options;
  options.preprocess.kind = neat::InputKind::Image;
  options.preprocess.color_convert.input_format = neat::PreprocessColorFormat::RGB;
  // The default mean 0 and stddev 1, marked explicit, turn normalization on: pixels / 255.
  options.preprocess.normalize.has_explicit_stats = true;
  options.preprocess.input_max_width = pose::kInputSize;
  options.preprocess.input_max_height = pose::kInputSize;
  // Core would convert every output to float32, the segmentation mask nothing reads included. The
  // pose converts only the values it uses.
  options.inference_terminal.mla_only = true;
  return options;
}

groups::RtspEncodedInputOptions rtsp_options(const sima_examples::Config& config,
                                             const std::string& url,
                                             const sima_examples::RtspStreamInfo& stream) {
  groups::RtspEncodedInputOptions options;
  options.url = url;
  options.codec = config.choice("input.codec", kRtspCodecs);
  options.tcp = config.boolean("input.rtsp.tcp");
  options.latency_ms = config.integer("input.rtsp.latency_ms");
  options.source_fps = config.integer("input.fps");
  options.auto_caps_from_stream = options.source_fps == 0;
  if (options.codec == groups::RtspCodec::H264) {
    options.fallback_h264_width = stream.width;
    options.fallback_h264_height = stream.height;
    options.fallback_h264_fps = stream.fps;
  }
  return options;
}

// Hardware decode to NV12 frames at the stream's size, ending at the "frames" output. The output
// keeps only the newest frame, so a stream the host is behind on skips frames instead of delaying
// its video.
neat::Graph decoder_graph(const sima_examples::Config& config,
                          const sima_examples::RtspStreamInfo& stream) {
  neat::SimaDecodeOptions decode;
  decode.type = config.choice("input.codec", kDecodeTypes);
  decode.dec_width = stream.width;
  decode.dec_height = stream.height;
  neat::Graph graph("decoder");
  graph.add(neat::nodes::SimaDecode(std::move(decode)));
  graph.add(neat::nodes::Output("frames", neat::OutputOptions::Latest()));
  return graph;
}

std::string stream_id(int index) {
  return "stream" + std::to_string(index);
}

// Send the encoded stream to Insight unchanged, on video port base + index.
groups::VideoSenderOptions video_options(const sima_examples::Config& config, int index) {
  auto options = groups::VideoSenderOptions::Passthrough(config.choice("input.codec", kRtspCodecs));
  options.host = config.string("output.insight.host");
  options.channel = index;
  options.video_port_base = config.integer("output.insight.video_port_base");
  return options;
}

neat::MetadataSenderOptions metadata_options(const sima_examples::Config& config, int index) {
  neat::MetadataSenderOptions options;
  options.host = config.string("output.insight.host");
  options.channel = index;
  options.metadata_port_base = config.integer("output.insight.metadata_port_base");
  return options;
}

neat::RunOptions run_options() {
  neat::RunOptions options;
  options.preset = neat::RunPreset::Realtime;
  options.output_memory = neat::OutputMemory::ZeroCopy;
  return options;
}

// A black crop, which the build runs once to plan BlazePose for its input size.
neat::TensorList pose_seed() {
  return {neat::Tensor::from_cv_mat(cv::Mat::zeros(pose::kInputSize, pose::kInputSize, CV_8UC3),
                                    neat::ImageSpec::PixelFormat::RGB)};
}

neat::Tensor frame_tensor(const neat::Sample& sample) {
  const auto tensors = neat::tensors_from_sample(sample, /*require_nonempty=*/false);
  sima_examples::require(tensors.size() == 1 && tensors.front().map_nv12_read().has_value(),
                         "expected one decoded NV12 frame");
  return tensors.front();
}

// The stream's newest decoded frame, or nothing when none arrived within timeout_ms. Throws when
// the stream's run stopped.
std::optional<neat::Sample> pull_frame(neat::Run& run, int timeout_ms) {
  neat::Sample sample;
  neat::PullError error;
  const auto status = run.pull("frames", timeout_ms, sample, &error);
  if (!sima_examples::pull_status_has_sample(status, "frames", error, run.last_error())) {
    return std::nullopt;
  }
  return sample;
}

// A BlazePose output's BF16 values, read in place while the mapping lives.
std::span<const std::uint16_t> bf16_values(const neat::Tensor& output,
                                           const neat::Mapping& mapping) {
  sima_examples::require(output.dtype == neat::TensorDType::BFloat16 && output.is_contiguous() &&
                             mapping.data != nullptr,
                         "BlazePose returned an output that is not contiguous BF16: use "
                         "blazepose_ghum_heavy from the model browser");
  return {static_cast<const std::uint16_t*>(mapping.data),
          output.dense_bytes_tight() / sizeof(std::uint16_t)};
}

// The poses of one frame: YOLO26 refreshes the tracked people when due, and BlazePose runs on a
// crop around each of them.
std::vector<pose::Pose> estimate_poses(const neat::Tensor& frame, pose::RoiTracker& tracker,
                                       neat::Model::Runner& detector,
                                       neat::Model::Runner& blazepose,
                                       const sima_examples::Config& config) {
  const int max_people = config.integer("inference.max_detections");
  const auto nv12 = frame.map_nv12_read();
  const auto now = pose::RoiTracker::Clock::now();
  if (tracker.needs_detection(now)) {
    const auto boxes = neat::decode_bbox_tensor(
                           detector.run(neat::TensorList{frame}, kInferenceTimeoutMs).at(0),
                           nv12->view.width, nv12->view.height, kMaxDetections, /*strict=*/true)
                           .boxes;
    tracker.detected(pose::people(boxes, max_people), now);
  }

  std::vector<pose::Pose> poses;
  const auto people = tracker.tracked();
  for (int index = 0; index < static_cast<int>(people.size()); ++index) {
    const auto& person = people[static_cast<std::size_t>(index)];
    const pose::Roi roi = pose::square_roi(person, config.number("app.roi_scale"));
    const auto outputs =
        blazepose.run(neat::TensorList{neat::Tensor::from_cv_mat(
                          pose::crop_rgb(nv12->view, roi), neat::ImageSpec::PixelFormat::RGB)},
                      kInferenceTimeoutMs);
    sima_examples::require(outputs.size() == pose::kModelOutputs,
                           "BlazePose returned " + std::to_string(outputs.size()) +
                               " outputs, expected " + std::to_string(pose::kModelOutputs) +
                               ": use blazepose_ghum_heavy from the model browser");
    // The model's last layer is a sigmoid, so presence is already a probability. A NaN or
    // infinite presence is dropped, because JSON cannot carry it.
    const auto presence_map = outputs.at(1).map_read();
    const float presence = pose::bf16_to_float(bf16_values(outputs.at(1), presence_map).front());
    if (!(std::isfinite(presence) && presence >= config.number("app.presence_threshold"))) {
      continue;
    }
    // The segmentation mask, output 2, is never read.
    const auto landmarks = outputs.at(0).map_read();
    const auto heatmap = outputs.at(3).map_read();
    const auto world = outputs.at(4).map_read();
    if (auto found = pose::decode_pose(
            bf16_values(outputs.at(0), landmarks), bf16_values(outputs.at(3), heatmap),
            bf16_values(outputs.at(4), world), presence, roi, person, index)) {
      poses.push_back(std::move(*found));
    }
  }
  tracker.observe(poses, max_people);
  return poses;
}

void send(neat::MetadataSender& sender, const std::string& type, const nlohmann::json& data,
          std::int64_t timestamp_ms, const std::string& frame_id) {
  std::string error;
  if (!sender.send_metadata(type, data.dump(), timestamp_ms, frame_id, &error) && !error.empty()) {
    throw std::runtime_error("metadata send failed: " + error);
  }
}

// Send one frame's 2D landmarks and its 3D view, stamped with the frame's time.
void send_frame(neat::MetadataSender& sender, const nlohmann::json& data,
                const neat::Sample& sample) {
  const std::int64_t timestamp_ms = sample.pts_ns >= 0 ? sample.pts_ns / 1'000'000 : -1;
  const std::string frame_id = sample.frame_id >= 0 ? std::to_string(sample.frame_id) : "";
  // A frame with nobody in it sends empty poses, which clears the overlay. A nonblocking send
  // drops the message while the socket buffer is full; the drops are counted in the sender's
  // stats and reported when the run ends. Any other failure throws.
  send(sender, "pose-estimation", data, timestamp_ms, frame_id);
  send(sender, "auxiliary-visualization", pose::world_view_message(data), timestamp_ms, frame_id);
}

void stop_stream(std::vector<std::optional<neat::Run>>& runs, std::size_t index,
                 const std::string& reason) {
  std::cerr << "[warn] stream " << index << " stopped: " << reason << std::endl;
  if (runs[index]) {
    runs[index]->close();
    runs[index].reset();
  }
}

// Send each stream's poses to its Insight channel until every stream has sent inference.frames
// frames (0: no limit) or stopped, or a stop signal; return the frames sent per stream. A stream
// whose run stops is reported and left; the others go on.
std::vector<int> send_poses(std::vector<std::optional<neat::Run>>& runs,
                            neat::Model& detector_model, neat::Model::Runner& blazepose,
                            std::vector<neat::MetadataSender>& metadata_senders,
                            const sima_examples::Config& config, const std::atomic<bool>& stop) {
  const int frames = config.integer("inference.frames");
  std::vector<pose::RoiTracker> trackers(runs.size());
  std::vector<pose::PoseSmoother> smoothers(runs.size());
  std::vector<int> sent(runs.size(), 0);
  // A runner keeps the input size it was built with, so cameras of another size get their own.
  std::map<std::pair<int, int>, neat::Model::Runner> detectors;
  bool idle = true; // The last round found no new frame.
  while (!stop) {
    bool active = false;
    bool waited = false;
    bool found = false;
    for (std::size_t index = 0; index < runs.size(); ++index) {
      if (!runs[index] || (frames != 0 && sent[index] >= frames)) {
        continue;
      }
      active = true;
      // One thread polls every camera, so a camera without a new frame must not hold up the
      // others: only a round after one that found nothing waits, and only on its first camera.
      const int timeout_ms = idle && !waited ? kIdleWaitMs : 0;
      waited = true;
      std::optional<neat::Sample> sample;
      try {
        sample = pull_frame(*runs[index], timeout_ms);
      } catch (const std::exception& error) {
        stop_stream(runs, index, error.what());
        continue;
      }
      if (!sample) {
        continue;
      }
      found = true;
      const neat::Tensor frame = frame_tensor(*sample);
      const std::pair<int, int> size{frame.width(), frame.height()};
      auto detector = detectors.find(size);
      if (detector == detectors.end()) {
        // The first frame of each size plans YOLO26 for decoded NV12 input.
        detector = detectors.emplace(size, detector_model.build(neat::TensorList{frame})).first;
      }
      const auto poses = smoothers[index].smooth(
          estimate_poses(frame, trackers[index], detector->second, blazepose, config));
      send_frame(metadata_senders[index],
                 pose::pose_message(poses, stream_id(static_cast<int>(index))), *sample);
      ++sent[index];
    }
    if (!active) {
      break;
    }
    idle = !found;
  }
  for (auto& [size, detector] : detectors) {
    detector.close();
  }
  return sent;
}

// One camera's graph and run, or why it could not start.
struct Camera {
  std::optional<neat::Graph> graph;
  std::optional<neat::Run> run;
  sima_examples::RtspStreamInfo stream;
  std::string error;
};

// Probe one camera and start its run: RTSP to the decoder and the "frames" output, and RTSP to
// the Insight video sender. A failure is kept in `camera.error`.
void start_camera(const sima_examples::Config& config, int index, const std::string& url,
                  const sima_examples::RtspStreamInfo& configured, Camera& camera) {
  try {
    // The stream's frame size and rate: the configured values, and a probe's for each 0.
    camera.stream =
        sima_examples::probe_rtsp_stream_info(url, config.boolean("input.rtsp.tcp"), configured);
    auto rtsp = groups::RtspEncodedInput(rtsp_options(config, url, camera.stream));
    camera.graph.emplace(stream_id(index));
    camera.graph->connect(rtsp, decoder_graph(config, camera.stream));
    // A plain link lets Core tee the encoded stream to the decoder and the video sender.
    camera.graph->connect(rtsp, groups::VideoSender(video_options(config, index)));
    camera.run.emplace(camera.graph->build(run_options()));
  } catch (const std::exception& error) {
    camera.error = error.what();
  }
}

int run_app(const fs::path& config_path) {
  const auto config = sima_examples::Config::load(config_path);
  const auto sources = config.string_list("input.source");
  const sima_examples::RtspStreamInfo configured{
      config.integer("input.width"), config.integer("input.height"), config.integer("input.fps")};
  const fs::path config_dir = fs::absolute(config_path).parent_path();
  std::map<std::string, fs::path> model_paths;
  for (const auto& entry : config.mapping_list("model")) {
    model_paths[entry.string("id")] = config_dir / entry.string("path");
  }
  neat::Model pose_model(sima_examples::lookup("model.id", "pose", model_paths).string(),
                         pose_options());

  std::vector<neat::MetadataSender> metadata_senders;
  for (int index = 0; index < static_cast<int>(sources.size()); ++index) {
    std::string error;
    metadata_senders.emplace_back(metadata_options(config, index), &error);
    sima_examples::require(metadata_senders.back().ok(), error);
  }
  // Each camera is its own run, so a camera that drops or never answers stops only itself. Each
  // starts on its own thread, so the startup waits for the slowest camera, not for each in turn.
  std::vector<Camera> cameras(sources.size());
  {
    std::vector<std::thread> starts;
    for (std::size_t index = 0; index < sources.size(); ++index) {
      starts.emplace_back([&, index] {
        start_camera(config, static_cast<int>(index), sources[index], configured, cameras[index]);
      });
    }
    for (auto& start : starts) {
      start.join();
    }
  }
  // The runs' and the runner's destructors close them when a step throws.
  std::vector<std::optional<neat::Run>> runs(cameras.size());
  std::vector<sima_examples::RtspStreamInfo> streams;
  for (std::size_t index = 0; index < cameras.size(); ++index) {
    if (!cameras[index].run) {
      std::cerr << "[warn] stream " << index << " stopped: " << cameras[index].error << std::endl;
      continue;
    }
    runs[index] = std::move(cameras[index].run);
    streams.push_back(cameras[index].stream);
  }
  sima_examples::require(!streams.empty(), "no stream could be read");
  neat::Model detector_model(sima_examples::lookup("model.id", "detector", model_paths).string(),
                             detector_options(config, streams));
  std::cout << "streams=" << sources.size() << " insight=" << config.string("output.insight.host")
            << " video_ports=" << config.integer("output.insight.video_port_base")
            << "+ metadata_ports=" << config.integer("output.insight.metadata_port_base") << "+"
            << std::endl;

  const std::atomic<bool>& stop = sima_examples::stop_on_signals();
  auto blazepose = pose_model.build(pose_seed());
  const auto sent = send_poses(runs, detector_model, blazepose, metadata_senders, config, stop);
  for (auto& run : runs) {
    if (run) {
      run->close();
    }
  }
  blazepose.close();

  for (std::size_t index = 0; index < metadata_senders.size(); ++index) {
    std::cout << "stream " << index << ": frames=" << sent[index] << std::endl;
    const auto failures = metadata_senders[index].stats().send_failures;
    if (failures > 0) {
      std::cout << "stream " << index << ": " << failures << " metadata messages dropped"
                << std::endl;
    }
  }
  sima_examples::require(std::any_of(sent.begin(), sent.end(), [](int count) { return count > 0; }),
                         "no stream sent a frame");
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
