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

// Estimates 17-point COCO poses on up to four RTSP streams with one shared YOLO26 Pose model.
// Every stream's video and its poses go to Insight, one channel per stream.

#include "neat.h"
#include "sima_examples/config.h"
#include "sima_examples/example_utils.h"
#include "sima_examples/pose_egress.h"
#include "sima_examples/pull_status.h"
#include "sima_examples/rtsp_probe.h"
#include "sima_examples/stop_signals.h"

#include <algorithm>
#include <atomic>
#include <filesystem>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;
namespace neat = simaai::neat;
namespace groups = simaai::neat::nodes::groups;

namespace {

constexpr int kPullTimeoutMs = 100;
constexpr int kQueueDepth = 4; // Poses waiting in the output queue to be sent.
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

// YOLO26 Pose on the decoded NV12 frames of every stream, which all have the size of `stream`.
neat::Model::Options model_options(const sima_examples::Config& config,
                                   const sima_examples::RtspStreamInfo& stream,
                                   int max_detections) {
  neat::Model::Options options;
  options.preprocess.kind = neat::InputKind::Image;
  options.preprocess.enable = neat::AutoFlag::On;
  options.preprocess.color_convert.input_format = neat::PreprocessColorFormat::NV12;
  // Lets streams above Core's 1920x1080 default in.
  options.preprocess.input_max_width = stream.width;
  options.preprocess.input_max_height = stream.height;
  options.preprocess.preset = neat::NormalizePreset::COCO_YOLO;
  options.decode_type = neat::BoxDecodeType::YoloV26Pose;
  options.score_threshold = config.number("inference.min_score");
  options.nms_iou_threshold = config.number("inference.nms_iou");
  options.top_k = max_detections;
  return options;
}

// The model every stream shares: "estimator_frame" input -> model -> "poses" output.
neat::Graph estimator_graph(neat::Model& model) {
  neat::Graph frames;
  frames.add(neat::nodes::Input("estimator_frame", model.input_appsrc_options(false)));

  neat::Graph poses;
  poses.add(neat::nodes::Output("poses", neat::OutputOptions::EveryFrame(kQueueDepth)));

  neat::Graph model_graph = model.graph();
  neat::Graph graph;
  graph.connect(frames, model_graph);
  graph.connect(model_graph, poses);
  return graph;
}

groups::RtspEncodedInputOptions rtsp_options(const sima_examples::Config& config,
                                             const std::string& url,
                                             const sima_examples::RtspStreamInfo& stream) {
  groups::RtspEncodedInputOptions options;
  options.url = url;
  options.codec = config.choice("input.codec", kRtspCodecs);
  options.tcp = config.boolean("input.rtsp.tcp");
  options.latency_ms = config.integer("input.rtsp.latency_ms");
  // input.fps declares the rate of a stream that does not announce one. A probed rate stays out:
  // it is whole, and 30 for a stream at 30000/1001 fails the build.
  if (config.integer("input.fps") > 0) {
    options.source_fps = config.integer("input.fps");
  }
  if (options.codec == groups::RtspCodec::H264) {
    options.fallback_h264_width = stream.width;
    options.fallback_h264_height = stream.height;
  }
  return options;
}

// Hardware decode to NV12 frames at the stream's size, ending at "estimator_frame".
neat::Graph decoder_graph(const sima_examples::Config& config,
                          const sima_examples::RtspStreamInfo& stream) {
  neat::SimaDecodeOptions decode;
  decode.type = config.choice("input.codec", kDecodeTypes);
  // Names the output buffer "decoder", the default Model::Options::upstream_name.
  decode.decoder_name = "decoder";
  decode.dec_width = stream.width;
  decode.dec_height = stream.height;
  neat::Graph graph("decoder");
  graph.add(neat::nodes::SimaDecode(std::move(decode)));
  // Core takes the rate from the stream unless input.fps sets one. A probed rate is whole: a probed
  // 30 for 30000/1001 failed the build as dec_fps on H.264 and as source_fps on H.265.
  graph.add(neat::nodes::CapsRaw("NV12", stream.width, stream.height, config.integer("input.fps")));
  graph.add(neat::nodes::Output("estimator_frame"));
  return graph;
}

std::string stream_id(int index) {
  return "stream" + std::to_string(index);
}

// Feed the shared model the latest frame of each stream, with bounded frames in flight.
neat::GraphLinkOptions estimator_link(const sima_examples::Config& config, int index) {
  neat::GraphLinkOptions link;
  link.policy = neat::GraphLinkPolicy::RealtimeLatestByStream;
  link.stream_id = stream_id(index);
  link.max_inflight_per_stream = config.integer("inference.max_inflight_per_stream");
  link.max_inflight_total = config.integer("inference.max_inflight_total");
  return link;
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

// The `poses` entries of a poses sample, in the stream's frame pixels.
std::vector<sima_examples::pose_egress::Entry>
decode_poses(const neat::Sample& sample, const sima_examples::RtspStreamInfo& stream,
             int max_detections) {
  std::vector<sima_examples::pose_egress::Entry> entries;
  for (const auto& decoded : neat::decode_pose(neat::tensors_from_sample(sample), stream.width,
                                               stream.height, max_detections, /*strict=*/true)) {
    const auto poses = sima_examples::pose_egress::decoded_poses(decoded);
    entries.insert(entries.end(), poses.begin(), poses.end());
  }
  return entries;
}

struct SentCounts {
  std::vector<int> frames;
  std::vector<int> poses;
};

// Send every poses sample to its stream's Insight channel, until every stream has sent
// inference.frames frames (0: no limit) or a stop signal; return the frames and the poses sent
// per stream.
SentCounts send_poses(neat::Run& run, std::vector<neat::MetadataSender>& metadata_senders,
                      const std::vector<sima_examples::RtspStreamInfo>& streams, int max_detections,
                      int frames, const std::atomic<bool>& stop) {
  SentCounts sent{std::vector<int>(metadata_senders.size(), 0),
                  std::vector<int>(metadata_senders.size(), 0)};
  while (!stop &&
         (frames == 0 || *std::min_element(sent.frames.begin(), sent.frames.end()) < frames)) {
    neat::Sample sample;
    neat::PullError error;
    const auto status = run.pull("poses", kPullTimeoutMs, sample, &error);
    if (!sima_examples::pull_status_has_sample(status, "poses", error, run.last_error())) {
      continue;
    }

    // With one source, Core names the sample after the decoder instead of the stream.
    int index = 0;
    if (metadata_senders.size() > 1) {
      index = std::stoi(sample.stream_id.substr(std::string("stream").size()));
    }
    const auto slot = static_cast<std::size_t>(index);
    if (frames != 0 && sent.frames.at(slot) >= frames) {
      continue;
    }
    const auto poses = decode_poses(sample, streams.at(slot), max_detections);
    ++sent.frames.at(slot);
    sent.poses.at(slot) += static_cast<int>(poses.size());
    const std::string data = sima_examples::pose_egress::Entry{{"poses", poses}}.dump();
    // A nonblocking send drops the message while the socket buffer is full; the drops are counted
    // in the sender's stats and reported when the run ends. Any other failure throws.
    std::string send_error;
    if (!metadata_senders.at(slot).send_metadata(
            "pose-estimation", data, sample.pts_ns >= 0 ? sample.pts_ns / 1000000 : -1,
            sample.frame_id >= 0 ? std::to_string(sample.frame_id) : "", &send_error) &&
        !send_error.empty()) {
      throw std::runtime_error("metadata send failed: " + send_error);
    }
  }
  return sent;
}

int run_app(const fs::path& config_path) {
  const auto config = sima_examples::Config::load(config_path);
  const auto sources = config.string_list("input.source");
  // Each stream's frame size and rate: the configured values, and a probe's for each 0.
  const auto streams = sima_examples::probe_rtsp_streams(
      sources, config.boolean("input.rtsp.tcp"),
      {config.integer("input.width"), config.integer("input.height"), config.integer("input.fps")});
  const fs::path model_path = fs::absolute(config_path).parent_path() / config.string("model.path");
  // Used by both the model and the pose decode.
  const int max_detections = config.integer("inference.max_detections");
  neat::Model model(model_path.string(), model_options(config, streams.front(), max_detections));
  const neat::Graph estimator = estimator_graph(model);

  neat::Graph graph;
  std::vector<neat::MetadataSender> metadata_senders;
  for (int index = 0; index < static_cast<int>(sources.size()); ++index) {
    const auto& stream = streams[static_cast<std::size_t>(index)];
    const neat::Graph rtsp = groups::RtspEncodedInput(
        rtsp_options(config, sources[static_cast<std::size_t>(index)], stream));
    const neat::Graph decoder = decoder_graph(config, stream);
    graph.connect(rtsp, decoder);
    graph.connect(decoder, estimator, estimator_link(config, index));
    if (config.boolean("output.video_enabled")) {
      // A plain link sends every encoded frame, so each pose message has its frame in Insight; a
      // realtime link would drop frames in a burst and leave their poses unshown.
      graph.connect(rtsp, groups::VideoSender(video_options(config, index)));
    }
    std::string error;
    metadata_senders.emplace_back(metadata_options(config, index), &error);
    sima_examples::require(metadata_senders.back().ok(), error);
  }
  std::cout << "streams=" << sources.size() << " insight=" << config.string("output.insight.host")
            << " video_ports=" << config.integer("output.insight.video_port_base")
            << "+ metadata_ports=" << config.integer("output.insight.metadata_port_base") << "+"
            << std::endl;

  const std::atomic<bool>& stop = sima_examples::stop_on_signals();
  // The Run's destructor closes it when send_poses throws.
  neat::Run run = graph.build(run_options());
  const auto sent = send_poses(run, metadata_senders, streams, max_detections,
                               config.integer("inference.frames"), stop);
  run.close();

  // Core candidate (#673): stdout is not flushed at exit after an RTSP run, so std::endl does it.
  for (std::size_t index = 0; index < metadata_senders.size(); ++index) {
    std::cout << "stream " << index << ": frames=" << sent.frames[index]
              << " poses=" << sent.poses[index] << std::endl;
    const auto failures = metadata_senders[index].stats().send_failures;
    if (failures > 0) {
      std::cout << "stream " << index << ": " << failures << " metadata messages dropped"
                << std::endl;
    }
  }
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
