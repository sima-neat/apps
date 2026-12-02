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

#include "neat.h"
#include "neat/models.h"

// Tracks objects on up to four RTSP streams with one shared YOLO26 model and ByteTrack per class.
// Every stream's video and its tracks, each with a stable ID, go to Insight, one channel per
// stream.

#include "neat.h"
#include "sima_examples/config.h"
#include "sima_examples/detection_egress.h"
#include "sima_examples/example_utils.h"
#include "sima_examples/labels.h"
#include "sima_examples/pull_status.h"
#include "sima_examples/rtsp_probe.h"
#include "sima_examples/stop_signals.h"
#include "utils/tracker.h"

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
constexpr int kQueueDepth = 4; // Detections waiting for the tracker, and the run's queue depth.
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

// YOLO26 on the decoded NV12 frames of every stream, which all have the size of `stream`.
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
  options.decode_type = neat::BoxDecodeType::YoloV26;
  options.score_threshold = config.number("inference.min_score");
  options.nms_iou_threshold = config.number("inference.nms_iou");
  options.top_k = max_detections;
  return options;
}

// The model every stream shares: "detector_frame" input -> model -> "detections" output.
neat::Graph detector_graph(neat::Model& model) {
  neat::Graph frames;
  frames.add(neat::nodes::Input("detector_frame", model.input_appsrc_options(false)));

  neat::Graph detections;
  detections.add(neat::nodes::Output("detections", neat::OutputOptions::EveryFrame(kQueueDepth)));

  neat::Graph model_graph = model.graph();
  neat::Graph graph;
  graph.connect(frames, model_graph);
  graph.connect(model_graph, detections);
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
  options.source_fps = config.integer("input.fps");
  options.auto_caps_from_stream = options.source_fps == 0;
  if (options.codec == groups::RtspCodec::H264) {
    options.fallback_h264_width = stream.width;
    options.fallback_h264_height = stream.height;
    options.fallback_h264_fps = stream.fps;
  }
  return options;
}

// Hardware decode to NV12 frames at the stream's size, ending at "detector_frame".
neat::Graph decoder_graph(const sima_examples::Config& config,
                          const sima_examples::RtspStreamInfo& stream) {
  neat::SimaDecodeOptions decode;
  decode.type = config.choice("input.codec", kDecodeTypes);
  // Names the output buffer "decoder", the default Model::Options::upstream_name.
  decode.decoder_name = "decoder";
  decode.dec_width = stream.width;
  decode.dec_height = stream.height;
  decode.dec_fps = stream.fps;
  neat::Graph graph("decoder");
  graph.add(neat::nodes::SimaDecode(std::move(decode)));
  graph.add(neat::nodes::CapsRaw("NV12", stream.width, stream.height, config.integer("input.fps")));
  graph.add(neat::nodes::Output("detector_frame"));
  return graph;
}

std::string stream_id(int index) {
  return "stream" + std::to_string(index);
}

// Feed the shared model the latest frame of each stream, with bounded frames in flight.
neat::GraphLinkOptions detector_link(const sima_examples::Config& config, int index) {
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
  options.queue_depth = kQueueDepth;
  options.output_memory = neat::OutputMemory::ZeroCopy;
  return options;
}

// The tracker settings of each class under app.tracking.classes.
std::vector<multi_stream_tracker::ClassSettings>
class_settings(const sima_examples::Config& config, const std::vector<std::string>& labels) {
  std::map<std::string, int> class_ids;
  for (int class_id = 0; class_id < static_cast<int>(labels.size()); ++class_id) {
    class_ids.emplace(labels[static_cast<std::size_t>(class_id)], class_id);
  }
  std::vector<multi_stream_tracker::ClassSettings> settings;
  for (const auto& entry : config.mapping_list("app.tracking.classes")) {
    multi_stream_tracker::ClassSettings class_settings;
    class_settings.class_id = entry.choice("class", class_ids);
    class_settings.high_score_threshold = entry.number("high_score_threshold");
    class_settings.low_score_threshold = entry.number("low_score_threshold");
    class_settings.new_track_threshold = entry.number("new_track_threshold");
    class_settings.match_iou_threshold = entry.number("match_iou_threshold");
    class_settings.low_match_iou_threshold = entry.number("low_match_iou_threshold");
    class_settings.max_missing_frames = entry.integer("max_missing_frames");
    class_settings.min_confirmed_hits = entry.integer("min_confirmed_hits");
    class_settings.position_noise = entry.number("position_noise");
    class_settings.velocity_noise = entry.number("velocity_noise");
    settings.push_back(class_settings);
  }
  return settings;
}

// The boxes in a detections sample, whose first tensor is the BBOX payload.
std::vector<neat::Box> decode_boxes(const neat::Sample& sample,
                                    const sima_examples::RtspStreamInfo& stream,
                                    int max_detections) {
  // Core candidate: decode_bbox_tensor takes a Tensor, so each example picks the BBOX tensor out
  // of the Sample itself.
  const neat::Tensor* bbox = nullptr;
  if (sample.kind == neat::SampleKind::TensorSet && !sample.tensors.empty()) {
    bbox = &sample.tensors.front();
  } else if (sample.kind == neat::SampleKind::Tensor && sample.tensor.has_value()) {
    bbox = &*sample.tensor;
  } else {
    throw std::runtime_error("expected a BBOX tensor in the detections sample");
  }
  return neat::decode_bbox_tensor(*bbox, stream.width, stream.height, max_detections,
                                  /*strict=*/true)
      .boxes;
}

// Track every detections sample and send the tracks to its stream's Insight channel, until every
// stream has tracked inference.frames frames (0: no limit) or a stop signal; return the frames
// tracked per stream.
std::vector<int> send_tracks(neat::Run& run,
                             std::vector<multi_stream_tracker::MultiClassTracker>& trackers,
                             std::vector<neat::MetadataSender>& metadata_senders,
                             const std::vector<sima_examples::RtspStreamInfo>& streams,
                             const std::vector<std::string>& labels, int max_detections, int frames,
                             const std::atomic<bool>& stop) {
  std::vector<int> tracked(trackers.size(), 0);
  while (!stop && (frames == 0 || *std::min_element(tracked.begin(), tracked.end()) < frames)) {
    neat::Sample sample;
    neat::PullError error;
    const auto status = run.pull("detections", kPullTimeoutMs, sample, &error);
    if (!sima_examples::pull_status_has_sample(status, "detections", error, run.last_error())) {
      continue;
    }

    // With one source, Core names the sample after the decoder instead of the stream.
    int index = 0;
    if (trackers.size() > 1) {
      index = std::stoi(sample.stream_id.substr(std::string("stream").size()));
    }
    const auto slot = static_cast<std::size_t>(index);
    if (frames != 0 && tracked.at(slot) >= frames) {
      continue;
    }
    const auto& stream = streams.at(slot);
    // The tracker counts frames, so a lost track ages by the frames it misses.
    const auto tracks =
        trackers.at(slot).update(decode_boxes(sample, stream, max_detections), tracked.at(slot));
    ++tracked.at(slot);
    const std::string payload = sima_examples::detection_egress::serialize_tracks(
        tracks, labels, stream.width, stream.height,
        sima_examples::detection_egress::frame_metadata(sample, index));
    // A nonblocking send drops the message while the socket buffer is full; the drops are counted
    // in the sender's stats and reported when the run ends. Any other failure throws.
    std::string send_error;
    if (!metadata_senders.at(slot).send_raw_json(payload, &send_error) && !send_error.empty()) {
      throw std::runtime_error("metadata send failed: " + send_error);
    }
  }
  return tracked;
}

int run_app(const fs::path& config_path) {
  const auto config = sima_examples::Config::load(config_path);
  const auto sources = config.string_list("input.source");
  // Each stream's frame size and rate: the configured values, and a probe's for each 0.
  const auto streams = sima_examples::probe_rtsp_streams(
      sources, config.boolean("input.rtsp.tcp"),
      {config.integer("input.width"), config.integer("input.height"), config.integer("input.fps")});
  const auto labels = sima_examples::load_labels(config.string("model.labels"));
  const auto settings = class_settings(config, labels);
  // Used by both the model and the box decode.
  const int max_detections = config.integer("inference.max_detections");
  const fs::path model_path = fs::absolute(config_path).parent_path() / config.string("model.path");
  neat::Model model(model_path.string(), model_options(config, streams.front(), max_detections));
  const neat::Graph detector = detector_graph(model);

  neat::Graph graph;
  std::vector<neat::MetadataSender> metadata_senders;
  // One tracker set per stream, so track IDs are unique within a stream.
  std::vector<multi_stream_tracker::MultiClassTracker> trackers;
  for (int index = 0; index < static_cast<int>(sources.size()); ++index) {
    const auto& stream = streams[static_cast<std::size_t>(index)];
    const neat::Graph rtsp = groups::RtspEncodedInput(
        rtsp_options(config, sources[static_cast<std::size_t>(index)], stream));
    const neat::Graph decoder = decoder_graph(config, stream);
    graph.connect(rtsp, decoder);
    graph.connect(decoder, detector, detector_link(config, index));
    if (config.boolean("output.video_enabled")) {
      // A plain link sends every encoded frame, so each tracking message has its frame in
      // Insight; a realtime link would drop frames in a burst and leave their tracks unshown.
      graph.connect(rtsp, groups::VideoSender(video_options(config, index)));
    }
    std::string error;
    metadata_senders.emplace_back(metadata_options(config, index), &error);
    sima_examples::require(metadata_senders.back().ok(), error);
    trackers.emplace_back(settings);
  }
  std::string classes;
  for (const auto& class_settings : settings) {
    classes +=
        (classes.empty() ? "" : ",") + labels.at(static_cast<std::size_t>(class_settings.class_id));
  }
  std::cout << "streams=" << sources.size() << " classes=" << classes
            << " insight=" << config.string("output.insight.host")
            << " video_ports=" << config.integer("output.insight.video_port_base")
            << "+ metadata_ports=" << config.integer("output.insight.metadata_port_base") << "+"
            << std::endl;

  const std::atomic<bool>& stop = sima_examples::stop_on_signals();
  // The Run's destructor closes it when send_tracks throws.
  neat::Run run = graph.build(run_options());
  const auto tracked = send_tracks(run, trackers, metadata_senders, streams, labels, max_detections,
                                   config.integer("inference.frames"), stop);
  run.close();

  // Core candidate (#673): stdout is not flushed at exit after an RTSP run, so std::endl does it.
  for (std::size_t index = 0; index < metadata_senders.size(); ++index) {
    std::cout << "stream " << index << ": frames=" << tracked[index] << std::endl;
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
