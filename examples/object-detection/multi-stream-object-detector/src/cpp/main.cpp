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

// Detects objects on several RTSP streams with one shared YOLO26 model. Every stream's video and
// its detection boxes go to Insight, one channel per stream.

#include "neat.h"
#include "sima_examples/config.h"
#include "sima_examples/detection_egress.h"
#include "sima_examples/example_utils.h"
#include "sima_examples/labels.h"
#include "sima_examples/pull_status.h"
#include "sima_examples/rtsp_probe.h"
#include "sima_examples/stop_signals.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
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

neat::Model::Options model_options(const sima_examples::Config& config, int max_detections) {
  neat::Model::Options options;
  options.preprocess.kind = neat::InputKind::Image;
  options.preprocess.enable = neat::AutoFlag::On;
  options.preprocess.color_convert.input_format = neat::PreprocessColorFormat::NV12;
  options.preprocess.preset = neat::NormalizePreset::COCO_YOLO;
  options.decode_type = neat::BoxDecodeType::YoloV26;
  options.score_threshold = static_cast<float>(config.number("inference.min_score"));
  // YOLO26 runs NMS only with a nonzero threshold.
  options.nms_iou_threshold = static_cast<float>(config.number("inference.nms_iou"));
  options.top_k = max_detections;
  return options;
}

// The model every stream shares: "detector_frame" input -> model -> "detections" output.
neat::Graph detector_graph(neat::Model& model) {
  neat::Graph frames;
  frames.add(neat::nodes::Input("detector_frame", model.input_appsrc_options(false)));

  neat::Graph detections;
  detections.add(neat::nodes::Output("detections"));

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
  // input.fps declares the rate of a stream that does not announce one. A probed rate stays out:
  // it is whole, and 30 for an H.265 stream at 30000/1001 fails the build.
  if (config.integer("input.fps") > 0) {
    options.source_fps = config.integer("input.fps");
  }
  if (options.codec == groups::RtspCodec::H264) {
    options.fallback_h264_width = stream.width;
    options.fallback_h264_height = stream.height;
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
  neat::Graph graph("decoder");
  graph.add(neat::nodes::SimaDecode(std::move(decode)));
  // Core takes the rate from the stream unless input.fps sets one. A probed rate is whole: a probed
  // 30 for 30000/1001 failed the build as dec_fps on H.264 and as source_fps on H.265.
  graph.add(neat::nodes::CapsRaw("NV12", stream.width, stream.height, config.integer("input.fps")));
  graph.add(neat::nodes::Output("detector_frame"));
  return graph;
}

std::string stream_id(int index) {
  return "stream" + std::to_string(index);
}

// Feed the shared model the latest frames of each stream, tagged with the stream's ID.
neat::GraphLinkOptions detector_link(int index) {
  neat::GraphLinkOptions link;
  link.policy = neat::GraphLinkPolicy::RealtimeLatestByStream;
  link.stream_id = stream_id(index);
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
  // Auto copies a result that waits in the output queue unless it is in DMA-BUF or framework
  // memory. ZeroCopy never copies.
  options.output_memory = neat::OutputMemory::ZeroCopy;
  return options;
}

// The boxes in a detections sample, already in source-frame pixels.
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

// Send every frame's boxes to its stream's Insight channel until each stream sent `frames`
// (0: no limit) or a stop signal; return each stream's count.
std::vector<int> send_detections(neat::Run& run,
                                 std::vector<neat::MetadataSender>& metadata_senders,
                                 const std::vector<sima_examples::RtspStreamInfo>& streams,
                                 const std::vector<std::string>& labels, int max_detections,
                                 int frames, const std::atomic<bool>& stop) {
  std::vector<int> processed(metadata_senders.size(), 0);
  while (!stop && (frames == 0 || *std::min_element(processed.begin(), processed.end()) < frames)) {
    neat::Sample sample;
    neat::PullError error;
    const auto status = run.pull("detections", kPullTimeoutMs, sample, &error);
    if (!sima_examples::pull_status_has_sample(status, "detections", error, run.last_error())) {
      continue;
    }

    // Core candidate: with one source, Core names the sample after the decoder instead of the
    // link's stream_id, so the index is 0 here.
    int index = 0;
    if (metadata_senders.size() > 1) {
      index = std::stoi(sample.stream_id.substr(std::string("stream").size()));
    }
    const auto slot = static_cast<std::size_t>(index);
    if (frames > 0 && processed.at(slot) >= frames) {
      continue;
    }
    const auto& stream = streams.at(slot);
    const std::string payload = sima_examples::detection_egress::serialize(
        decode_boxes(sample, stream, max_detections), labels, stream.width, stream.height,
        sima_examples::detection_egress::frame_metadata(sample, index));
    // A nonblocking send drops the message while the socket buffer is full; the drops are
    // counted in the sender's stats and reported when the run ends. Any other failure throws.
    std::string send_error;
    if (!metadata_senders.at(slot).send_raw_json(payload, &send_error) && !send_error.empty()) {
      throw std::runtime_error("metadata send failed: " + send_error);
    }
    ++processed[slot];
  }
  return processed;
}

int run_app(const fs::path& config_path) {
  const auto config = sima_examples::Config::load(config_path);
  const auto sources = config.string_list("input.source");
  // Each stream's frame size and rate: the configured values, and a probe's for each 0.
  const auto streams = sima_examples::probe_rtsp_streams(
      sources, config.boolean("input.rtsp.tcp"),
      {config.integer("input.width"), config.integer("input.height"), config.integer("input.fps")});
  const auto labels = sima_examples::load_labels(config.string("model.labels"));
  const fs::path model_path = fs::absolute(config_path).parent_path() / config.string("model.path");
  // Used by both the model and the box decode.
  const int max_detections = config.integer("inference.max_detections");
  neat::Model model(model_path.string(), model_options(config, max_detections));
  const neat::Graph detector = detector_graph(model);

  const bool video_enabled = config.boolean("output.video_enabled");
  neat::Graph graph;
  std::vector<neat::MetadataSender> metadata_senders;
  for (int index = 0; index < static_cast<int>(sources.size()); ++index) {
    const std::string& url = sources[static_cast<std::size_t>(index)];
    const auto& stream = streams[static_cast<std::size_t>(index)];
    auto rtsp = groups::RtspEncodedInput(rtsp_options(config, url, stream));
    const neat::Graph decoder = decoder_graph(config, stream);
    // A plain link keeps every encoded frame. A dropped one corrupts the decoded frames after it
    // until the next keyframe.
    graph.connect(rtsp, decoder);
    graph.connect(decoder, detector, detector_link(index));
    std::string video = "disabled";
    if (video_enabled) {
      graph.connect(rtsp, groups::VideoSender(video_options(config, index)));
      video = std::to_string(config.integer("output.insight.video_port_base") + index);
    }
    std::string error;
    metadata_senders.emplace_back(metadata_options(config, index), &error);
    sima_examples::require(metadata_senders.back().ok(), error);
    std::cout << "[stream " << index << "] rtsp=" << url << " stream=" << stream.width << "x"
              << stream.height << "@" << stream.fps
              << " insight=" << config.string("output.insight.host") << " video=" << video
              << " metadata=" << metadata_senders.back().metadata_port() << "\n";
  }

  const std::atomic<bool>& stop = sima_examples::stop_on_signals();
  // The Run's destructor closes it when send_detections throws.
  neat::Run run = graph.build(run_options());
  const std::vector<int> processed =
      send_detections(run, metadata_senders, streams, labels, max_detections,
                      config.integer("inference.frames"), stop);
  run.close();

  // Core gap: lines printed just before exit can be lost on a pipe. std::endl narrows the race.
  for (std::size_t index = 0; index < metadata_senders.size(); ++index) {
    std::cout << "[stream " << index << "] processed=" << processed[index] << std::endl;
    const auto failures = metadata_senders[index].stats().send_failures;
    if (failures > 0) {
      std::cout << "[stream " << index << "] " << failures << " metadata messages dropped"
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
