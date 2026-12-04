// Copyright 2026 SiMa Technologies, Inc.
// SPDX-License-Identifier: Apache-2.0

// Segments the objects in one RTSP stream with YOLO26 and shows their outlines in Insight. The
// model decodes its instances on the device. The host traces each instance's mask as a polygon
// in frame pixels and sends it to Insight with the video.

#include "neat.h"
#include "sima_examples/config.h"
#include "sima_examples/example_utils.h"
#include "sima_examples/labels.h"
#include "sima_examples/pull_status.h"
#include "sima_examples/rtsp_probe.h"
#include "sima_examples/segmentation_egress.h"
#include "sima_examples/stop_signals.h"

#include <atomic>
#include <cstdint>
#include <exception>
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
namespace segmentation_egress = sima_examples::segmentation_egress;

namespace {

constexpr int kPullTimeoutMs = 100;
const std::map<std::string, groups::RtspCodec> kRtspCodecs = {
    {"h264", groups::RtspCodec::H264},
    {"h265", groups::RtspCodec::H265},
    {"mjpeg", groups::RtspCodec::MJPEG},
};
const std::map<std::string, neat::SimaDecodeType> kDecodeTypes = {
    {"h264", neat::SimaDecodeType::H264},
    {"h265", neat::SimaDecodeType::H265},
    {"mjpeg", neat::SimaDecodeType::MJPEG},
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

// Letterbox each NV12 frame onto the model input and decode the instances on the device.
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
  options.decode_type = neat::BoxDecodeType::YoloV26Seg;
  options.score_threshold = static_cast<float>(config.number("inference.min_score"));
  options.nms_iou_threshold = static_cast<float>(config.number("inference.nms_iou"));
  options.top_k = max_detections;
  return options;
}

groups::RtspEncodedInputOptions rtsp_options(const sima_examples::Config& config,
                                             const sima_examples::RtspStreamInfo& stream) {
  groups::RtspEncodedInputOptions options;
  options.url = config.string("input.source");
  options.codec = config.choice("input.codec", kRtspCodecs);
  options.tcp = config.boolean("input.rtsp.tcp");
  options.latency_ms = config.integer("input.rtsp.latency_ms");
  options.source_fps = stream.fps;
  if (options.codec == groups::RtspCodec::H264) {
    options.fallback_h264_width = stream.width;
    options.fallback_h264_height = stream.height;
  }
  return options;
}

// Hardware decode to NV12 frames at the stream's size.
neat::Graph decoder_graph(const sima_examples::Config& config,
                          const sima_examples::RtspStreamInfo& stream) {
  neat::SimaDecodeOptions decode;
  decode.type = config.choice("input.codec", kDecodeTypes);
  decode.dec_width = stream.width;
  decode.dec_height = stream.height;
  decode.dec_fps = stream.fps;
  neat::Graph graph("decoder");
  graph.add(neat::nodes::SimaDecode(std::move(decode)));
  return graph;
}

// Send the stream to Insight as received.
groups::VideoSenderOptions video_options(const sima_examples::Config& config) {
  auto options = groups::VideoSenderOptions::Passthrough(config.choice("input.codec", kRtspCodecs));
  options.host = config.string("output.insight.host");
  options.video_port_base = config.integer("output.insight.video_port_base");
  return options;
}

// Newest decoded frames -> model -> "segments" output. The queue replaces its oldest frame
// instead of slowing the decoder when inference lags.
neat::Graph segmenter_graph(neat::Model& model) {
  neat::QueueOptions newest_frames;
  newest_frames.max_buffers = 4;
  newest_frames.overflow_policy = neat::OverflowPolicy::KeepLatest;
  neat::Graph graph("segmenter");
  graph.add(neat::nodes::Queue(newest_frames));
  graph.add(model.graph());
  graph.add(neat::nodes::Output("segments", neat::OutputOptions::EveryFrame(4)));
  return graph;
}

neat::MetadataSenderOptions metadata_options(const sima_examples::Config& config) {
  neat::MetadataSenderOptions options;
  options.host = config.string("output.insight.host");
  options.metadata_port_base = config.integer("output.insight.metadata_port_base");
  return options;
}

neat::RunOptions run_options() {
  neat::RunOptions options;
  options.preset = neat::RunPreset::Realtime;
  // Each result is read and released before the next pull, so it stays in its runtime buffer.
  options.output_memory = neat::OutputMemory::ZeroCopy;
  return options;
}

// The `segments` data of one result, and how many segments the byte budget left out.
std::pair<std::string, int> segments_json(const neat::Sample& sample,
                                          const std::vector<std::string>& labels,
                                          const sima_examples::RtspStreamInfo& stream,
                                          int max_detections) {
  std::vector<segmentation_egress::Entry> entries;
  for (const auto& item : neat::decode_segmentation(neat::tensors_from_sample(sample), stream.width,
                                                    stream.height, max_detections,
                                                    /*strict=*/true)) {
    const auto segments =
        segmentation_egress::decoded_segments(item, labels, stream.width, stream.height);
    entries.insert(entries.end(), segments.begin(), segments.end());
  }
  return segmentation_egress::data_json("segments", std::move(entries));
}

// Send every result to Insight until `frames` (0: no limit) or a stop. Returns the results sent
// and the segments the byte budget left out.
std::pair<int, int> send_segments(neat::Run& run, const neat::MetadataSender& metadata_sender,
                                  const std::vector<std::string>& labels,
                                  const sima_examples::RtspStreamInfo& stream, int max_detections,
                                  int frames, const std::atomic<bool>& stop) {
  int sent = 0;
  int left_out = 0;
  while (!stop && (frames == 0 || sent < frames)) {
    neat::Sample sample;
    neat::PullError error;
    if (!sima_examples::pull_status_has_sample(run.pull("segments", kPullTimeoutMs, sample, &error),
                                               "segments", error, run.last_error())) {
      continue;
    }
    const auto [data, dropped] = segments_json(sample, labels, stream, max_detections);
    // A nonblocking send drops the message while the socket buffer is full; the drops are
    // counted in the sender's stats and reported when the run ends. Any other failure throws.
    std::string send_error;
    if (!metadata_sender.send_metadata(
            "segmentation", data, sample.pts_ns >= 0 ? sample.pts_ns / 1'000'000 : -1,
            sample.frame_id >= 0 ? std::to_string(sample.frame_id) : "", &send_error) &&
        !send_error.empty()) {
      throw std::runtime_error("metadata send failed: " + send_error);
    }
    ++sent;
    left_out += dropped;
  }
  return {sent, left_out};
}

int run_app(const fs::path& config_path) {
  const auto config = sima_examples::Config::load(config_path);
  const auto stream = sima_examples::probe_rtsp_stream_info(
      config.string("input.source"), config.boolean("input.rtsp.tcp"),
      {config.integer("input.width"), config.integer("input.height"), config.integer("input.fps")});
  // Used by both the model and the decode of its results.
  const int max_detections = config.integer("inference.max_detections");
  const fs::path model_path = fs::absolute(config_path).parent_path() / config.string("model.path");
  neat::Model model(model_path.string(), model_options(config, stream, max_detections));
  // The model's class IDs index the labels directly.
  const auto labels = sima_examples::load_labels(config.string("model.labels"));

  auto rtsp = groups::RtspEncodedInput(rtsp_options(config, stream));
  const neat::Graph decoder = decoder_graph(config, stream);
  neat::Graph graph;
  graph.connect(rtsp, decoder);
  // A plain link sends Insight every encoded frame, so each result has its frame.
  graph.connect(rtsp, groups::VideoSender(video_options(config)));
  graph.connect(decoder, segmenter_graph(model));

  neat::Run run = graph.build(run_options());
  std::string metadata_error;
  neat::MetadataSender metadata_sender(metadata_options(config), &metadata_error);
  sima_examples::require(metadata_sender.ok(), metadata_error);
  std::cout << "YOLO26 segmentation " << config.string("input.codec") << ": "
            << config.string("input.source") << " (" << stream.width << "x" << stream.height << "@"
            << stream.fps << ") -> Insight " << config.string("output.insight.host")
            << " video=" << config.integer("output.insight.video_port_base")
            << " metadata=" << config.integer("output.insight.metadata_port_base") << "\n";

  std::atomic<bool>& stop = sima_examples::stop_on_signals();
  std::pair<int, int> result;
  try {
    result = send_segments(run, metadata_sender, labels, stream, max_detections,
                           config.integer("inference.frames"), stop);
  } catch (...) {
    run.close();
    throw;
  }
  run.close();

  // Core candidate (#673): stdout is not flushed at exit after an RTSP run, so std::endl does it.
  std::cout << "sent " << result.first << " results to Insight, " << result.second
            << " segments over the metadata budget" << std::endl;
  const auto failures = metadata_sender.stats().send_failures;
  if (failures > 0) {
    std::cout << failures << " metadata messages dropped" << std::endl;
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
