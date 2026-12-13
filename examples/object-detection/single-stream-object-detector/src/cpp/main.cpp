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

// Detects objects in one RTSP, HTTP MJPEG, or USB camera stream with YOLO26, shown in Insight.
// The decoded frames, or a USB camera's YUYV frames, feed the model. Insight receives the video
// and every frame's boxes.

#include "neat.h"
#include "sima_examples/config.h"
#include "sima_examples/detection_egress.h"
#include "sima_examples/example_utils.h"
#include "sima_examples/labels.h"
#include "sima_examples/pull_status.h"
#include "sima_examples/rtsp_probe.h"
#include "sima_examples/stop_signals.h"

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <map>
#include <optional>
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
    {"mjpeg", groups::RtspCodec::MJPEG},
};
const std::map<std::string, neat::SimaDecodeType> kDecodeTypes = {
    {"h264", neat::SimaDecodeType::H264},
    {"h265", neat::SimaDecodeType::H265},
    {"mjpeg", neat::SimaDecodeType::MJPEG},
};
const std::map<std::string, neat::UsbCameraFormat> kUsbFormats = {
    {"mjpeg", neat::UsbCameraFormat::MJPEG},
    {"yuyv", neat::UsbCameraFormat::YUYV},
};
// The codec of each input type: HTTP carries only MJPEG, RTSP names it in input.codec, and a USB
// camera names its capture format in input.usb.format.
const std::map<std::string, std::string> kInputCodecs = {
    {"rtsp", ""}, {"http", "mjpeg"}, {"usb", ""}};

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

// YOLO26 on the frames: NV12, NV16 from a 4:2:2 USB camera's JPEG, or the camera's YUYV.
neat::Model::Options model_options(const sima_examples::Config& config,
                                   const sima_examples::RtspStreamInfo& stream,
                                   neat::FormatTag frame_format, int max_detections) {
  neat::Model::Options options;
  options.preprocess.kind = neat::InputKind::Image;
  options.preprocess.color_convert.input_format =
      frame_format == neat::FormatTag::YUYV   ? neat::PreprocessColorFormat::YUYV
      : frame_format == neat::FormatTag::NV16 ? neat::PreprocessColorFormat::NV16
                                              : neat::PreprocessColorFormat::NV12;
  options.preprocess.input_max_width = stream.width;
  options.preprocess.input_max_height = stream.height;
  options.preprocess.preset = neat::NormalizePreset::COCO_YOLO;
  options.decode_type = neat::BoxDecodeType::YoloV26;
  options.score_threshold = config.number("inference.min_score");
  options.nms_iou_threshold = config.number("inference.nms_iou");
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
  // For H.264 and H.265 with input.fps at 0, let Core read the stream caps. Above 60 fps,
  // caps set from the probe alone failed to negotiate in some runs.
  options.source_fps =
      options.codec == groups::RtspCodec::MJPEG ? stream.fps : config.integer("input.fps");
  options.auto_caps_from_stream = options.source_fps == 0;
  if (options.codec == groups::RtspCodec::H264) {
    options.fallback_h264_width = stream.width;
    options.fallback_h264_height = stream.height;
    options.fallback_h264_fps = stream.fps;
  }
  return options;
}

// Receive the HTTP MJPEG stream and decode it to NV12 frames of the configured size.
groups::HttpMjpegDecodedInputOptions http_options(const sima_examples::Config& config,
                                                  const sima_examples::RtspStreamInfo& stream) {
  groups::HttpMjpegDecodedInputOptions options;
  options.url = config.string("input.source");
  options.source_fps = stream.fps;
  options.ssl_strict = config.boolean("app.ssl_strict");
  options.output_caps.enable = true;
  options.output_caps.width = stream.width;
  options.output_caps.height = stream.height;
  options.output_caps.fps = stream.fps;
  return options;
}

// One of the camera's modes in input.usb.format, exactly: width, height, and frame rate.
neat::UsbCameraInputOptions usb_camera_options(const sima_examples::Config& config,
                                               const sima_examples::RtspStreamInfo& stream) {
  neat::UsbCameraInputOptions options;
  options.camera_name = config.string("input.source");
  options.format = config.choice("input.usb.format", kUsbFormats);
  options.width = static_cast<std::uint32_t>(stream.width);
  options.height = static_cast<std::uint32_t>(stream.height);
  options.framerate_num = static_cast<std::uint32_t>(stream.fps);
  return options;
}

neat::Graph camera_graph(const neat::UsbCameraInputOptions& options,
                         const neat::UsbCameraInfo& camera) {
  neat::Graph graph("usb_camera");
  graph.add(neat::nodes::UsbCameraInput(options, camera));
  return graph;
}

// Hardware decode of the RTSP stream or the camera's JPEG: NV12, or NV16 for a 4:2:2 camera.
neat::Graph decoder_graph(const std::string& codec, const sima_examples::RtspStreamInfo& stream,
                          neat::FormatTag frame_format, int configured_fps) {
  neat::SimaDecodeOptions decode;
  decode.type = sima_examples::lookup("input.codec", codec, kDecodeTypes);
  decode.out_format = frame_format;
  decode.dec_width = stream.width;
  decode.dec_height = stream.height;
  if (configured_fps > 0) {
    decode.dec_fps = configured_fps;
  }
  neat::Graph graph("decoder");
  graph.add(neat::nodes::SimaDecode(std::move(decode)));
  return graph;
}

// Decoded frames -> model -> "detections" output.
neat::Graph detector_graph(neat::Model& model) {
  neat::Graph graph("detector");
  graph.add(model.graph());
  graph.add(neat::nodes::Output("detections"));
  return graph;
}

// YUYV frames -> model -> "detections" output. A YUYV frame does not say which color matrix and
// range it uses, so the model's Preproc takes them from the camera.
neat::Graph yuyv_detector_graph(neat::Model& model, const neat::UsbCameraInfo& camera) {
  // Core candidate: Model options have no input color, so model.graph() cannot read YUYV frames
  // and the route is built from the model's three stages.
  neat::PreprocOptions preproc(model);
  preproc.input_color = camera.color;
  neat::Graph graph("detector");
  graph.add(neat::nodes::Preproc(preproc));
  graph.add(model.inference());
  graph.add(model.postprocess());
  graph.add(neat::nodes::Output("detections"));
  return graph;
}

// RTSP H.264, H.265, and MJPEG and a USB camera's JPEG go to Insight as received; decoded HTTP
// MJPEG frames and a USB camera's YUYV frames are encoded as H.264.
groups::VideoSenderOptions video_options(const sima_examples::Config& config,
                                         const std::string& input_type, const std::string& codec,
                                         const sima_examples::RtspStreamInfo& stream) {
  neat::SimaEncodeOptions encode{.fps = stream.fps};
  if (codec == "yuyv") {
    // Fail instead of copying or converting a frame on the CPU before the encoder.
    encode.input_policy = neat::EncoderInputPolicy::RequireDirect;
  }
  // Core candidate: no HTTP MJPEG input keeps the stream encoded, so its decoded frames are
  // encoded again for Insight. Passthrough(MJPEG) carries RTP/JPEG, at most 2040 pixels per side.
  auto options = input_type == "http" || codec == "yuyv"
                     ? groups::VideoSenderOptions::FromRaw(encode)
                     : groups::VideoSenderOptions::Passthrough(
                           sima_examples::lookup("input.codec", codec, kRtspCodecs));
  options.host = config.string("output.insight.host");
  options.video_port_base = config.integer("output.insight.video_port_base");
  return options;
}

// YUYV frames -> NV12 in the encoder's layout -> H.264 to Insight.
neat::Graph yuyv_video_graph(const neat::UsbCameraInfo& camera,
                             const groups::VideoSenderOptions& options) {
  neat::ColorConvertOptions convert;
  convert.output_format = neat::ImageFormat::NV12;
  convert.surface = neat::ImageSurfaceLayout::EncoderNv12;
  convert.color = camera.color;
  convert.color.output_siting = {neat::ImageChromaSiting::Cosited,
                                 neat::ImageChromaSiting::Centered};
  convert.input_colorimetry = camera.colorimetry;
  neat::Graph graph("video");
  graph.add(neat::nodes::ColorConvert(convert));
  graph.add(groups::VideoSender(options));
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
  options.output_memory = neat::OutputMemory::ZeroCopy;
  return options;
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

// Send every frame's boxes to Insight until `frames` (0: no limit) or a stop signal; return the
// count.
int send_detections(neat::Run& run, neat::MetadataSender& metadata_sender,
                    const std::vector<std::string>& labels,
                    const sima_examples::RtspStreamInfo& stream, int max_detections, int frames,
                    const std::atomic<bool>& stop) {
  int processed = 0;
  while (!stop && (frames == 0 || processed < frames)) {
    neat::Sample sample;
    neat::PullError error;
    const auto status = run.pull("detections", kPullTimeoutMs, sample, &error);
    if (!sima_examples::pull_status_has_sample(status, "detections", error, run.last_error())) {
      continue;
    }

    const std::string payload = sima_examples::detection_egress::serialize(
        decode_boxes(sample, stream, max_detections), labels, stream.width, stream.height,
        sima_examples::detection_egress::frame_metadata(sample, 0));
    // A nonblocking send drops the message while the socket buffer is full; the drops are
    // counted in the sender's stats and reported when the run ends. Any other failure throws.
    std::string send_error;
    if (!metadata_sender.send_raw_json(payload, &send_error) && !send_error.empty()) {
      throw std::runtime_error("metadata send failed: " + send_error);
    }
    ++processed;
  }
  return processed;
}

int run_app(const fs::path& config_path) {
  const auto config = sima_examples::Config::load(config_path);
  const std::string input_type = config.string("input.type");
  std::string codec = config.choice("input.type", kInputCodecs);
  if (codec.empty()) {
    codec = config.string(input_type == "usb" ? "input.usb.format" : "input.codec");
  }
  // Used by both the model and the box decode.
  const int max_detections = config.integer("inference.max_detections");
  const sima_examples::RtspStreamInfo configured{
      config.integer("input.width"), config.integer("input.height"), config.integer("input.fps")};
  // An RTSP stream's size and rate come from the probe for each value the config leaves at 0;
  // HTTP and USB use the configured values.
  const auto stream =
      input_type == "rtsp"
          ? sima_examples::probe_rtsp_stream_info(config.string("input.source"),
                                                  config.boolean("input.rtsp.tcp"), configured)
          : configured;
  const auto labels = sima_examples::load_labels(config.string("model.labels"));
  const auto camera_options =
      input_type == "usb" ? std::optional(usb_camera_options(config, stream)) : std::nullopt;
  const auto camera =
      camera_options ? std::optional(neat::usb_camera_info(*camera_options)) : std::nullopt;
  const neat::FormatTag frame_format = camera ? camera->decoded_format : neat::FormatTag::NV12;
  const bool yuyv = frame_format == neat::FormatTag::YUYV;
  const fs::path model_path = fs::absolute(config_path).parent_path() / config.string("model.path");
  neat::Model model(model_path.string(),
                    model_options(config, stream, frame_format, max_detections));
  const neat::Graph detector = yuyv ? yuyv_detector_graph(model, *camera) : detector_graph(model);
  const auto sender_options = video_options(config, input_type, codec, stream);
  const neat::Graph video =
      yuyv ? yuyv_video_graph(*camera, sender_options) : groups::VideoSender(sender_options);

  neat::Graph graph;
  neat::Graph frames;
  if (input_type == "http") {
    frames = groups::HttpMjpegDecodedInput(http_options(config, stream));
    graph.connect(frames, video);
  } else if (yuyv) {
    // A YUYV camera needs no decoder: its frames feed the sender and the model as captured.
    frames = camera_graph(*camera_options, *camera);
    graph.connect(frames, video);
  } else if (input_type == "usb") {
    const neat::Graph source = camera_graph(*camera_options, *camera);
    frames = decoder_graph(codec, stream, frame_format, configured.fps);
    graph.connect(source, frames);
    graph.connect(source, video);
  } else {
    const neat::Graph source = groups::RtspEncodedInput(rtsp_options(config, stream));
    frames = decoder_graph(codec, stream, frame_format, configured.fps);
    graph.connect(source, frames);
    // Core tees H.264 or H.265 to the decoder and the video sender. RTSP MJPEG stays separate.
    graph.connect(source, video);
  }
  graph.connect(frames, detector);

  std::string error;
  neat::MetadataSender metadata_sender(metadata_options(config), &error);
  sima_examples::require(metadata_sender.ok(), error);
  const std::atomic<bool>& stop = sima_examples::stop_on_signals();
  // The Run's destructor closes it when send_detections throws.
  neat::Run run = graph.build(run_options());
  const std::string host = config.string("output.insight.host");
  const int video_port = config.integer("output.insight.video_port_base");
  std::cout << "source=" << config.string("input.source") << " type=" << input_type
            << " codec=" << codec << " stream=" << stream.width << "x" << stream.height << "@"
            << stream.fps << " insight=" << host << " video=" << video_port
            << " metadata=" << config.integer("output.insight.metadata_port_base") << "\n";
  const int processed = send_detections(run, metadata_sender, labels, stream, max_detections,
                                        config.integer("inference.frames"), stop);
  run.close();

  // Core candidate: after an RTSP or HTTP MJPEG run, the process exits with code 0 without
  // flushing stdout, so on a pipe or a file the lines below are lost unless std::endl flushes
  // them. Reproduce: inference.frames: 30 on an RTSP MJPEG source, piped through cat.
  std::cout << "processed=" << processed << " video_sender=" << host << ":" << video_port
            << std::endl;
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
