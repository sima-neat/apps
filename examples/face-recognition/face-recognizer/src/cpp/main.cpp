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

// Names the people in one RTSP stream with SCRFD and ArcFace, shown in Insight. At start, the
// photos in app.gallery_dir become the gallery of known people. SCRFD finds each face in the
// stream, ArcFace embeds it, and Insight receives the video and every face's box with its
// person's name or "unknown".

#include "neat.h"
#include "sima_examples/config.h"
#include "sima_examples/detection_egress.h"
#include "sima_examples/example_utils.h"
#include "sima_examples/pull_status.h"
#include "sima_examples/rtsp_probe.h"
#include "sima_examples/stop_signals.h"
#include "utils/recognition.h"
#include "utils/scrfd.h"

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace neat = simaai::neat;
namespace groups = simaai::neat::nodes::groups;

namespace {

constexpr int kPullTimeoutMs = 100;
// How long one SCRFD or ArcFace run on the host may take before the application stops.
constexpr int kModelTimeoutMs = 5000;
// Each face costs one ArcFace run, so the frame time grows with the faces in view.
constexpr int kMaxFaces = 20;

const std::map<std::string, groups::RtspCodec> kRtspCodecs = {
    {"h264", groups::RtspCodec::H264},
    {"h265", groups::RtspCodec::H265},
};
const std::map<std::string, neat::SimaDecodeType> kDecodeTypes = {
    {"h264", neat::SimaDecodeType::H264},
    {"h265", neat::SimaDecodeType::H265},
};

fs::path parse_args(int argc, char** argv) {
  fs::path config_path = sima_examples::default_config_path(SIMANEAT_APPS_EXAMPLE_SOURCE_DIR);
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

// A model fed `size` x `size` x 3 float32 tensors the host prepared.
neat::Model::Options tensor_input_options(int size) {
  neat::Model::Options options;
  options.preprocess.kind = neat::InputKind::Tensor;
  options.preprocess.input_max_width = size;
  options.preprocess.input_max_height = size;
  options.preprocess.input_max_depth = 3;
  return options;
}

// SCRFD on the decoded frames: the EV74 letterboxes each NV12 frame to RGB in [0, 1].
neat::Model::Options detector_options(const sima_examples::RtspStreamInfo& stream) {
  neat::Model::Options options;
  options.preprocess.kind = neat::InputKind::Image;
  options.preprocess.enable = neat::AutoFlag::On;
  options.preprocess.color_convert.input_format = neat::PreprocessColorFormat::NV12;
  options.preprocess.input_max_width = stream.width;
  options.preprocess.input_max_height = stream.height;
  options.preprocess.resize.enable = neat::AutoFlag::On;
  // SCRFD was trained with black bars. The model package sets neither the bars nor the
  // normalization, and Auto leaves normalization off.
  options.preprocess.resize.pad_value = 0;
  options.preprocess.normalize.enable = neat::AutoFlag::On;
  options.advanced_execution.postprocess_target = "EV74";
  return options;
}

groups::RtspEncodedInputOptions rtsp_options(const sima_examples::Config& config,
                                             const sima_examples::RtspStreamInfo& stream) {
  groups::RtspEncodedInputOptions options;
  options.url = config.string("input.source");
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

// Hardware decode to NV12 frames at the stream's size.
neat::Graph decoder_graph(const sima_examples::Config& config,
                          const sima_examples::RtspStreamInfo& stream) {
  neat::SimaDecodeOptions decode;
  decode.type = config.choice("input.codec", kDecodeTypes);
  decode.dec_width = stream.width;
  decode.dec_height = stream.height;
  neat::Graph graph("decoder");
  graph.add(neat::nodes::SimaDecode(decode));
  return graph;
}

// The "detector" branch -> SCRFD -> "detections" output.
neat::Graph detector_graph(neat::Model& detector) {
  neat::Graph frames;
  frames.add(neat::nodes::Input("detector"));
  neat::Graph detections;
  detections.add(neat::nodes::Output("detections"));
  neat::Graph model_graph = detector.graph();
  neat::Graph graph("detector");
  graph.connect(frames, model_graph);
  graph.connect(model_graph, detections);
  return graph;
}

// The "frame" branch -> "frame" output: the decoded frame the faces are cropped from.
neat::Graph frame_graph() {
  neat::Graph graph("frame");
  graph.add(neat::nodes::Output("frame"));
  return graph;
}

// Send the stream to Insight as received.
groups::VideoSenderOptions video_options(const sima_examples::Config& config) {
  auto options = groups::VideoSenderOptions::Passthrough(config.choice("input.codec", kRtspCodecs));
  options.host = config.string("output.insight.host");
  options.video_port_base = config.integer("output.insight.video_port_base");
  return options;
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
  // 3, not 4: Core reads a queue_depth of 4 as unset and applies Realtime's 2.
  options.queue_depth = 3;
  options.output_memory = neat::OutputMemory::ZeroCopy;
  return options;
}

double seconds_since(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

// Each tensor's values as float32. A bfloat16 value is the upper half of a float32.
std::vector<std::vector<float>> arrays(const neat::TensorList& tensors) {
  std::vector<std::vector<float>> values;
  for (const auto& tensor : tensors) {
    auto& out = values.emplace_back();
    const std::size_t bytes = tensor.dense_bytes_tight();
    if (tensor.dtype == neat::TensorDType::Float32) {
      out.resize(bytes / sizeof(float));
      sima_examples::require(
          tensor.copy_dense_bytes_tight_to(reinterpret_cast<std::uint8_t*>(out.data()), bytes),
          "cannot read a model output");
    } else if (tensor.dtype == neat::TensorDType::BFloat16) {
      std::vector<std::uint16_t> halves(bytes / sizeof(std::uint16_t));
      sima_examples::require(
          tensor.copy_dense_bytes_tight_to(reinterpret_cast<std::uint8_t*>(halves.data()), bytes),
          "cannot read a model output");
      out.resize(halves.size());
      for (std::size_t i = 0; i < halves.size(); ++i) {
        const std::uint32_t bits = static_cast<std::uint32_t>(halves[i]) << 16;
        std::memcpy(&out[i], &bits, sizeof(float));
      }
    } else {
      throw std::runtime_error("model output is neither float32 nor bfloat16");
    }
  }
  return values;
}

// The outputs of one host-side run of `model` on `image`.
std::vector<std::vector<float>> run_model(neat::Model& model, const std::string& name,
                                          const cv::Mat& image) {
  try {
    return arrays(model.run(std::vector<cv::Mat>{image}, kModelTimeoutMs));
  } catch (const std::exception& error) {
    throw std::runtime_error(name + ": " + error.what());
  }
}

// The tensors of the field `label` of a joined sample.
neat::TensorList field_tensors(const neat::Sample& sample, const std::string& label) {
  for (const auto& field : sample.fields) {
    if (field.stream_label == label) {
      return neat::tensors_from_sample(field);
    }
  }
  throw std::runtime_error("the joined sample has no " + label + " field");
}

// A decoded NV12 frame as a BGR image, converted from a view of the mapped planes.
cv::Mat frame_bgr(const neat::Tensor& frame) {
  const auto nv12 = frame.map_nv12_read();
  sima_examples::require(nv12.has_value(), "the decoded frame is not NV12");
  const auto& view = nv12->view;
  // cvtColorTwoPlane only reads the views, so dropping const here writes nothing.
  const cv::Mat y(view.height, view.width, CV_8UC1, const_cast<std::uint8_t*>(view.y),
                  static_cast<std::size_t>(view.y_stride));
  const cv::Mat uv(view.height / 2, view.width / 2, CV_8UC2, const_cast<std::uint8_t*>(view.uv),
                   static_cast<std::size_t>(view.uv_stride));
  cv::Mat bgr;
  cv::cvtColorTwoPlane(y, uv, bgr, cv::COLOR_YUV2BGR_NV12);
  return bgr;
}

// The unit-length ArcFace embedding of one face of `bgr`.
recognition::Embedding embed_face(neat::Model& arcface, const cv::Mat& bgr,
                                  const scrfd::Face& face) {
  const auto output = run_model(arcface, "ArcFace", recognition::aligned_face(bgr, face.landmarks));
  return recognition::unit(output.at(0));
}

// Embed the best face of each photo in app.gallery_dir.
recognition::Gallery build_gallery(const sima_examples::Config& config,
                                   const fs::path& detector_path, neat::Model& arcface) {
  // The photos have many sizes, so the host letterboxes them, and this SCRFD takes tensors.
  neat::Model detector(detector_path.string(), tensor_input_options(scrfd::kInputSize));
  const auto min_score = static_cast<float>(config.number("inference.min_score"));
  const auto embed_photo = [&](const cv::Mat& bgr) -> std::optional<recognition::Embedding> {
    const auto [pixels, fit] = scrfd::photo_input(bgr);
    const auto faces = scrfd::decode(run_model(detector, "SCRFD", pixels), fit, min_score, 1);
    if (faces.empty()) {
      return std::nullopt;
    }
    return embed_face(arcface, bgr, faces.front());
  };
  return recognition::load_gallery(config.string("app.gallery_dir"), embed_photo);
}

// Send every frame's faces and names to Insight until inference.frames (0: no limit) or a stop
// signal; return the frame count.
int send_faces(neat::Run& run, neat::Model& arcface, const recognition::Gallery& gallery,
               neat::MetadataSender& metadata_sender, const sima_examples::RtspStreamInfo& stream,
               const sima_examples::Config& config, const std::atomic<bool>& stop) {
  const scrfd::Letterbox fit = scrfd::letterbox(stream.width, stream.height);
  const auto min_score = static_cast<float>(config.number("inference.min_score"));
  const double threshold = config.number("app.match_threshold");
  const double margin = config.number("app.match_margin");
  const int frames = config.integer("inference.frames");
  int processed = 0;
  while (!stop && (frames == 0 || processed < frames)) {
    neat::Sample sample;
    neat::PullError error;
    const auto status = run.pull("faces", kPullTimeoutMs, sample, &error);
    if (!sima_examples::pull_status_has_sample(status, "faces", error, run.last_error())) {
      continue;
    }
    auto faces =
        scrfd::decode(arrays(field_tensors(sample, "detections")), fit, min_score, kMaxFaces);
    if (!faces.empty()) {
      const cv::Mat bgr = frame_bgr(field_tensors(sample, "frame").at(0));
      for (auto& face : faces) {
        face.class_id =
            recognition::match(embed_face(arcface, bgr, face), gallery, threshold, margin);
      }
    }
    const std::string payload = sima_examples::detection_egress::serialize(
        faces, gallery.names, stream.width, stream.height,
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
  const auto stream = sima_examples::probe_rtsp_stream_info(
      config.string("input.source"), config.boolean("input.rtsp.tcp"),
      {config.integer("input.width"), config.integer("input.height"), config.integer("input.fps")});
  const fs::path config_dir = fs::absolute(config_path).parent_path();
  const fs::path detector_path = config_dir / config.string("model.path");
  neat::Model arcface((config_dir / config.string("app.embedding_model_path")).string(),
                      tensor_input_options(recognition::kArcFaceSize));
  auto started = std::chrono::steady_clock::now();
  const recognition::Gallery gallery = build_gallery(config, detector_path, arcface);
  const double gallery_seconds = seconds_since(started);
  std::string names;
  for (const auto& name : gallery.names) {
    names += (names.empty() ? "" : ",") + name;
  }
  std::cout << "gallery=" << names << " people=" << gallery.names.size()
            << " seconds=" << cv::format("%.1f", gallery_seconds) << "\n";
  neat::Model detector(detector_path.string(), detector_options(stream));

  auto rtsp = groups::RtspEncodedInput(rtsp_options(config, stream));
  const neat::Graph decoder = decoder_graph(config, stream);
  auto decoded = neat::graphs::Branch("decoded", {"detector", "frame"});
  const neat::Graph detections = detector_graph(detector);
  const neat::Graph frames = frame_graph();
  // Pairs each frame with its detections, so every face is cropped from the frame it was in.
  auto faces =
      neat::graphs::Combine({"frame", "detections"}, "faces", neat::CombinePolicy::ByFrame);
  neat::Graph graph;
  graph.connect(rtsp, decoder);
  // A plain link lets Core tee the encoded stream to the decoder and the video sender.
  graph.connect(rtsp, groups::VideoSender(video_options(config)));
  graph.connect(decoder, decoded);
  graph.connect(decoded, detections);
  graph.connect(decoded, frames);
  graph.connect(detections, faces);
  graph.connect(frames, faces);

  std::string error;
  neat::MetadataSender metadata_sender(metadata_options(config), &error);
  sima_examples::require(metadata_sender.ok(), error);
  const std::atomic<bool>& stop = sima_examples::stop_on_signals();
  // The Run's destructor closes it when send_faces throws.
  neat::Run run = graph.build(run_options());
  std::cout << "source=" << config.string("input.source")
            << " codec=" << config.string("input.codec") << " stream=" << stream.width << "x"
            << stream.height << "@" << stream.fps
            << " insight=" << config.string("output.insight.host")
            << " video=" << config.integer("output.insight.video_port_base")
            << " metadata=" << config.integer("output.insight.metadata_port_base") << "\n";
  started = std::chrono::steady_clock::now();
  const int processed = send_faces(run, arcface, gallery, metadata_sender, stream, config, stop);
  run.close();

  const double seconds = seconds_since(started);
  // Core gap: lines printed just before exit can be lost on a pipe. std::endl narrows the race.
  std::cout << "processed=" << processed << " fps=" << cv::format("%.1f", processed / seconds)
            << std::endl;
  if (metadata_sender.stats().send_failures > 0) {
    std::cout << metadata_sender.stats().send_failures << " metadata messages dropped" << std::endl;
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
