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

// Detects objects on the H.264 streams a PCIe host sends to the card, with one shared YOLO26
// model. Each stream's detection boxes go back to the host on that stream's PCIe channel.

#include "neat.h"
#include "sima_examples/config.h"
#include "sima_examples/stop_signals.h"
#include "utils/pcie_result_sink.h"

#include <atomic>
#include <chrono>
#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

namespace fs = std::filesystem;
namespace neat = simaai::neat;

namespace {

constexpr std::chrono::milliseconds kRunPollInterval{250};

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

neat::Model::Options model_options(const sima_examples::Config& config) {
  neat::Model::Options options;
  options.verbose = neat::VerboseOptions::quiet();
  options.preprocess.kind = neat::InputKind::Image;
  options.preprocess.enable = neat::AutoFlag::On;
  options.preprocess.color_convert.input_format = neat::PreprocessColorFormat::NV12;
  options.preprocess.preset = neat::NormalizePreset::COCO_YOLO;
  options.decode_type = neat::BoxDecodeType::YoloV26;
  options.score_threshold = config.number("inference.min_score");
  options.nms_iou_threshold = config.number("inference.nms_iou");
  options.top_k = config.integer("inference.max_detections");
  return options;
}

neat::PCIeSrcOptions pcie_options(const sima_examples::Config& config, int pcie_queue) {
  neat::PCIeSrcOptions options;
  options.queue = pcie_queue;
  options.pool_size = config.integer("input.pcie.pool_size");
  return options;
}

// Hardware decode of one stream to NV12 frames at the configured size, ending at "detector_frame".
neat::Graph decoder_graph(const sima_examples::Config& config, int index) {
  const int width = config.integer("input.width");
  const int height = config.integer("input.height");
  const int fps = config.integer("input.fps");
  neat::SimaDecodeOptions decode;
  decode.decoder_name = "pcie_decoder_" + std::to_string(index);
  decode.next_element = "CVU";
  decode.dec_width = width;
  decode.dec_height = height;
  decode.dec_fps = fps;
  decode.num_buffers = config.integer("input.decoder_buffers");
  // Never fewer than the PCIe source's receive buffers per stream.
  decode.input_buffers = config.integer("input.pcie.pool_size");
  decode.decoder_tuning = "throughput-low-latency";
  decode.memory_opt = true;
  neat::Graph graph("pcie-decoder-" + std::to_string(index));
  graph.add(neat::nodes::SimaDecode(std::move(decode)));
  graph.add(neat::nodes::CapsRaw("NV12", width, height, fps));
  graph.add(neat::nodes::Output("detector_frame"));
  return graph;
}

// Feed the shared model the latest frame of each stream, with bounded frames in flight.
neat::GraphLinkOptions detector_link(const sima_examples::Config& config, int index) {
  neat::GraphLinkOptions link;
  link.policy = neat::GraphLinkPolicy::RealtimeLatestByStream;
  link.stream_id = std::to_string(index);
  link.max_inflight_per_stream = config.integer("inference.max_inflight_per_stream");
  link.max_inflight_total = config.integer("inference.max_inflight_total");
  return link;
}

neat::GraphOptions graph_options(const sima_examples::Config& config) {
  neat::GraphOptions options;
  options.advanced_execution.internal_queue_depth =
      config.integer("inference.internal_queue_depth");
  return options;
}

neat::RunOptions run_options() {
  neat::RunOptions options;
  options.preset = neat::RunPreset::Realtime;
  options.output_memory = neat::OutputMemory::ZeroCopy;
  return options;
}

int run_app(const fs::path& config_path) {
  const auto config = sima_examples::Config::load(config_path);
  const int stream_count = static_cast<int>(config.string_list("input.source").size());
  const int pcie_queue = config.integer("input.pcie.queue");
  const fs::path model_path = fs::absolute(config_path).parent_path() / config.string("model.path");
  neat::Model model(model_path.string(), model_options(config));
  const neat::Graph detector = model.graph();
  neat::Graph results;
  results.add(std::make_shared<pcie_high_density::PcieResultSink>(stream_count, pcie_queue));

  neat::Graph graph(graph_options(config));
  const auto source = neat::nodes::PCIeSrc(pcie_options(config, pcie_queue));
  for (int index = 0; index < stream_count; ++index) {
    const neat::Graph decoder = decoder_graph(config, index);
    graph.connect(source, "src_" + std::to_string(index), decoder);
    graph.connect(decoder, detector, detector_link(config, index));
  }
  graph.connect(detector, results);
  std::cout << "streams=" << stream_count << " pcie_queue=" << pcie_queue << std::endl;

  const std::atomic<bool>& stop = sima_examples::stop_on_signals();
  neat::Run run = graph.build(run_options());
  std::cout << "[card] PCIe source, shared detector, and result sink are running" << std::endl;
  while (!stop && run.running()) {
    std::this_thread::sleep_for(kRunPollInterval);
  }
  // The Run's destructor closes it when this throws.
  if (!stop) {
    throw std::runtime_error("card pipeline stopped unexpectedly");
  }
  run.close();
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
