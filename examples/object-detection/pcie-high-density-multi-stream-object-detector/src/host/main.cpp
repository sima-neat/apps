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

// Sends many H.264 RTSP streams over PCIe to the card's shared detector. Every stream's video and
// the detection boxes the card returns for it go to Insight, one channel per stream.

#include "sima_examples/config.h"
#include "sima_examples/detection_egress.h"
#include "sima_examples/labels.h"
#include "sima_examples/stop_signals.h"
#include "utils/bbox_parser.h"
#include "utils/bbox_payload.h"
#include "utils/frame_tracker.h"
#include "utils/result_dispatcher.h"
#include "utils/stall_tracker.h"
#include "utils/udp_sender.h"

#include <gst/app/gstappsink.h>
#include <gst/gst.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace fs = std::filesystem;
namespace pcie = pcie_high_density;

namespace {

using Clock = std::chrono::steady_clock;

constexpr int kPcieQueueSize = 256;
constexpr int kPcieBufferSize = 4194304;
// How long neatpciehost and the host wait for a frame's result.
constexpr std::chrono::seconds kResultTimeout{30};
constexpr std::size_t kFrameTrackerCapacity = 256;
constexpr std::chrono::seconds kStallTimeout = 2 * kResultTimeout;
constexpr std::chrono::seconds kTeardownTimeout{10};
// The streams start apart, so the card's decoders do not all start at once.
constexpr std::chrono::milliseconds kStartupStagger{50};

fs::path parse_args(int argc, char** argv) {
  const fs::path adjacent_config = fs::path(argv[0]).parent_path() / "config.yaml";
  fs::path config_path = fs::exists(adjacent_config)
                             ? adjacent_config
                             : sima_examples::default_config_path(PCIE_HIGH_DENSITY_SOURCE_DIR);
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

std::string gst_quote(std::string_view value) {
  std::string out;
  out.reserve(value.size() + 2U);
  out.push_back('"');
  for (char c : value) {
    if (c == '"' || c == '\\') {
      out.push_back('\\');
    }
    out.push_back(c);
  }
  out.push_back('"');
  return out;
}

// Per stream: RTSP receive, then a tee to the card through a leaky queue and the stamping
// identity, and to Insight when video is enabled. Each card result arrives on its own appsink.
std::string host_pipeline(const sima_examples::Config& config,
                          const std::vector<std::string>& sources, int width, int height) {
  const int fps = config.integer("input.fps");
  const int latency_ms = config.integer("input.rtsp.latency_ms");
  const bool tcp = config.boolean("input.rtsp.tcp");
  const int max_inflight_per_stream = config.integer("inference.max_inflight_per_stream");
  const bool video_enabled = config.boolean("output.video_enabled");
  const std::string insight_host = config.string("output.insight.host");
  const int video_port_base = config.integer("output.insight.video_port_base");

  std::ostringstream pipeline;
  pipeline << "neatpciehost name=pcie queue=" << config.integer("app.pcie_queue")
           << " queuesize=" << kPcieQueueSize << " buffersize=" << kPcieBufferSize
           << " queuedepth=" << config.integer("inference.max_inflight_total")
           << " request-timeout=" << kResultTimeout.count()
           << " card-number=" << config.integer("app.card_id");
  for (int index = 0; index < static_cast<int>(sources.size()); ++index) {
    pipeline << " rtspsrc name=rtsp_" << index
             << " location=" << gst_quote(sources[static_cast<std::size_t>(index)])
             << " latency=" << latency_ms << " do-rtsp-keep-alive=true";
    if (tcp) {
      pipeline << " protocols=tcp";
    }
    pipeline << " rtsp_" << index << ". ! application/x-rtp,media=video,encoding-name=H264"
             << " ! rtph264depay wait-for-keyframe=true"
             << " ! h264parse disable-passthrough=true config-interval=-1"
             << " ! video/x-h264,parsed=true,stream-format=byte-stream,alignment=au,width=" << width
             << ",height=" << height << ",framerate=" << fps << "/1" << " ! tee name=encoded_"
             << index << " encoded_" << index << ". ! queue name=pcie_input_queue_" << index
             << " max-size-buffers=" << max_inflight_per_stream
             << " max-size-bytes=0 max-size-time=0 leaky=upstream" << " ! identity name=pcie_stamp_"
             << index << " silent=true ! pcie.sink_" << index;
    if (video_enabled) {
      pipeline << " encoded_" << index
               << ". ! queue max-size-buffers=1 max-size-bytes=0 max-size-time=0 leaky=downstream"
               << " ! rtph264pay pt=96 config-interval=1 timestamp-offset=0"
               << " ! udpsink host=" << gst_quote(insight_host)
               << " port=" << video_port_base + index << " sync=false async=false";
    }
    pipeline << " pcie.src_" << index << " ! appsink name=result_" << index
             << " emit-signals=true sync=false async=false max-buffers=1 drop=false";
  }
  return pipeline.str();
}

// The first failure of any thread. The message is set before `failed`, both under the mutex, so a
// reader that sees `failed` and then takes the mutex reads the message.
struct Failure {
  std::atomic<bool> failed{false};
  std::mutex mutex;
  std::string message;
};

void record_failure(Failure& failure, std::string message) {
  std::lock_guard lock(failure.mutex);
  if (failure.failed.load(std::memory_order_relaxed)) {
    return;
  }
  failure.message = std::move(message);
  failure.failed.store(true, std::memory_order_release);
}

struct StreamState;

struct PendingResult {
  StreamState* stream = nullptr;
  std::uint64_t identifier = 0;
  std::uint32_t frame_id = 0;
  std::vector<std::uint8_t> payload;
};

using Dispatcher = pcie::ResultDispatcher<PendingResult>;

// One stream, shared by its GStreamer callbacks, the result worker, and the main loop.
struct StreamState {
  int index = 0;
  const std::atomic<bool>* stop = nullptr;
  Failure* failure = nullptr;
  Dispatcher* results = nullptr;
  std::unique_ptr<pcie::UdpSender> metadata_sender;
  pcie::FrameTracker frames{kFrameTrackerCapacity};
  std::atomic<std::uint32_t> next_frame_id{0};
  std::atomic<bool> waiting_for_random_access{true};

  std::atomic<std::uint64_t> frames_received{0};
  std::atomic<std::uint64_t> frames_admitted{0};
  std::atomic<std::uint64_t> frames_dropped_before_admission{0};
  std::atomic<std::uint64_t> frames_skipped_by_card{0};
  std::atomic<std::uint64_t> results_received{0};
  std::atomic<std::uint64_t> results_matched{0};
  std::atomic<std::uint64_t> results_unmatched{0};
  std::atomic<std::uint64_t> results_dropped{0};
  std::atomic<std::uint64_t> metadata_sent{0};
  std::atomic<std::uint64_t> metadata_dropped{0};

  // Used only by the main loop.
  pcie::StallTracker stall_tracker;
  std::uint64_t previous_input_activity = 0;
};

using Streams = std::vector<std::unique_ptr<StreamState>>;

std::int64_t time_ns(GstClockTime value) {
  return GST_CLOCK_TIME_IS_VALID(value) ? static_cast<std::int64_t>(value) : -1;
}

// Stamps each frame bound for the card with GstSimaHostMeta, so its result can be matched to it.
GstPadProbeReturn stamp_input(GstPad*, GstPadProbeInfo* info, gpointer user_data) {
  auto* stream = static_cast<StreamState*>(user_data);
  if ((GST_PAD_PROBE_INFO_TYPE(info) & GST_PAD_PROBE_TYPE_BUFFER) == 0) {
    return GST_PAD_PROBE_OK;
  }
  ++stream->frames_received;

  GstBuffer* buffer = GST_PAD_PROBE_INFO_BUFFER(info);
  if (!buffer) {
    ++stream->frames_dropped_before_admission;
    return GST_PAD_PROBE_DROP;
  }
  // The card decoder needs a random-access frame first, after start and after a queue overrun.
  if (stream->waiting_for_random_access &&
      GST_BUFFER_FLAG_IS_SET(buffer, GST_BUFFER_FLAG_DELTA_UNIT)) {
    ++stream->frames_dropped_before_admission;
    return GST_PAD_PROBE_DROP;
  }
  if (stream->failure->failed || *stream->stop) {
    ++stream->frames_dropped_before_admission;
    return GST_PAD_PROBE_DROP;
  }
  if (!gst_buffer_is_writable(buffer)) {
    buffer = gst_buffer_make_writable(buffer);
    if (!buffer) {
      record_failure(*stream->failure, "stream " + std::to_string(stream->index) +
                                           " could not make its PCIe input writable");
      return GST_PAD_PROBE_DROP;
    }
    GST_PAD_PROBE_INFO_DATA(info) = buffer;
  }

  const std::uint32_t frame_id = stream->next_frame_id.fetch_add(1);
  const std::uint64_t identifier = frame_id;
  GstCustomMeta* meta = gst_buffer_add_custom_meta(buffer, "GstSimaHostMeta");
  GstStructure* structure = meta ? gst_custom_meta_get_structure(meta) : nullptr;
  if (!structure) {
    record_failure(*stream->failure,
                   "stream " + std::to_string(stream->index) + " could not attach GstSimaHostMeta");
    return GST_PAD_PROBE_DROP;
  }
  gst_structure_set(structure, "frame-identifier", G_TYPE_UINT64, identifier, "stream-id",
                    G_TYPE_UINT, static_cast<guint>(stream->index), "frame-id", G_TYPE_UINT,
                    frame_id, nullptr);

  pcie::FrameContext frame;
  frame.identifier = identifier;
  frame.frame_id = frame_id;
  frame.pts_ns = time_ns(GST_BUFFER_PTS(buffer));
  frame.dts_ns = time_ns(GST_BUFFER_DTS(buffer));
  frame.duration_ns = time_ns(GST_BUFFER_DURATION(buffer));
  frame.admitted_at = Clock::now();
  const auto dropped = stream->frames.admit(frame);
  if (!dropped) {
    record_failure(*stream->failure, "stream " + std::to_string(stream->index) +
                                         " generated a duplicate frame identifier");
    return GST_PAD_PROBE_DROP;
  }
  // A frame still waiting behind this many newer ones is one the card skipped.
  stream->frames_skipped_by_card += *dropped;
  stream->waiting_for_random_access = false;
  ++stream->frames_admitted;
  return GST_PAD_PROBE_OK;
}

void input_queue_overrun(GstElement*, gpointer user_data) {
  auto* stream = static_cast<StreamState*>(user_data);
  stream->waiting_for_random_access = true;
  ++stream->frames_dropped_before_admission;
}

// Sends a result's boxes to its stream's Insight channel, with the identity of its frame.
void send_detections(PendingResult result, const std::vector<std::string>& labels, int width,
                     int height, int max_detections) {
  StreamState* stream = result.stream;
  try {
    const auto frame = stream->frames.take(result.frame_id, result.identifier);
    if (!frame) {
      ++stream->results_unmatched;
      return;
    }
    const std::vector<pcie::Box> boxes = pcie::parse_bbox_payload(
        result.payload.data(), result.payload.size(), width, height, max_detections);
    ++stream->results_matched;

    const std::string stream_id = "stream" + std::to_string(stream->index);
    sima_examples::detection_egress::FrameMetadata metadata;
    metadata.stream_index = stream->index;
    metadata.stream_id = stream_id;
    metadata.frame_id = frame->frame_id;
    metadata.pts_ns = frame->pts_ns;
    metadata.dts_ns = frame->dts_ns;
    metadata.duration_ns = frame->duration_ns;
    metadata.input_seq = static_cast<std::int64_t>(frame->identifier);
    metadata.orig_input_seq = static_cast<std::int64_t>(frame->identifier);
    const std::string payload =
        sima_examples::detection_egress::serialize(boxes, labels, width, height, metadata);
    // A nonblocking send drops the message while the socket buffer is full; the final
    // statistics count the drops.
    if (stream->metadata_sender->send(payload)) {
      ++stream->metadata_sent;
    } else {
      ++stream->metadata_dropped;
    }
  } catch (const std::exception& error) {
    record_failure(*stream->failure, "stream " + std::to_string(stream->index) +
                                         " result handling failed: " + error.what());
  }
}

// A result the full dispatcher queue dropped: its frame no longer waits for one.
void discard_result(PendingResult result) {
  StreamState* stream = result.stream;
  if (!stream->frames.take(result.frame_id, result.identifier)) {
    ++stream->results_unmatched;
  }
  ++stream->results_dropped;
}

// Copies a card result off the appsink and queues it, so the streaming thread never waits on the
// metadata send.
GstFlowReturn consume_result(GstAppSink* sink, gpointer user_data) {
  auto* stream = static_cast<StreamState*>(user_data);
  GstSample* sample = gst_app_sink_pull_sample(sink);
  if (!sample) {
    return GST_FLOW_EOS;
  }

  PendingResult result;
  result.stream = stream;
  try {
    GstBuffer* buffer = gst_sample_get_buffer(sample);
    if (!buffer) {
      throw std::runtime_error("result sample has no buffer");
    }
    GstCustomMeta* meta = gst_buffer_get_custom_meta(buffer, "GstSimaHostMeta");
    const GstStructure* structure = meta ? gst_custom_meta_get_structure(meta) : nullptr;
    guint64 identifier = 0;
    guint metadata_stream = 0;
    guint metadata_frame = 0;
    if (!structure || !gst_structure_get_uint64(structure, "frame-identifier", &identifier) ||
        !gst_structure_get_uint(structure, "stream-id", &metadata_stream) ||
        !gst_structure_get_uint(structure, "frame-id", &metadata_frame)) {
      throw std::runtime_error("result is missing PCIe correlation metadata");
    }
    if (metadata_stream != static_cast<guint>(stream->index)) {
      throw std::runtime_error("result stream-id does not match neatpciehost.src_N");
    }
    result.identifier = identifier;
    result.frame_id = metadata_frame;

    result.payload = pcie::copy_bbox_payload(sample);
    ++stream->results_received;
  } catch (const std::exception& error) {
    record_failure(*stream->failure, "stream " + std::to_string(stream->index) +
                                         " result handoff failed: " + error.what());
    gst_sample_unref(sample);
    return GST_FLOW_ERROR;
  }

  gst_sample_unref(sample);
  return stream->results->enqueue(std::move(result)) ? GST_FLOW_OK : GST_FLOW_FLUSHING;
}

void release_pipeline(GstElement* pipeline) {
  gst_element_set_state(pipeline, GST_STATE_NULL);
  gst_object_unref(pipeline);
}

using Pipeline = std::unique_ptr<GstElement, decltype(&release_pipeline)>;

Pipeline parse_pipeline(const std::string& launch) {
  GError* error = nullptr;
  GstElement* pipeline = gst_parse_launch(launch.c_str(), &error);
  if (!pipeline) {
    const std::string message = error ? error->message : "unknown parse error";
    g_clear_error(&error);
    throw std::runtime_error("failed to construct host GStreamer pipeline: " + message);
  }
  if (error) {
    const std::string message = error->message;
    g_clear_error(&error);
    gst_object_unref(pipeline);
    throw std::runtime_error("host GStreamer pipeline is incomplete: " + message);
  }
  return Pipeline(pipeline, release_pipeline);
}

// The element called `name`, with a reference the caller releases.
GstElement* pipeline_element(GstElement* pipeline, const std::string& name) {
  GstElement* element = gst_bin_get_by_name(GST_BIN(pipeline), name.c_str());
  if (!element) {
    throw std::runtime_error("pipeline is missing " + name);
  }
  return element;
}

// Connects one stream's callbacks, and holds its RTSP source back until start_streams.
void attach_stream(GstElement* pipeline, StreamState* stream) {
  const std::string index = std::to_string(stream->index);
  GstElement* source = pipeline_element(pipeline, "rtsp_" + index);
  gst_element_set_locked_state(source, TRUE);
  gst_object_unref(source);

  GstElement* stamp = pipeline_element(pipeline, "pcie_stamp_" + index);
  GstPad* stamp_src = gst_element_get_static_pad(stamp, "src");
  gst_object_unref(stamp);
  if (!stamp_src) {
    throw std::runtime_error("pcie_stamp_" + index + " has no src pad");
  }
  gst_pad_add_probe(stamp_src, GST_PAD_PROBE_TYPE_BUFFER, stamp_input, stream, nullptr);
  gst_object_unref(stamp_src);

  GstElement* input_queue = pipeline_element(pipeline, "pcie_input_queue_" + index);
  g_signal_connect(input_queue, "overrun", G_CALLBACK(input_queue_overrun), stream);
  gst_object_unref(input_queue);

  GstElement* result = pipeline_element(pipeline, "result_" + index);
  g_signal_connect(result, "new-sample", G_CALLBACK(consume_result), stream);
  gst_object_unref(result);
}

// Plays the pipeline, then starts the RTSP sources one after another.
void start_streams(GstElement* pipeline, int stream_count, const std::atomic<bool>& stop) {
  if (gst_element_set_state(pipeline, GST_STATE_PLAYING) == GST_STATE_CHANGE_FAILURE) {
    throw std::runtime_error("failed to start host GStreamer pipeline");
  }
  std::cout << "[host] starting RTSP streams " << kStartupStagger.count() << " ms apart"
            << std::endl;
  for (int index = 0; index < stream_count && !stop; ++index) {
    if (index != 0) {
      std::this_thread::sleep_for(kStartupStagger);
    }
    GstElement* source = pipeline_element(pipeline, "rtsp_" + std::to_string(index));
    gst_element_set_locked_state(source, FALSE);
    const bool started = gst_element_sync_state_with_parent(source);
    gst_object_unref(source);
    if (!started) {
      throw std::runtime_error("failed to start RTSP stream " + std::to_string(index));
    }
  }
}

void check_for_stall(const Streams& streams, Failure& failure, Clock::time_point now) {
  for (const auto& stream : streams) {
    // Queue overruns still report input when a blocked PCIe push prevents stamp_input.
    const std::uint64_t input_activity =
        stream->frames_received + stream->frames_dropped_before_admission;
    const bool input_active =
        input_activity != stream->previous_input_activity && stream->frames_admitted > 0;
    stream->previous_input_activity = input_activity;
    const std::size_t awaiting_result = stream->frames.outstanding();
    // Expired and dropped frames no longer count as work. Continued input still detects a frozen
    // endpoint when backpressure prevents any further admissions.
    if (stream->stall_tracker.update(stream->results_received, awaiting_result > 0 || input_active,
                                     now, kStallTimeout)) {
      const auto seconds =
          std::chrono::duration_cast<std::chrono::seconds>(stream->stall_tracker.stalled_for(now))
              .count();
      record_failure(failure, "stream " + std::to_string(stream->index) +
                                  " stopped returning results: no result for " +
                                  std::to_string(seconds) + " s, frames_awaiting_result=" +
                                  std::to_string(awaiting_result) + ", frames_skipped_by_card=" +
                                  std::to_string(stream->frames_skipped_by_card.load()) +
                                  ". Stop this session and inspect the card application and "
                                  "PCIe endpoint.");
    }
  }
}

void print_final_stats(const Streams& streams, const Dispatcher& results) {
  std::uint64_t frames_received = 0;
  std::uint64_t frames_admitted = 0;
  std::uint64_t frames_dropped_before_admission = 0;
  std::uint64_t frames_skipped_by_card = 0;
  std::size_t frames_awaiting_result = 0;
  std::uint64_t results_matched = 0;
  std::uint64_t results_unmatched = 0;
  std::uint64_t results_dropped = 0;
  std::uint64_t metadata_sent = 0;
  std::uint64_t metadata_dropped = 0;
  for (const auto& stream : streams) {
    frames_received += stream->frames_received;
    frames_admitted += stream->frames_admitted;
    frames_dropped_before_admission += stream->frames_dropped_before_admission;
    frames_skipped_by_card += stream->frames_skipped_by_card;
    frames_awaiting_result += stream->frames.outstanding();
    results_matched += stream->results_matched;
    results_unmatched += stream->results_unmatched;
    results_dropped += stream->results_dropped;
    metadata_sent += stream->metadata_sent;
    metadata_dropped += stream->metadata_dropped;
  }
  std::cout << "[host] final frames_received=" << frames_received
            << " frames_admitted=" << frames_admitted
            << " frames_dropped_before_admission=" << frames_dropped_before_admission
            << " frames_skipped_by_card=" << frames_skipped_by_card
            << " frames_awaiting_result=" << frames_awaiting_result
            << " results_matched=" << results_matched << " results_unmatched=" << results_unmatched
            << " results_dropped=" << results_dropped << " results_pending=" << results.pending()
            << " metadata_sent=" << metadata_sent << " metadata_dropped=" << metadata_dropped
            << std::endl;
}

int run_app(const fs::path& config_path) {
  const auto config = sima_examples::Config::load(config_path);
  const auto sources = config.string_list("input.source");
  const auto labels = sima_examples::load_labels(config.string("model.labels"));
  // The stream caps the card receives and the box parse use the same frame size and box count.
  const int width = config.integer("input.width");
  const int height = config.integer("input.height");
  const int max_detections = config.integer("inference.max_detections");

  gst_init(nullptr, nullptr);
  GstElementFactory* pcie_factory = gst_element_factory_find("neatpciehost");
  if (!pcie_factory) {
    throw std::runtime_error("GStreamer element neatpciehost is not installed");
  }
  gst_object_unref(pcie_factory);

  const std::atomic<bool>& stop = sima_examples::stop_on_signals();
  Failure failure;
  // Declared in this order so that the pipeline stops first, then the result worker, and the
  // streams their callbacks use go last.
  Streams streams;
  Dispatcher results(
      std::max<std::size_t>(256U, sources.size() * 64U),
      [&](PendingResult result) {
        send_detections(std::move(result), labels, width, height, max_detections);
      },
      discard_result);
  const Pipeline pipeline = parse_pipeline(host_pipeline(config, sources, width, height));
  for (int index = 0; index < static_cast<int>(sources.size()); ++index) {
    auto stream = std::make_unique<StreamState>();
    stream->index = index;
    stream->stop = &stop;
    stream->failure = &failure;
    stream->results = &results;
    stream->metadata_sender = std::make_unique<pcie::UdpSender>(
        config.string("output.insight.host"),
        config.integer("output.insight.metadata_port_base") + index);
    attach_stream(pipeline.get(), stream.get());
    streams.push_back(std::move(stream));
  }

  start_streams(pipeline.get(), static_cast<int>(streams.size()), stop);
  std::cout << "[host] running streams=" << streams.size()
            << " card_id=" << config.integer("app.card_id")
            << " pcie_queue=" << config.integer("app.pcie_queue")
            << " insight=" << config.string("output.insight.host") << std::endl;

  GstBus* bus = gst_element_get_bus(pipeline.get());
  bool end_of_stream = false;
  while (!stop && !end_of_stream && !failure.failed) {
    GstMessage* message = gst_bus_timed_pop_filtered(
        bus, 250 * GST_MSECOND, static_cast<GstMessageType>(GST_MESSAGE_ERROR | GST_MESSAGE_EOS));
    if (message) {
      if (GST_MESSAGE_TYPE(message) == GST_MESSAGE_ERROR) {
        GError* error = nullptr;
        gchar* debug = nullptr;
        gst_message_parse_error(message, &error, &debug);
        std::string text = error ? error->message : "unknown GStreamer error";
        if (debug && *debug) {
          text += " (" + std::string(debug) + ")";
        }
        g_clear_error(&error);
        g_free(debug);
        record_failure(failure, std::move(text));
      } else {
        end_of_stream = true;
      }
      gst_message_unref(message);
    }

    const auto now = Clock::now();
    for (const auto& stream : streams) {
      // A frame without a result by now is one the card skipped for a newer frame of its stream.
      stream->frames_skipped_by_card += stream->frames.expire(now, kResultTimeout);
    }
    check_for_stall(streams, failure, now);
  }
  gst_object_unref(bus);

  // Report the failure before tearing down: the teardown may be cut short by the watchdog.
  if (failure.failed) {
    std::lock_guard lock(failure.mutex);
    std::cerr << "[host] failed: " << failure.message << std::endl;
  }

  // Tearing down rtspsrc and neatpciehost can block when the card no longer answers. Give the
  // orderly path a bounded time, then exit without waiting for it.
  std::atomic<bool> teardown_done{false};
  std::thread teardown_watchdog([&] {
    const auto deadline = Clock::now() + kTeardownTimeout;
    while (!teardown_done && Clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    if (!teardown_done) {
      print_final_stats(streams, results);
      std::cerr << "[host] teardown did not finish within " << kTeardownTimeout.count()
                << " s; exiting without waiting for the card. Reboot the card before starting "
                   "a new session."
                << std::endl;
      std::_Exit(3);
    }
  });
  gst_element_send_event(pipeline.get(), gst_event_new_eos());
  gst_element_set_state(pipeline.get(), GST_STATE_NULL);
  results.stop();
  teardown_done = true;
  teardown_watchdog.join();
  print_final_stats(streams, results);
  return failure.failed ? 1 : 0;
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
