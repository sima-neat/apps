#include "../../src/cpp/utils/pcie_result_sink.h"
#include "../../src/host/utils/bbox_parser.h"
#include "../../src/host/utils/frame_tracker.h"
#include "../../src/host/utils/result_dispatcher.h"
#include "../../src/host/utils/stall_tracker.h"
#include "../../src/host/utils/udp_sender.h"
#include "sima_examples/config.h"
#include "sima_examples/labels.h"
#include "sima_examples/testing/test_checks.h"
#include "sima_examples/testing/test_config.h"

#include <arpa/inet.h>
#include <gst/app/gstappsink.h>
#include <gst/app/gstappsrc.h>
#include <gst/gst.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <future>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace fs = std::filesystem;
namespace pcie = pcie_high_density;

using sima_examples::testing::expect_true;

namespace {

using Clock = std::chrono::steady_clock;

// The checks the application leaves to its config: the values both programs read are usable.
bool test_shipped_profiles_load_with_usable_values() {
  const fs::path common_dir =
      "examples/object-detection/pcie-high-density-multi-stream-object-detector/src/common";
  const std::vector<std::pair<std::string, int>> profiles{
      {"config.yaml", 20}, {"config-30x720p20fps.yaml", 30}, {"config-60x720p10fps.yaml", 60}};
  bool ok = true;
  for (const auto& [filename, stream_count] : profiles) {
    const auto config = sima_examples::testing::shipped_config(common_dir / filename);
    const int streams = static_cast<int>(config.string_list("input.source").size());
    ok &= expect_true(streams == stream_count, filename + " lists every stream of its profile");
    ok &= expect_true(!config.string("model.path").empty(), filename + " names a model");
    ok &= expect_true(sima_examples::load_labels(config.string("model.labels")).size() == 80,
                      filename + " names the 80 COCO labels");
    ok &= expect_true(config.integer("input.width") > 0 && config.integer("input.height") > 0 &&
                          config.integer("input.fps") > 0,
                      filename + " sets the frame size and rate, which the card cannot probe");

    const double min_score = config.number("inference.min_score");
    const double nms_iou = config.number("inference.nms_iou");
    ok &= expect_true(min_score >= 0.0 && min_score <= 1.0 && nms_iou >= 0.0 && nms_iou <= 1.0,
                      filename + " sets a score and an IoU from 0 to 1");
    ok &= expect_true(config.integer("inference.max_detections") > 0,
                      filename + " keeps at least one box per frame");
    const int per_stream = config.integer("inference.max_inflight_per_stream");
    const int total = config.integer("inference.max_inflight_total");
    // The host's PCIe queue holds 256 requests.
    ok &= expect_true(per_stream > 0 && per_stream <= total && total <= 256,
                      filename + " bounds the frames in flight per stream by the total");

    ok &= expect_true(config.integer("app.card_id") >= 0 && config.integer("app.card_id") <= 7,
                      filename + " names a card from 0 to 7");
    ok &= expect_true(config.integer("input.pcie.queue") >= 0 &&
                          config.integer("input.pcie.queue") <= 5,
                      filename + " names a PCIe queue from 0 to 5");
    const int pool_size = config.integer("input.pcie.pool_size");
    const int decoder_buffers = config.integer("input.decoder_buffers");
    ok &= expect_true(pool_size >= 2 && pool_size <= 120 && decoder_buffers >= 1 &&
                          decoder_buffers <= 64,
                      filename + " sets 2 to 120 PCIe and 1 to 64 decoder buffers per stream");
    const int internal_queue_depth = config.integer("inference.internal_queue_depth");
    ok &= expect_true(internal_queue_depth >= 0 && internal_queue_depth <= 32,
                      filename + " sets an internal queue depth up to 32");

    const int video_port_base = config.integer("output.insight.video_port_base");
    const int metadata_port_base = config.integer("output.insight.metadata_port_base");
    ok &= expect_true(!config.string("output.insight.host").empty(),
                      filename + " names the Insight host");
    ok &= expect_true(video_port_base > 0 && video_port_base + streams - 1 <= 65535 &&
                          metadata_port_base > 0 && metadata_port_base + streams - 1 <= 65535,
                      filename + " gives every stream a valid port");
    ok &= expect_true(video_port_base + streams <= metadata_port_base ||
                          metadata_port_base + streams <= video_port_base,
                      filename + " keeps the video and metadata ports apart");
  }
  return ok;
}

const Clock::time_point kBase{};
Clock::time_point at(int seconds) {
  return kBase + std::chrono::seconds(seconds);
}
const std::chrono::milliseconds kTimeout{60000};

// Healthy steady state: the card keeps returning results with a small, constant backlog in
// flight. Progress each tick must keep the detector quiet.
bool test_steady_progress_never_trips() {
  pcie::StallTracker tracker;
  std::uint64_t returned = 0;
  std::uint64_t admitted = 5;
  bool tripped = false;
  for (int s = 0; s <= 300; ++s) {
    admitted += 30;
    returned += 30;
    tripped |= tracker.update(returned, admitted > returned, at(s), kTimeout);
  }
  return expect_true(!tripped, "steady progress with a constant backlog never trips");
}

// Idle time must not count toward the deadline: after 70 idle seconds with nothing outstanding,
// a newly admitted frame must not trip.
bool test_idle_then_admit_does_not_instantly_trip() {
  pcie::StallTracker tracker;
  std::uint64_t returned = 100;
  std::uint64_t admitted = 100;

  bool tripped_idle = false;
  for (int s = 0; s <= 70; ++s) {
    tripped_idle |= tracker.update(returned, admitted > returned, at(s), kTimeout);
  }
  bool ok = expect_true(!tripped_idle, "no trip during a 70 s idle gap (nothing outstanding)");

  admitted = 101;
  const bool tripped_now = tracker.update(returned, admitted > returned, at(71), kTimeout);
  ok &= expect_true(!tripped_now, "a frame admitted after 70 s idle does not instantly trip");

  bool tripped_before_deadline = false;
  for (int s = 72; s <= 129; ++s) {
    tripped_before_deadline |= tracker.update(returned, admitted > returned, at(s), kTimeout);
  }
  ok &= expect_true(!tripped_before_deadline, "does not trip before the timeout elapses");

  const bool tripped_after = tracker.update(returned, admitted > returned, at(132), kTimeout);
  ok &= expect_true(tripped_after, "trips once the timeout elapses after the admission");
  return ok;
}

// A freeze with work already outstanding must trip even though no further frames are admitted.
bool test_freeze_with_outstanding_work_trips() {
  pcie::StallTracker tracker;
  std::uint64_t returned = 0;
  std::uint64_t admitted = 0;
  for (int s = 0; s < 10; ++s) {
    admitted += 30;
    returned += 30;
    tracker.update(returned, admitted > returned, at(s), kTimeout);
  }

  admitted += 20;

  bool tripped_before_deadline = false;
  for (int s = 10; s <= 68; ++s) {
    tripped_before_deadline |= tracker.update(returned, admitted > returned, at(s), kTimeout);
  }
  bool ok = expect_true(!tripped_before_deadline, "freeze does not trip before the timeout");

  const bool tripped_after = tracker.update(returned, admitted > returned, at(72), kTimeout);
  ok &= expect_true(tripped_after, "freeze with outstanding work trips without any new admissions");
  return ok;
}

bool test_each_stream_has_its_own_deadline() {
  pcie::StallTracker stalled;
  pcie::StallTracker healthy;
  bool stalled_tripped = false;
  bool healthy_tripped = false;
  for (int s = 0; s <= 300; ++s) {
    stalled_tripped |= stalled.update(0, true, at(s), kTimeout);
    healthy_tripped |= healthy.update(static_cast<std::uint64_t>(s), true, at(s), kTimeout);
  }
  bool ok =
      expect_true(stalled_tripped, "one stalled stream trips despite another stream's progress");
  ok &= expect_true(!healthy_tripped, "the healthy stream does not trip");
  return ok;
}

bool test_expired_work_does_not_poison_idle_or_restart() {
  pcie::StallTracker tracker;
  bool tripped = false;
  for (int s = 0; s <= 100; ++s) {
    tripped |= tracker.update(1, s < 30, at(s), kTimeout);
  }
  bool ok =
      expect_true(!tripped, "expired contexts with no further input do not cause a false stall");
  ok &= expect_true(!tracker.update(1, true, at(101), kTimeout),
                    "a new frame after expired work gets a fresh deadline");
  ok &= expect_true(tracker.update(1, true, at(162), kTimeout),
                    "new outstanding work still trips if it freezes");
  return ok;
}

bool test_continued_input_detects_freeze_after_contexts_expire() {
  pcie::StallTracker tracker;
  bool tripped = false;
  for (int s = 0; s <= 61; ++s) {
    tripped |= tracker.update(0, true, at(s), kTimeout);
  }
  return expect_true(tripped,
                     "continued input detects a frozen endpoint even after contexts expire");
}

pcie::FrameContext frame_at(std::uint32_t frame_id, int seconds) {
  pcie::FrameContext frame;
  frame.identifier = 1000U + frame_id;
  frame.frame_id = frame_id;
  frame.pts_ns = static_cast<std::int64_t>(frame_id) * 33'333'333;
  frame.admitted_at = at(seconds);
  return frame;
}

bool test_frame_tracker_returns_an_admitted_frame_once() {
  pcie::FrameTracker tracker(4);
  bool ok = expect_true(tracker.admit(frame_at(7, 0)) && tracker.outstanding() == 1,
                        "an admitted frame waits for its result");
  ok &= expect_true(!tracker.admit(frame_at(7, 1)) && tracker.outstanding() == 1,
                    "a frame ID that is already waiting is refused");
  const auto frame = tracker.take(7, 1007);
  ok &= expect_true(frame && frame->identifier == 1007 && frame->pts_ns == 7 * 33'333'333 &&
                        frame->admitted_at == at(0),
                    "a result takes the frame that was admitted");
  ok &= expect_true(!tracker.take(7, 1007) && tracker.outstanding() == 0,
                    "a frame is taken only once");
  return ok;
}

bool test_frame_tracker_misses_a_result_with_another_identifier() {
  pcie::FrameTracker tracker(4);
  tracker.admit(frame_at(3, 0));
  bool ok = expect_true(!tracker.take(3, 999) && tracker.outstanding() == 1,
                        "a result whose identifier differs misses and leaves the frame waiting");
  ok &= expect_true(tracker.take(3, 1003).has_value(), "the matching result still takes it");
  return ok;
}

bool test_frame_tracker_expires_frames_older_than_the_timeout() {
  pcie::FrameTracker tracker(8);
  for (const auto& [frame_id, seconds] :
       std::vector<std::pair<std::uint32_t, int>>{{0, 0}, {1, 10}, {2, 15}, {3, 25}}) {
    tracker.admit(frame_at(frame_id, seconds));
  }
  const std::size_t expired = tracker.expire(at(30), std::chrono::seconds(15));
  bool ok = expect_true(expired == 2 && tracker.outstanding() == 2,
                        "expire removes and counts the frames older than the timeout");
  ok &= expect_true(!tracker.take(0, 1000) && !tracker.take(1, 1001) &&
                        tracker.take(2, 1002).has_value() && tracker.take(3, 1003).has_value(),
                    "a frame exactly as old as the timeout still waits");
  return ok;
}

bool test_frame_tracker_drops_the_oldest_frame_beyond_its_capacity() {
  pcie::FrameTracker tracker(3);
  tracker.admit(frame_at(12, 0));
  tracker.admit(frame_at(10, 1));
  bool ok = expect_true(tracker.admit(frame_at(11, 2)) == std::optional<std::size_t>(0),
                        "a frame within the capacity drops none");
  ok &= expect_true(tracker.admit(frame_at(13, 3)) == std::optional<std::size_t>(1) &&
                        tracker.outstanding() == 3,
                    "a frame beyond the capacity drops one and the tracker holds its capacity");
  ok &= expect_true(!tracker.take(12, 1012) && tracker.take(10, 1010).has_value() &&
                        tracker.take(11, 1011).has_value() && tracker.take(13, 1013).has_value(),
                    "the earliest admitted frame is the one dropped");
  return ok;
}

std::vector<std::uint8_t> bbox_payload(std::uint32_t count,
                                       const std::vector<pcie::RawBox>& records) {
  std::vector<std::uint8_t> payload(sizeof(count) + records.size() * sizeof(pcie::RawBox));
  std::memcpy(payload.data(), &count, sizeof(count));
  if (!records.empty()) {
    std::memcpy(payload.data() + sizeof(count), records.data(),
                records.size() * sizeof(pcie::RawBox));
  }
  return payload;
}

std::string parse_error(const std::vector<std::uint8_t>& payload, int top_k) {
  try {
    pcie::parse_bbox_payload(payload.data(), payload.size(), 640, 480, top_k);
  } catch (const std::exception& error) {
    return error.what();
  }
  return "no error";
}

bool test_bbox_payload_gives_its_boxes_clamped_to_the_frame() {
  const std::vector<pcie::RawBox> records{
      {10, 20, 30, 40, 0.9F, 1},
      {-5, 300, 100, 250, 0.5F, 2},
      {600, 400, 100, 100, 0.25F, 79},
  };
  const auto payload = bbox_payload(3, records);
  const auto boxes = pcie::parse_bbox_payload(payload.data(), payload.size(), 640, 480, 50);
  const auto is = [](const pcie::Box& box, float x1, float y1, float x2, float y2, float score,
                     int class_id) {
    return box.x1 == x1 && box.y1 == y1 && box.x2 == x2 && box.y2 == y2 && box.score == score &&
           box.class_id == class_id;
  };
  return expect_true(boxes.size() == 3 && is(boxes[0], 10, 20, 40, 60, 0.9F, 1) &&
                         is(boxes[1], 0, 300, 95, 480, 0.5F, 2) &&
                         is(boxes[2], 600, 400, 640, 480, 0.25F, 79),
                     "a BBOX payload gives exactly its boxes, clamped to the 640x480 frame");
}

bool test_malformed_bbox_payloads_throw() {
  const pcie::RawBox box{10, 20, 30, 40, 0.9F, 1};
  bool ok =
      expect_true(parse_error(bbox_payload(2, {box}), 50) == "BBOX count exceeds payload capacity",
                  "a count above the payload's capacity throws");
  ok &= expect_true(parse_error(bbox_payload(3, {box, box, box}), 2) ==
                        "BBOX count exceeds inference.max_detections",
                    "a count above inference.max_detections throws");
  ok &= expect_true(parse_error({0x01, 0x00, 0x00}, 50) ==
                        "BBOX payload is smaller than its count header",
                    "a payload shorter than its count header throws");
  return ok;
}

// One byte holding `marker`, with GstSimaMeta stream-id `stream_id` when it is set.
GstBuffer* result_buffer(std::uint8_t marker, const GValue* stream_id) {
  GstBuffer* buffer = gst_buffer_new_allocate(nullptr, 1, nullptr);
  gst_buffer_fill(buffer, 0, &marker, 1);
  if (stream_id) {
    GstCustomMeta* meta = gst_buffer_add_custom_meta(buffer, "GstSimaMeta");
    gst_structure_set_value(gst_custom_meta_get_structure(meta), "stream-id", stream_id);
  }
  return buffer;
}

// The marker byte of the next result on `sink`, if one arrives within a timeout.
std::optional<std::uint8_t> pulled_marker(GstElement* pipeline, const char* sink,
                                          GstClockTime timeout) {
  GstElement* element = gst_bin_get_by_name(GST_BIN(pipeline), sink);
  GstSample* sample = gst_app_sink_try_pull_sample(GST_APP_SINK(element), timeout);
  gst_object_unref(element);
  if (!sample) {
    return std::nullopt;
  }
  std::uint8_t marker = 0;
  gst_buffer_extract(gst_sample_get_buffer(sample), 0, &marker, 1);
  gst_sample_unref(sample);
  return marker;
}

bool test_result_sink_links_each_stream_to_its_own_pcie_pad() {
  const pcie::PcieResultSink result_sink(2, 3);
  bool ok = expect_true(
      result_sink.backend_fragment(4) ==
          "neatappstreamdemux name=n4_pcie_result_demux"
          " n4_pcie_result_demux.src_0 ! queue name=n4_pcie_result_queue_0 max-size-buffers=1"
          " max-size-bytes=0 max-size-time=0 ! neatpciesink name=n4_pcie_result_sink queue=3"
          " n4_pcie_result_demux.src_1 ! queue name=n4_pcie_result_queue_1 max-size-buffers=1"
          " max-size-bytes=0 max-size-time=0 ! n4_pcie_result_sink.sink_1",
      "the first stream creates the PCIe sink on its queue and the second links to sink_1");
  ok &=
      expect_true(result_sink.element_names(4) ==
                      std::vector<std::string>{"n4_pcie_result_demux", "n4_pcie_result_sink",
                                               "n4_pcie_result_queue_0", "n4_pcie_result_queue_1"},
                  "the element names are the demux, the sink, and one queue per stream");
  return ok;
}

// Routes the card's results to each stream's PCIe pad by the GstSimaMeta stream-id.
bool test_result_demux_routes_each_stream_to_its_own_pad() {
  const pcie::PcieResultSink result_sink(2, 0);
  if (!gst_meta_get_info("GstSimaMeta")) {
    static const gchar* tags[] = {nullptr};
    gst_meta_register_custom("GstSimaMeta", tags, nullptr, nullptr, nullptr);
  }
  GError* error = nullptr;
  GstElement* pipeline =
      gst_parse_launch("appsrc name=results caps=application/x-test ! neatappstreamdemux name=demux"
                       " demux.src_0 ! appsink name=stream0 sync=false async=false"
                       " demux.src_1 ! appsink name=stream1 sync=false async=false",
                       &error);
  if (!expect_true(pipeline && !error, "a pipeline with the result demux builds")) {
    g_clear_error(&error);
    return false;
  }
  gst_element_set_state(pipeline, GST_STATE_PLAYING);
  GstElement* results = gst_bin_get_by_name(GST_BIN(pipeline), "results");

  GValue stream_one = G_VALUE_INIT;
  g_value_init(&stream_one, G_TYPE_UINT);
  g_value_set_uint(&stream_one, 1);
  gst_app_src_push_buffer(GST_APP_SRC(results), result_buffer(11, &stream_one));
  bool ok = expect_true(pulled_marker(pipeline, "stream1", GST_SECOND) == 11 &&
                            !pulled_marker(pipeline, "stream0", 100 * GST_MSECOND),
                        "a result with stream-id 1 arrives on src_1 only");

  GValue stream_zero = G_VALUE_INIT;
  g_value_init(&stream_zero, G_TYPE_STRING);
  g_value_set_string(&stream_zero, "0");
  gst_app_src_push_buffer(GST_APP_SRC(results), result_buffer(10, &stream_zero));
  ok &= expect_true(pulled_marker(pipeline, "stream0", GST_SECOND) == 10 &&
                        !pulled_marker(pipeline, "stream1", 100 * GST_MSECOND),
                    "a result with stream-id \"0\" arrives on src_0 only");
  g_value_unset(&stream_one);
  g_value_unset(&stream_zero);

  gst_app_src_push_buffer(GST_APP_SRC(results), result_buffer(12, nullptr));
  GstBus* bus = gst_element_get_bus(pipeline);
  GstMessage* message = gst_bus_timed_pop_filtered(bus, GST_SECOND, GST_MESSAGE_ERROR);
  ok &= expect_true(message && g_strcmp0(GST_OBJECT_NAME(GST_MESSAGE_SRC(message)), "demux") == 0,
                    "a result without a stream-id posts an error from the demux");
  if (message) {
    gst_message_unref(message);
  }
  gst_object_unref(bus);
  gst_object_unref(results);
  gst_element_set_state(pipeline, GST_STATE_NULL);
  gst_object_unref(pipeline);
  return ok;
}

bool test_result_dispatcher_handles_items_in_order() {
  std::vector<int> handled;
  pcie::ResultDispatcher<int> dispatcher(8, [&](int item) { handled.push_back(item); }, [](int) {});
  for (int item = 0; item < 5; ++item) {
    dispatcher.enqueue(item);
  }
  dispatcher.stop();
  return expect_true(handled == std::vector<int>{0, 1, 2, 3, 4},
                     "the handler receives the enqueued items in order");
}

// The handler holds item 1 until `release`, so the items after it wait in the queue.
bool test_result_dispatcher_drops_the_oldest_item_when_full() {
  std::promise<void> started;
  std::promise<void> release;
  std::vector<int> handled;
  std::vector<int> dropped;
  pcie::ResultDispatcher<int> dispatcher(
      2,
      [&](int item) {
        if (item == 1) {
          started.set_value();
          release.get_future().wait();
        }
        handled.push_back(item);
      },
      [&](int item) { dropped.push_back(item); });
  dispatcher.enqueue(1);
  started.get_future().wait();
  bool ok = expect_true(dispatcher.enqueue(2) && dispatcher.enqueue(3) && dropped.empty(),
                        "items within the capacity drop none");
  ok &= expect_true(dispatcher.enqueue(4) && dispatcher.enqueue(5) &&
                        dropped == std::vector<int>{2, 3},
                    "an item beyond the capacity passes the oldest queued item to discard");
  release.set_value();
  dispatcher.stop();
  ok &= expect_true(handled == std::vector<int>{1, 4, 5}, "the dropped items are never handled");
  return ok;
}

bool test_result_dispatcher_stop_handles_queued_items_and_refuses_new_ones() {
  std::promise<void> started;
  std::promise<void> release;
  std::vector<int> handled;
  pcie::ResultDispatcher<int> dispatcher(
      8,
      [&](int item) {
        if (item == 1) {
          started.set_value();
          release.get_future().wait();
        }
        handled.push_back(item);
      },
      [](int) {});
  dispatcher.enqueue(1);
  started.get_future().wait();
  dispatcher.enqueue(2);
  dispatcher.enqueue(3);
  // stop() begins while item 1 is held, so items 2 and 3 are still queued.
  std::thread releaser([&] {
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    release.set_value();
  });
  dispatcher.stop();
  releaser.join();
  bool ok = expect_true(handled == std::vector<int>{1, 2, 3},
                        "stop handles the items already queued before it returns");
  ok &= expect_true(!dispatcher.enqueue(4) && handled.size() == 3,
                    "an item enqueued after stop is refused");
  return ok;
}

bool test_udp_sender_delivers_the_exact_payload() {
  const int receiver = ::socket(AF_INET, SOCK_DGRAM, 0);
  sockaddr_in address{};
  address.sin_family = AF_INET;
  address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  socklen_t address_length = sizeof(address);
  const timeval timeout{1, 0};
  ::setsockopt(receiver, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
  if (!expect_true(
          ::bind(receiver, reinterpret_cast<sockaddr*>(&address), sizeof(address)) == 0 &&
              ::getsockname(receiver, reinterpret_cast<sockaddr*>(&address), &address_length) == 0,
          "a receiver binds a free port on 127.0.0.1")) {
    ::close(receiver);
    return false;
  }

  const std::string payload = R"({"stream_index":3,"data":{"objects":[]}})";
  const pcie::UdpSender sender("127.0.0.1", ntohs(address.sin_port));
  bool ok = expect_true(sender.send(payload), "send reports the whole payload sent");
  std::string received(1024, '\0');
  const ssize_t size = ::recv(receiver, received.data(), received.size(), 0);
  received.resize(size > 0 ? static_cast<std::size_t>(size) : 0);
  ok &= expect_true(received == payload, "the receiver gets exactly the payload");
  ::close(receiver);
  return ok;
}

} // namespace

int main() {
  bool ok = true;
  ok &= test_shipped_profiles_load_with_usable_values();
  ok &= test_steady_progress_never_trips();
  ok &= test_idle_then_admit_does_not_instantly_trip();
  ok &= test_freeze_with_outstanding_work_trips();
  ok &= test_each_stream_has_its_own_deadline();
  ok &= test_expired_work_does_not_poison_idle_or_restart();
  ok &= test_continued_input_detects_freeze_after_contexts_expire();
  ok &= test_frame_tracker_returns_an_admitted_frame_once();
  ok &= test_frame_tracker_misses_a_result_with_another_identifier();
  ok &= test_frame_tracker_expires_frames_older_than_the_timeout();
  ok &= test_frame_tracker_drops_the_oldest_frame_beyond_its_capacity();
  ok &= test_bbox_payload_gives_its_boxes_clamped_to_the_frame();
  ok &= test_malformed_bbox_payloads_throw();
  ok &= test_result_sink_links_each_stream_to_its_own_pcie_pad();
  ok &= test_result_demux_routes_each_stream_to_its_own_pad();
  ok &= test_result_dispatcher_handles_items_in_order();
  ok &= test_result_dispatcher_drops_the_oldest_item_when_full();
  ok &= test_result_dispatcher_stop_handles_queued_items_and_refuses_new_ones();
  ok &= test_udp_sender_delivers_the_exact_payload();
  return ok ? 0 : 1;
}
