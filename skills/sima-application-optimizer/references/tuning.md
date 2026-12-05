# Tuning

Each item names what to change and what it affects. The installed headers define every option
and its default, so read the header before setting one. Core's
`docs/develop-apps/development-workflow/graph.mdx` and `pipeline.mdx` explain them. The
`sima-application-builder` skill's graph topologies reference shows how the graphs named here
are built and gives the high-density example's starting values.

## Latency or throughput

The latest-only controls in the builder's graph topologies reference ("Keep every frame or the
newest") lower latency by dropping stale frames. None of them raises the model's throughput.
Use them for live input to a model, and keep every-frame paths where every frame must be
processed, such as the link to a `VideoSender`.

## Packets arrive but video pauses

Compare RTP sequence numbers before and after the receiver's jitter buffer. A gap at both the
video and metadata outputs does not by itself locate a network gap. With
`RtspEncodedInputOptions::drop_on_latency = true`, the jitter buffer drops old RTP packets
when it fills, even over TCP. Losing part of an H.264 frame can make the depacketizer wait for
another keyframe. The jitter buffer's `num-lost` and `num-late` statistics can both stay at
zero during these queue drops. For TCP sources, also inspect retransmissions, reordering,
and the receiving NIC's FIFO counters. TCP can recover missing segments and deliver them
late, so an intact RTP sequence does not establish a clean transport path.

An instrumented Python graph on a 16 GiB Modalix DevKit, with the MLA at 1 GHz and GStreamer
1.26.2, repeated one 720p, 30000/1001 H.264 URL across 20 streams. After 100 metadata frames
per stream, a 30 s window received 542.35 detections per second. No RTP sequence numbers were
missing at the jitter-buffer inputs, but 249 packets were dropped inside them. The receiver
logged `Queue full, dropping old packet`, and one stream's depacketizer paused for 2.11 s.
The receiver used `latency_ms = 100` and `drop_on_latency = true`.

If a burst of received packets spans more media time than `latency_ms`, check the publisher's
pacing before changing the receiver. Compare RTP timestamps with arrival times at the
publisher, the server output, and the receiver. Spare CPU and network bandwidth do not ensure
steady frame delivery. Record how long a looping publisher has been running, because a fresh
process can hide a pacing fault that appears later.

When the source keeps sending but this queue drops packets, compare with
`drop_on_latency = false` at the same latency and buffer mode. Keep the warm-up, measurement
window, model, and clocks the same. Check the packet sequence as well as throughput. Apply a
latest-frame policy after decoding when the model should skip stale frames. Disabling the
packet drop can retain more buffered data, so measure latency too.

Use detailed packet and GStreamer traces to locate a stall, then repeat the throughput test
without those collectors. Their CPU and I/O work can change queue pressure. Keep traced and
untraced results separate when deciding whether a throughput floor holds.

## Remove copies

- Feed decoder or camera output to the model as NV12 frames with the model's NV12
  preprocessing, as the builder's model reference ("Construct and configure") sets it up. That
  moves color conversion and resizing from the CPU to the EV74. A gray-input model is the
  exception that reference names.
- Send video to Insight with `VideoSenderOptions::Passthrough(codec)` from the encoded stream,
  which skips decoding and re-encoding for the display path. The builder's application output
  reference owns the sender's link.
- When an application converts NV12 on the host, draws an overlay, and re-encodes for Insight,
  NV12 preprocessing and passthrough cut its CPU time from 146 s to 44 s: a Python application
  on a DevKit, MLA 1 GHz, per 1080 frames of a 720x720, 30 fps H.264 stream.
- Connect an encoded source to its decoder with a plain `connect`, so Neat runs the source and
  decoder as one pipeline. A `graphs::Branch`, a decoder fed through `nodes::Input`, or a
  realtime link between source and decoder splits them into separate pipelines with a hand-off
  between them.
- `RunOptions::output_memory = OutputMemory::Owned` copies every result. The builder's graph
  topologies reference ("Output memory") says when a result needs it, and its model reference
  ("Read outputs") says how to read a result once.
- A `cv::Mat` or NumPy input is copied into device memory when pushed. Create the tensor in the
  `TensorMemory` its first stage runs on: `EV74` for a model with preprocessing, `MLA` for
  direct model input, `CPU` for CPU work.

## Send every frame to the VideoSender

Connect the sender with a plain `connect`, as the builder's application output reference says.
An A/B run on 30 Nov 2026 measured this on a Modalix DevKit. The DevKit had an 8 GiB
single-DRAM SoM, Neat Core 0.6.2, and the MLA at 1 GHz. The application took N RTSP H.264
streams at 720p30 over TCP, each decoded into one shared model, with the sender fused. It sent
its video and metadata to a receiver on the DevKit. Each link, language, and stream count ran
three times for 100 s, in C++ and in Python. A message counted as unpaired when its timestamp
matched no RTP frame of its stream within 1 ms.

| Streams | Link to the sender | Unpaired metadata per run | Worst stream | Detections per second, all streams |
|---|---|---|---|---|
| 12 | `RealtimeLatestByStream` | 0.33 to 0.87% | 4.60% | 359 to 360 |
| 12 | plain `connect` | 0% | 0% | 359 to 360 |
| 20 | `RealtimeLatestByStream` | 2.09 to 2.95% | 8.59% | 508 to 519 |
| 20 | plain `connect` | 0% | 0% | 508 to 515 |

- With 12 streams, every stream received 29.0 to 30.2 frames per second, and the model kept
  up.
- With 20 streams, the network delivered 24.7 to 30.1 frames per second per stream. The median
  stream received 29.2 to 29.9 frames per second and got 25.2 to 26.0 detections per second.
  So the model limited detections, with either link.
- With 20 streams, 6 to 11 of the 20 streams had a metadata gap over 1 s in each run, with
  either link. The longest gap in C++ was 3.23 s with the plain link and 2.22 s with the
  realtime link. In Python it was 2.20 s and 2.34 s. The gaps came from the input network: the
  receiver saw no RTP loss, and each stream's longest video gap matched its longest metadata
  gap within 0.1 s.
- With 12 streams, 0 or 1 of the 12 streams had a gap over 1 s in each run, with either link.
  The longest gap in C++ was 1.06 s with the plain link and 1.21 s with the realtime link. In
  Python it was 1.04 s and 1.19 s.
- With `RealtimeLatestByStream`, the fused queue before the sender holds one frame and drops the
  older one for a newer one. With a plain `connect`, it holds one frame and waits.
- With 2 RTSP H.264 streams, each decoded into one shared OBB model with the sender fused, both
  links paired every message.
- A sender in its own segment, a `FromRaw` sender, and a slow network to Insight were not
  measured.

## Resize a full frame without antialiasing

An antialiased resize costs much more on a large frame. On a DevKit, ResNet-50 fed 1920 × 1080
NV12 camera frames with `resize.interpolation = BilinearAntialiased` returned about one result
every 0.6 s; without it, the route kept up with the 30 fps camera. When the source is much larger than the model input, leave
`interpolation` unset, or downscale the frames before the model.

## Keep metadata small

A `send_metadata` call costs more the larger the message: on a DevKit about 9 ms for 37 KB and
3 ms for 10 KB. For many points per frame, send only the fields Insight draws, in whole pixels.

## Share the model across streams

These `GraphLinkOptions` on each stream's `RealtimeLatestByStream` link control how streams
share one model:

- `max_inflight_per_stream`: frames of one stream the model holds at once. `-1` uses Core's
  default of 4. Lower it to share the model more evenly and keep each stream fresh. The
  high-density example uses `1` for 20 and 60 streams. When each stream's decoder feeds its
  own model graph, the cap did not bound that model's frames on Neat Core 0.6.2: the link
  registered no frame credit, and a second consumer of the decoder output released each credit
  when it pulled the frame. Bound those frames with `SimaDecodeOptions::num_buffers`. A model
  that several streams share was not measured this way, so the caps here still apply to it.
- `max_inflight_total`: frames of all streams the model holds at once. `-1` uses
  `min(max_inflight_per_stream * stream_count, 8)`. Raise it above 8 when
  `max_inflight_per_stream * stream_count` exceeds 8 and the per-stream rate stays below target
  while the model has spare throughput. A measurement decides: on Neat Core 0.6.2, four and eight
  streams of one 720p H.264 URL at 30000/1001 sharing `yolo26m` w8a8 kept the source rate with
  the total unset, and `4 × streams` changed nothing. The high-density example sets it for its
  30-stream profile, `30` with `max_inflight_per_stream = 4`, so one frame interval of all 30
  streams can be admitted at once.
- `queue_depth` on the link is reserved. A latest-by-stream link always keeps one pending frame
  per stream.

## Several runs on one host thread

When one host thread pulls from several runs in turn, such as one run per camera, pull each with
a timeout of 0 and wait on one run only after a round that found no new sample. A timeout on
every pull waits once for each run that has no new sample, so the waits add up across runs and
can hold every run below its source's frame rate.

Build independent runs on separate threads, since each `build` waits for its own pipeline to
start. On a Modalix DevKit, four RTSP camera runs took 1.2 to 2.2 s each to build one after
another, and about 2 s together on four threads.

## Queues, buffers, and placement

Change these only after a measurement points at them, one at a time:

| Option | What it controls |
|---|---|
| `OutputOptions::EveryFrame(n)`, `max_buffers` | Results waiting on a named `Output` for the application to pull |
| `RunOptions::queue_depth` | The run's input and internal queues. A named `Output` uses its own `max_buffers` instead. The high-density example keeps it equal to its `EveryFrame(n)`. A graph with no named `Input` or `Output` can leave it unset: on a Modalix PCIe Card, a graph from `PCIeSrc` back to the PCIe host ran 20 and 60 streams at the same rate with 4 and 16 |
| `GraphOptions::advanced_execution.internal_queue_depth` | A positive value adds bounded queues before the CVU, MLA, and decode stages, so model stages overlap. Unset, live fan-in keeps one chain with no stage queues, and on a linear graph the queues Neat inserts hold 5 frames. On live fan-in at 1, the MLA stage takes one frame at a time, so the model runs at most one frame per MLA stage time, host work and device time together. Use 2 when the streams' total frame rate is close to that limit: on a Modalix DevKit, YOLO26n's MLA stage took about 1.66 ms per frame, so 20 streams of 720p30 lost frames at 1 and kept up at 2 |
| `nodes::Queue` with `QueueOptions::max_buffers` and `overflow_policy` | Frames waiting before the stage that follows the queue |
| `InputOptions::max_bytes` on the shared model's `Input` | Bytes queued at the model's input |
| `SimaDecodeOptions::num_buffers`, `input_buffers` | Decoded frames and encoded input buffers each decoder keeps. The high-density example uses `input_buffers = 2` |
| `SimaDecodeOptions::decoder_tuning`, `memory_opt` | Decoder profile and its lower-memory path. The high-density example uses `throughput-low-latency` with `memory_opt = true` |
| `Model::Options::processcvu.pre_run_target`, `post_run_target` | Where the model's pre and post stages run: `AUTO`, `EV74`, or `A65`. Box decoding always runs on the A65 |
| `RunOptions::startup_preflight` | Whether a build with a first input pushes and pulls it once at startup |

`RtspDecodedInputOptions` carries the same decoder controls as `num_buffers`,
`decoder_input_buffers`, and `decoder_tuning`.

## CPU threads in Python

When per-thread CPU use shows OpenCV or BLAS worker threads competing with the pipeline, set
`OPENBLAS_NUM_THREADS=1` before `import cv2` and call `cv2.setNumThreads(1)`.
