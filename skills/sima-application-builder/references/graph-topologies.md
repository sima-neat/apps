# Graph Topologies

The installed headers under `nodes/`, `nodes/groups/`, and `pipeline/` define every node and
option and show each default. Set only the options whose default does not fit. Core's
`docs/develop-apps/development-workflow/graph.mdx` and `pipeline.mdx` explain them.

- [Python spellings](api-surface-map.md#python-spellings) converts the C++ names used here.
- A value quoted from an example, such as `latency_ms = 100`, is that example's setting for
  its workload. Keep the default until a measurement on the DevKit justifies another value.

**Contents**

- [Pick the input](#pick-the-input)
- [Probe each live feed](#probe-each-live-feed)
- [RTSP and decoder options](#rtsp-and-decoder-options)
- [Build the graph](#build-the-graph)
- [Keep every frame or the newest](#keep-every-frame-or-the-newest)
- [Combine inputs with models](#combine-inputs-with-models)
- [Many streams, one model](#many-streams-one-model)
- [Drive the run](#drive-the-run)

## Pick the input

| The frames come from | Start the graph with |
|---|---|
| The application, which pushes images or tensors | `nodes::Input("name", options)` |
| A live RTSP stream that Neat decodes | `nodes::groups::RtspDecodedInput` |
| A live RTSP stream that is also forwarded still encoded | `nodes::groups::RtspEncodedInput`, then `nodes::SimaDecode` |
| A video file | `nodes::groups::VideoInputGroup` |
| Still images | `nodes::groups::ImageInputGroup` or `nodes::StillImageInput` |
| An HTTP MJPEG camera | `nodes::groups::HttpMjpegDecodedInput` |
| A MIPI camera on the board | `nodes::CameraInput` ([cameras](cameras.md)) |
| A USB webcam | `nodes::UsbCameraInput` ([cameras](cameras.md)) |
| Streams the PC sends to a Modalix PCIe Card | `nodes::PCIeSrc`, one decoder graph per output `src_N` |

## Probe each live feed

Read each feed's codec, size, and rate before you fix its settings. A Modalix DevKit ships no
`ffprobe`, so run this where FFmpeg is installed and the feed is reachable:

```bash
ffprobe -v error -select_streams v:0 \
  -show_entries stream=codec_name,width,height,avg_frame_rate,has_b_frames \
  -of default=noprint_wrappers=1 <rtsp-url>
```

- **Two rates.** The source rate is what the feed sends. The required result rate is what the
  customer needs at the receiver. `source_fps`, `SimaDecodeOptions::dec_fps`, and the `CapsRaw`
  rate describe the video format. None of them lowers the inference rate.
- **Leave an announced rate open.** Those three rates are whole numbers. Leave them unset for a
  feed that announces its rate, because a declared rate that differs from the stream's can
  stop startup. A probed 30 for a 30000/1001 stream failed caps negotiation on a DevKit, with
  `source_fps` on H.265 and with `dec_fps` on H.264. On a Modalix PCIe Card it stopped with
  `not-negotiated` behind `CapsRaw`. `CapsRaw` leaves the rate open for `0` as for `-1`.
- **Fewer results than frames.** If the customer accepts skipped frames, skip them after the
  decoder on the model branch. See
  [Keep every frame or the newest](#keep-every-frame-or-the-newest).
- **Estimate the decode load.** Every stream is decoded at its source rate, so a lower result
  rate after the decoder does not lower that load. Sum width times height times frames per
  second over all streams. One 1080p30 stream is about 62 million pixels per second. Compare
  the sum with the decoder rate on the [hardware page](https://developer.sima.ai/hardware),
  which lists the H.264/H.265 decoder at 4Kp60, about 498 million pixels per second. That page
  states no capacity for several streams. So report the ratio, such as "about 6 times the
  rated pixel rate", as a planning estimate that the DevKit measurement decides. Never turn it
  into a number of cameras that one DevKit takes.

## RTSP and decoder options

`RtspEncodedInputOptions` (C++ `nodes::groups`, Python `pyneat.RtspEncodedInputOptions`):

- `url` and `codec` (`RtspCodec::H264`, `H265`, or `MJPEG`) for every stream.
- `tcp` (default `true`) and `latency_ms`, the jitter buffer (default `200`).
- `payload_type` filters the RTP packets by payload type. The default, `-1`, accepts only the
  codec's default: 96 for H.264 and H.265, 26 for MJPEG. `0` accepts any type. Set `0` when a
  camera may announce another dynamic type: Core puts the type in the caps before the
  depayloader, so a stream of another type is never linked to it.
- `drop_on_latency` (default `true`) drops late packets. Turn it off only when every frame
  matters more than freshness.
- `buffer_mode = "none"` keeps the RTP timestamps as sent. The RF-DETR example sets it for TCP
  sources, because arrival-time corrections drift during high-rate replay.
- H.264 size and rate: with `auto_caps_from_stream = true` (the default), Neat reads them from
  the stream and uses `fallback_h264_width` and `fallback_h264_height` when the stream lacks
  them. `fallback_h264_fps` has no effect when `source_fps` or `h264_fps` is set. With `false`,
  Neat takes the rate from `source_fps` or `h264_fps`, then `fallback_h264_fps`, and the size
  from `h264_width` and `h264_height`, then the fallback fields. The build fails when the rate
  or a dimension is still missing.
- `source_fps` declares the rate for H.265 and MJPEG too. Set it only when the stream does not
  announce one, as some MJPEG cameras do not.
- `reconnect_interval_sec` is the number of seconds without media before Core retries the
  source. The default, `0`, disables automatic reconnect. `reconnect_attempts` is the number of
  retries per outage: `-1`, the default, is unlimited, and `0` only reports the loss.
  `Run::poll_source_event()` returns the next source transition, or no value when none is
  pending. The `SourceEvent` names the `source` and its `SourceStatus`: `Reconnecting`,
  `Recovered`, or `Disconnected`. Core 0.6.2 has none of these, as
  [Check the installed version](api-surface-map.md#check-the-installed-version) says. There,
  keep the plan's stream-failure behavior, and name any fallback in the plan.

`SimaDecodeOptions` (Python `pyneat.SimaDecodeOptions`) for `nodes::SimaDecode`:

- `type` is a `SimaDecodeType` (`H264`, `H265`, `MJPEG`, `JPEG`), not an `RtspCodec`. The
  default is `H264`, so set it for every other codec.
- `dec_width`, `dec_height`, and `dec_fps` default to the upstream values. Set `dec_width` and
  `dec_height` to the stream's own size. The model's preprocessing resizes later. Leave `dec_fps`
  at its default for a stream that announces its rate, as
  [Probe each live feed](#probe-each-live-feed) says.
- `next_element` names the decoder's downstream consumer: `"DSP"` for the DSP (EV74) or
  `"CPU"`, in upper case. It does not place the
  model's stages, which `execution_plan(...)` shows.
  `decoder_name` names the element and its output buffer. The model's preprocessing reads the
  buffer named by `Model::Options::upstream_name`, `"decoder"` by default.
- `decoder_tuning` selects the decoder profile. For a live stream whose results show on its
  video, set `"throughput-low-latency"` from the start when the probe shows
  `has_b_frames=0`. On a DevKit, one RTSP application's boxes reached Insight 200 ms after
  their frame with the default profile and 35 ms with this one, at the same result rate and
  CPU. The profile turns off picture reordering, so leave `decoder_tuning` unset for a stream
  with B-frames, and state the condition in the application's README.
- `num_buffers`, `input_buffers`, and `memory_opt` trade memory for throughput, as the
  `sima-application-optimizer` skill's tuning reference ("Queues, buffers, and placement")
  says.

The high-density decoder subgraph ends with `nodes::CapsRaw("NV12", width, height, fps)` before
its `Output`, which fixes the format handed to the model. When the caps name a size, each stream
must match it exactly, or the graph stops with `not-negotiated`. A named rate fails the same
way, as [Probe each live feed](#probe-each-live-feed) says. Take the caps from the stream, or
require streams at exactly the configured size and whole-number rate.

## Build the graph

- `add(...)` appends a stage to a linear chain.
- `connect(a, b, link_options)` joins two graphs. Use it to send one producer to several
  consumers, join several producers into one consumer, or join subgraphs built separately.
  A plain `connect(a, b)` drops nothing on that link, except on live fan-in, as
  [Keep every frame or the newest](#keep-every-frame-or-the-newest) says. Stages before and
  after the link can still drop frames.
- `model.graph()` returns the model's route as one stage. Add or connect it. A default
  `nodes::Input` wired straight to one model image input takes that input's image format. Give
  the `Input` explicit options when it feeds several models.
- End every result the application reads with `nodes::Output("name", OutputOptions)`, and pull
  it by that name.
- Name inputs and outputs for what they carry (`detector_frame`, `detections`). The
  `Graph("name")` label is diagnostic only.
- Create a subgraph once in a variable and connect the variable. A builder function called in
  each `connect` creates two copies.
- **A subgraph that starts at `nodes::Input`:** put the `Input` alone in its own graph and
  `connect` that graph to the first stage. Adding the `Input` and the next stage to one graph
  with `add` fails at build with `internal runtime-port edge is missing ports`. For other starting
  nodes, use `add` as in the decoder below.
- For a model with several inputs, name each upstream `Output` after the model input it feeds.
  `model.graph().inputs()` lists those names.

## Keep every frame or the newest

Each of these drops stale frames or results in favor of newer ones:

- `GraphLinkPolicy::RealtimeLatestByStream` on a link (Python
  `pyneat.GraphLinkPolicy.RealtimeLatestByStream`)
- a `nodes::Queue` with `QueueOptions::max_buffers` and `OverflowPolicy::KeepLatest`
- `OutputOptions::Latest()` on an output (Python `pyneat.OutputOptions.latest()`)
- `RunOptions::preset = RunPreset::Realtime`, which sets small queues with `KeepLatest`
  overflow, and which both examples use for live input

Keep plain links and `OutputOptions::EveryFrame(n)` (Python
`pyneat.OutputOptions.every_frame(n)`), which holds up to `n` results, on paths that must
process every frame. That includes every link to a `VideoSender`, as
[Video to Insight](application-output.md#video-to-insight) explains.

Several live streams that join one model are always latest-by-stream, because Core promotes
their plain links. A waiting frame is replaced only when its stream's next frame arrives first.
So a shared model processes every frame only while it keeps pace: leave rate to spare, and
count each stream's results against its source frames.

Keep a plain link on encoded H.264 or H.265 that goes into a decoder whose frames the
application processes. A realtime link drops encoded frames there, and every frame after a
dropped one decodes corrupted until the next keyframe.

`GraphLinkOptions::queue_depth` has no effect: a realtime link keeps one pending sample per
stream. To add buffering, use `OutputOptions` on the `Output`, or a `nodes::Queue` with
`max_buffers`.

## Combine inputs with models

- **One stream, one model:** `RtspEncodedInput → decoder → model.graph() → Output`. To give the
  model the newest frame when inference lags, the RF-DETR example puts a `KeepLatest`
  `nodes::Queue` with `max_buffers = 4` before the model.
- **One stream, model and Insight video:** read the stream once. Connect the
  `RtspEncodedInput` graph to the decoder and to a `VideoSender`, as "Encoded passthrough beside
  inference" in [Video to Insight](application-output.md#video-to-insight) shows.
- **[Many streams, one model](#many-streams-one-model).**
- **Many streams, a different model on each:** build one parent graph and run it with one `Run`.
  For each stream, connect `RtspEncodedInput → SimaDecode → model graph → Output("results_<i>")`
  with a `RealtimeLatestByStream` link from the decoder to the model. Pull every `results_<i>` in
  one loop. A slowed model slows only its own stream, as measured on a DevKit with four
  streams. An oversubscribed MLA was not measured. Bound each model's frames with
  `SimaDecodeOptions::num_buffers`, because the link's in-flight cap does not, as the optimizer
  skill's tuning reference ("Share the model across streams") says.
- **Results joined by frame:** before a `graphs::Combine` with `CombinePolicy::ByFrame` or
  `ByPts`, use plain links. A latest-by-stream link drops frames, and the join then waits for
  frames that never arrive. A latest-by-stream link before the `Branch` that feeds every input
  of the join is safe, because each input then misses the same frames.
- **Two models in sequence:** connect the first model's graph to the second model's graph.
  Check each model's `input_specs()` so the formats match.
- **A second model on crops of the detected objects:** the face recognizer shows the pattern.
  - Branch the decoded frames to the detector and to `graphs::Combine`, which pairs each frame
    with the detector's `Output` by frame ID. A `Branch` output connects straight to the
    `Combine` input of the same name, with no `Output` between them.
  - Pull the pair, crop each object from that frame on the host, and call `Model::run` once per
    crop. Pass a timeout, because the default waits forever.
- **Two models with host work between them:** the RF-DETR example shows the pattern.
  - The first model runs in the `Graph` and ends at `Output("backbone")`. The second runs as a
    `Model::Runner`, built with a seed of zero tensors shaped by `input_specs()` and with
    `RunOptions::output_memory = OutputMemory::Owned`.
  - Core 0.6.2 has no `OutputPlacement`, as
    [Check the installed version](api-surface-map.md#check-the-installed-version) says. There,
    inspect the consumer's input requirements and test the handoff on the DevKit before you
    choose a design.
  - Where it exists, set `OutputOptions::placement = OutputPlacement::DSP` (Python
    `pyneat.OutputPlacement.DSP`) on the first model's `Output` when the application pushes
    the pulled tensors into a separately built graph or `Model::Runner` whose input stage runs
    on the DSP, which `AUTO` picks whenever the DSP can run it. Core plans each graph on its
    own, so it cannot see that consumer. Without the placement, that stage fails with
    `Buffer memory is not accessible to the selected device`. With `DSP`, Core allocates the
    output in DSP-accessible memory, and the pulled tensor passes without a copy. With a CPU
    input stage, a DMA-BUF tensor pushes as it is, and the placement only adds CPU work. A
    tensor in host memory, such as an `Owned` result, fails that push with
    `CPU-backed Tensor pushed into a device-visible DSP/DMS route` unless `dsp()` copies it
    first. For a first model built with `Model::build`, set `RouteOptions::output.placement`
    (Python `pyneat.ModelRouteOptions().output.placement`).
  - Leave the first `Run`'s `RunOptions::output_memory` at the default `Auto`. Its build
    rejects `Owned` with DSP placement. The second runner keeps `Owned`.
  - Two kinds of output cannot take the placement: one with no Core-allocated tensor before
    it, and one whose tensors reuse imported memory, such as pushed input or decoded frames.
    Keep `Auto` there and copy the pulled tensor with `dsp()`.
  - A forwarded sample keeps its loan on the first model's buffer until the second model
    consumes it. When the samples in hand, queued for the second model and in flight in it
    use up the first `Run`'s loans, its `pull()` waits and logs
    `zero-copy output loan credits exhausted` until a loan returns.
  - A feeder thread pulls each first-model result from the `Run`, computes on the host, and
    pushes a new `Sample` of kind `TensorSet` to the runner. Copy the frame identity from the
    pulled `Sample` to the pushed one: `frame_id`, `stream_id`, `stream_label`, `input_seq`,
    `orig_input_seq`, `pts_ns`, `dts_ns`, `duration_ns`, and `attributes`.
  - The main thread pulls the runner's results. To stop, set the stop flag, call the runner's
    `close_input()` to release a push that is waiting, join the feeder, then close the runner
    and the `Run`.

## Many streams, one model

All streams share one model inside one parent graph with one `Run`. Graphs built with separate
`build()` calls cannot share a model. The high-density example wires it like this (Python, and
`main.cpp` makes the same calls):

```python
# The shared detector: three graphs, joined with connect.
frames = pyneat.Graph()
frames.add(pyneat.nodes.input("detector_frame", model.input_appsrc_options(False)))
results = pyneat.Graph()
results.add(pyneat.nodes.output("detections", pyneat.OutputOptions.every_frame(queue_depth)))
model_graph = model.graph()
detector = pyneat.Graph()
detector.connect(frames, model_graph)
detector.connect(model_graph, results)

graph = pyneat.Graph(options=graph_options)  # advanced_execution.internal_queue_depth
for index, url in enumerate(urls):
    rtsp = pyneat.groups.rtsp_encoded_input(rtsp_options(url))
    decoder = pyneat.Graph("decoder")  # built with add
    decoder.add(pyneat.nodes.sima_decode(decode_options))
    decoder.add(pyneat.nodes.caps_raw("NV12", width, height, fps))
    decoder.add(pyneat.nodes.output("detector_frame"))
    graph.connect(rtsp, decoder)
    graph.connect(decoder, detector, detector_link(index))  # the same detector every time
    # Insight video: application-output.md owns these options and this plain link.
    graph.connect(rtsp, pyneat.groups.video_sender(video_options(index)))
run = graph.build(run_options)
```

- Each decoder subgraph ends at `Output("detector_frame")`, the name of the detector's `Input`.
- Every stream sharing the model needs the same frame size. A stream of another size fails
  `build()` with `input spec mismatch for port 'in' (width)`. Read each stream's size before
  building, as the example does with its RTSP probe. Give the streams of another size their own
  model and graph, and state the added model memory in the plan.
- Streams of different frame rates can share the model through their `RealtimeLatestByStream`
  links, and each keeps its own rate when no branch declares one. When a branch declares a rate,
  as `source_fps` (H.265), `dec_fps`, or the `CapsRaw` rate does, every branch needs the same
  one. Another declared rate fails `build()` with `branch output caps differ for framerate`.
- `model.input_appsrc_options(False)` has `block` set, so frames wait at the model's input and
  the dropping happens on the links. `max_bytes` bounds the bytes queued there.
- `detector_link(index)` returns a `pyneat.GraphLinkOptions` with
  `policy = pyneat.GraphLinkPolicy.RealtimeLatestByStream`, `stream_id = f"stream{index}"`,
  `max_inflight_per_stream`, and `max_inflight_total` (see
  [Share the model across streams](../../sima-application-optimizer/references/tuning.md#share-the-model-across-streams)).
- **Route each result by its stream.** The pulled `Sample` carries the `stream_id`, so one pull
  loop on `detections` routes each result to its stream. With one source, the sample can carry
  the decoder name instead, so route every result to the sole output. With several sources,
  look the `stream_id` up in the channel map and report an unknown ID. A skipped result does
  not show in a clean exit.
- `run_options` is a `pyneat.RunOptions` with `preset = pyneat.RunPreset.Realtime`,
  `queue_depth`, and `output_memory = pyneat.OutputMemory.ZeroCopy`.

The high-density example's three profiles set these values, with `OutputOptions::EveryFrame(n)`
on `detections` equal to `RunOptions::queue_depth`. They are that example's starting settings,
not the DevKit's capacity, which only a measurement shows. Start from the closest row.
Sharing one model needs none of them. In an application that already runs, change them one
at a time, each after a measurement points at it.

Changing these values for speed belongs to the `sima-application-optimizer` skill.

| Streams and rate | `max_inflight_per_stream` | `max_inflight_total` | `EveryFrame(n)` and `queue_depth` | `internal_queue_depth` | Decoder `num_buffers` |
|---|---|---|---|---|---|
| 20 at 30 FPS | 1 | 8 | 16 | 2 | 8 |
| 30 at 20 FPS | 4 | 30 | 4 | 2 | 16 |
| 60 at 10 FPS | 1 | 8 | 1 | 2 | 4 |

On a Modalix PCIe Card, when the PC sends the streams and receives the results, start from
`nodes::PCIeSrc` and connect each stream's output to its own decoder graph with
`Graph::connect(source, "src_" + std::to_string(index), decoder)`. Python has no `connect` that
takes an output name, so this graph is C++ only. Do not end it with `nodes::PCIeSink`: the node
has no per-stream inputs, and its `neatpciesink` element takes each stream on its own `sink_N`
pad and refuses a buffer whose `stream-id` differs from the pad's. Route each result by its
`stream-id` to its stream's pad instead, as the PCIe high-density example's `PcieResultSink`
node does. A card that stops returning results does not recover: reboot it before the next
session. With 60 streams a start sometimes fails, with `Ran out of output buffers` in the
card's kernel log, and the next start works.

## Drive the run

1. `graph.build(run_options)` returns a `Run`. A graph that starts at a source group produces
   its own frames, so the application only pulls. A graph that starts at `nodes::Input` waits
   for `push()`. Building it with a first input, `graph.build(first_input, run_options)`, lets
   Neat derive the frame format from real data.
2. Push with `run.push("input name", inputs)`. Unnamed `push` and `pull` work only when the
   graph has one input or one output.
3. Pull in a loop with a short timeout. Both reference examples use 100 ms.
   - C++: `run.pull("name", timeout_ms, sample, &error)` returns a `PullStatus`.
   - Python: `run.pull("name", timeout_ms)` returns `None` on a timeout and on a closed run.
     After `None`, stop when `run.last_error()` is set or `run.running()` is false, and
     otherwise pull again. On a graph with one output, also stop when `run.can_pull()` is
     false: that means the output reached end of stream.

Pushing from one thread and pulling from another is safe. Several threads pushing into the same
`Run` must take turns behind one lock.

Stop and close the run as [Choose the API shape](api-surface-map.md#choose-the-api-shape) says.

### Output memory

Choose `RunOptions::output_memory` by how long the application keeps each result:

- It reads each result and releases it before the next pull: `ZeroCopy`, as both reference
  examples use for their graphs. A held result or open `Mapping` keeps its runtime buffer, so
  holding several stalls the producer. In Python, the loop variable keeps the previous result
  until `pull` returns the next one. When a result carries a camera or decoder frame, delete
  the variable at the end of each iteration, because a frame held across the next `pull` slows
  the source. On a DevKit, a 30 fps camera on a latest-by-stream link returned 20 results/s
  with the sample held and 30 with it deleted.
- It keeps results (frame history, a hand-off to another thread): `Owned`. Each pull copies
  the result into system memory that holds no runtime buffer.

### Decoded frames read on the host

When application code reads a decoded frame on the host (a crop for a VLM, an annotated
snapshot), expect decoder padding. A 1080p NV12 frame has 2048-byte rows, and its UV plane
starts after 1088 rows. Pack it with `tensor.contiguous().copy_payload_bytes()`, or read each
plane at its `byte_offset` and `strides_bytes`. A slice of `copy_payload_bytes()` to
`width * height * 3 / 2` bytes corrupts the image. Test host-side frames at 1080p, because
720p rows are unpadded and only the colors shift there.

In C++, `map_nv12_read()` gives views of the Y and UV planes with no copy, and
`cv::cvtColorTwoPlane` converts from them. Python has no plane view:
`copy_payload_bytes()` copies the frame twice, and the planes are strided views of those bytes.
The Apps examples read them with `nv12_planes` from their shared library.
