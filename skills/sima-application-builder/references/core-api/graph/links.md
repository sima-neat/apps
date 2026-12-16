# GraphLinkOptions

This page describes the newest Neat Core. The installed headers and Python binding decide: check each name as SKILL.md says. Reading order: Pitfalls first, then Options for the options you set.

Contents: [What it is](#what-it-is), [When to use it](#when-to-use-it), [Minimal example](#minimal-example), [Options](#options), [Language differences](#language-differences), [Pitfalls](#pitfalls), [Used in](#used-in), [Source](#source)

## What it is

Every `Graph::connect(from, to)` call creates a link between two graph
fragments. `GraphLinkOptions` sets the link policy, which decides what happens
when the receiving side is slower than the sending side: the sender waits, or
the link keeps only the newest frame and drops the older one.

`GraphLinkPolicy` names the two policies. The other fields name the stream
that travels over the link and limit how many decoded frames it may hold.

`connect(from, to)` between two fragments links an output endpoint of `from` to
an input endpoint of `to`. Endpoints are declared with `nodes::Output("name")`
and `nodes::Input("name")`, or by the outputs of `graphs::Branch`. When `from`
has one output and `to` has one input, they are linked whatever their names are.
Otherwise the output and the input with the same name are linked. When neither
rule finds a pair, `connect()` fails with
`cannot infer endpoints between Graph fragments` and lists the names on both
sides. So a branch with the outputs `video` and `model` connects its `model`
output to a fragment that declares `nodes::Input("model")`.

## When to use it

Pass `GraphLinkOptions` as the third argument of `connect()` when a link
carries live video to a model and a late frame is worthless. An example is the
branch that feeds a model from a camera or a decoder. With the default policy a
slow branch holds back the source, and through the source every other branch.

Keep the default policy on a link that carries encoded H.264 or H.265 video
into a decoder whose frames the application processes. Each encoded frame
depends on the frames before it, so a frame dropped on such a link corrupts the
decoded picture until the next keyframe (a frame that decodes on its own). The
`multi-stream-multi-model` example in the installed examples keeps that link lossless for this reason.

Keep the default policy on every link to a `VideoSender`, whatever feeds it.
Pitfalls says why, and what the plain link costs, which depends on whether Core
fuses the sender into the source pipeline.

Leave the options out when every sample must arrive: offline processing of
files, or the link from a model to its `Output`.

You do not need it when several live sources connect to the same input (live
fan-in). Core then switches those links to `RealtimeLatestByStream` by itself.

Live sources of different frame rates can share one input through their
`RealtimeLatestByStream` links, and each keeps its own rate when no branch
declares one. When a branch declares a rate, as `source_fps` (H.265), `dec_fps`,
or the `CapsRaw` rate does, every branch needs the same one. Another declared
rate fails `build()` with `branch output caps differ for framerate`. Pitfalls
gives a measured case.

## Minimal example

One live source of raw frames, such as a camera, split into a video branch and
a model branch. Only the model branch gets the realtime link. An encoded source
needs no `Branch`: connect it with plain links to its decoder and to the
`VideoSender`, and put the realtime link after the decoder, as the complete
flow below does.

C++

```cpp
simaai::neat::GraphLinkOptions model_link_options;
model_link_options.policy = simaai::neat::GraphLinkPolicy::RealtimeLatestByStream;
runtime.graph.connect(source, branch);
runtime.graph.connect(branch, video_graph);
runtime.graph.connect(branch, model_graph, model_link_options);
runtime.graph.connect(model_graph, detections_graph);
```

Python

```python
model_link_options = pyneat.GraphLinkOptions()
model_link_options.policy = pyneat.GraphLinkPolicy.RealtimeLatestByStream
graph.connect(source, branch)
graph.connect(branch, video_graph)
graph.connect(branch, model_graph, model_link_options)
graph.connect(model_graph, detections_graph)
```

Complete flow, with the realtime link on each stream's decoded frames and a plain link on its encoded video instead of a `Branch`: `high-density-multi-stream-object-detector` in the installed examples

## Options

| Option | C++ | Python | Default | What it does | Why and when to change it |
|---|---|---|---|---|---|
| Policy | `policy` | `policy` | `GraphLinkPolicy::Default` | Chooses how the link behaves when the receiver is slow. See the next table | Set `RealtimeLatestByStream` on live video branches that feed a model. Keep `Default` on the link to a `VideoSender` |
| Stream ID | `stream_id` | `stream_id` | `""` | Stable stream identity stamped on samples before realtime scheduling. Empty derives the identity from the source link. With one source, the pulled sample carries the decoder name instead (see Pitfalls) | Several cameras share a model and you need to tell their results apart, count drops per camera, or keep IDs stable across restarts |
| Inflight per stream | `max_inflight_per_stream` | `max_inflight_per_stream` | `-1` (the framework default, 4) | Maximum decoded frames one stream may have in the graph at once. Applies only to realtime links that carry raw decoder frames. When a decoder feeds its own model graph, the limit may not hold; see Pitfalls | A stream must keep more frames in flight to reach its frame rate, or fewer to leave decoder buffers for others |
| Inflight total | `max_inflight_total` | `max_inflight_total` | `-1` (the per-stream limits added up, at most 8) | Maximum decoded frames all streams together may have in the graph. Applies only to realtime links that carry raw decoder frames | A stream stays below its frame rate while the shared model has spare throughput: the default total of 8 can cap more than two streams below their per-stream limits. Streams that keep up with their source show no need (see Pitfalls). The total counts the streams on one link (`src/pipeline/runtime/EdgeRouter.cpp`) |

`GraphLinkOptions` also has `queue_depth`, which is kept so that older code
still compiles. It has no effect, see Pitfalls.

`GraphLinkPolicy`

| Value | C++ | Python | What it does | When to use it |
|---|---|---|---|---|
| Default | `GraphLinkPolicy::Default` | `pyneat.GraphLinkPolicy.Default` | Lossless. A slow receiver makes the sender wait (backpressure). Stages before and after the link can still drop frames | Offline work where no sample may be lost, links after the model, and every link to a `VideoSender` |
| Realtime latest by stream | `GraphLinkPolicy::RealtimeLatestByStream` | `pyneat.GraphLinkPolicy.RealtimeLatestByStream` | The sender never waits. The link keeps only the newest sample per stream, replaces older ones, and serves ready streams fairly | Live video where a fresh frame matters more than every frame, such as the branch that feeds a model. Not on a link to a `VideoSender`, and not on a link into a decoder whose frames you process |

## Language differences

None. Python has every field and both policy values.

## Pitfalls

- **One source ignores `stream_id`.** With a single source, the pulled `Sample.stream_id` is the
  decoder name, not the link's `stream_id`. An application that parses the ID as a stream index
  fails. Fix: route by position when there is one source.
- **A realtime link to a `VideoSender` loses frames.** `RealtimeLatestByStream`
  keeps one pending frame per stream before the sender and replaces it with each
  newer frame. A burst of frames, such as RTSP over TCP delivers, then loses some
  even when the sender keeps up on average
  ([core#1587](https://github.com/sima-neat/core/issues/1587)). Symptom: tracks
  or boxes are missing from some frames in Insight, with no RTP packet lost. A
  lost encoded frame also breaks the video until the next keyframe. Fix: connect
  the sender with a plain `connect`, whatever feeds it. That is an encoded source
  for `Passthrough`, or raw frames from a camera, a decoder, or a push for
  `FromRaw`. Core's
  `docs/develop-apps/advanced-concepts/application-design/video_sender.md`
  connects the sender with a plain `connect` too. Metadata gaps that match a
  gap in the same stream's video come from the input network, not from this
  link.
  - A Modalix DevKit with Neat Core 0.6.2 ran N RTSP H.264 streams, each
    decoded into one shared model, with the sender fused. With 12 streams, the
    realtime link left 0.33 to 0.87% of metadata messages per run with no frame
    in Insight. With 20 streams, it left 2.09 to 2.95%. The plain link left
    none, at the same detection rate. With 20 streams, the network did not
    deliver every stream at 30 frames per second.
- **What a plain link to a `VideoSender` costs depends on fusion.** Core runs the
  sender inside the source's pipeline (fusion) only when all of these hold
  (`src/pipeline/runtime/ExecutionGraphCompiler.cpp`):
  - `VideoSenderOptions::async` is `false`, its default.
  - The source graph feeds exactly two graphs and no third consumer, through
    the fan-out Core generates for them.
  - One of the two starts with a `SimaDecode` of the source's codec, over a
    link with default options.
  - The other holds only the sender, in 3 nodes or fewer as `describe_backend()`
    lists them. A `Passthrough` sender fits, and a `FromRaw` sender does not.
  - The codec is H.264 or H.265 from an `RtspEncodedInput`, or MJPEG from a
    `UsbCameraInput`. MJPEG fuses only when the board has the `neatjpegudpsink`
    element, which Core's `video_sender.md` describes. RTSP MJPEG never fuses,
    and it still passes through in its own segment.

  The link after the decoder does not matter. What the plain link then costs:
  - A fused sender drops no frame on the plain link, and a slow sender holds
    back the source and its decoder.
  - Any other sender runs in its own segment. When it is slow, Core waits until
    the sender takes the frame or the Run stops, and reports no error. The
    fan-out is serial, so the decoder and the model wait too. Meanwhile the
    source drops frames before the split.
  - An RTSP source hands its frames to the rest of the graph through a queue
    that holds the run's resolved queue depth. When that queue is full, Core
    drops its oldest frame (`src/pipeline/graph/GraphBuildInput.cpp`).
  - A camera source drops frames the same way unless the run's overflow policy
    is `Block`. With `Block`, the camera stalls.
  - [Run](../run/run.md) gives each preset's queue depth and the overflow
    policy `Auto` resolves to, and its Pitfalls say why a `queue_depth` of 4
    counts as unset.
  - To check fusion, call `describe_backend()` on the graph. A fused sender's
    segment shows `consumed_by_fused_realtime=true`.
  - A `FromRaw` sender on a plain link can hold the run's resolved queue depth
    in raw frames, plus the sender pipeline's own buffers. Give the source pool
    that headroom. For a decoder, raise
    `SimaDecodeOptions::num_buffers`. For a camera on a platform whose
    `libcamerasrc` has the `buffer-count` property, use C++
    `CameraInputWithCaptureBuffers` or Python
    `camera_input(..., capture_buffer_count=...)`. Platform 3.0's
    `libcamerasrc` has no such property, so there is no capture-buffer lever
    (see [cameras](../inputs/cameras.md)). There, set a small
    `RunOptions::queue_depth` for a camera-fed `FromRaw` sender. At the
    `Realtime` default, a 1920 × 1080 camera-fed sender kept 30 fps beside a
    model that kept up with the camera. Beside a route whose preprocessing took
    about 0.6 s per frame, behind a `RealtimeLatestByStream` link, the sender's
    video fell to 1.9 fps; the cause was not established. A lagging network was
    not measured.

  Symptom: the model's rate drops when Insight or the network lags. Fix: check
  fusion with `describe_backend()`, and give a `FromRaw` sender headroom.
- **One-to-one links ignore names.** A fragment with one output connects to a
  fragment with one input even when the names differ. Adding a second output
  later turns the same `connect()` into a `cannot infer endpoints` error. Give
  both ends the same name from the start.
- **A realtime link into a decoder corrupts video.** Symptom: smeared or
  blocky frames after every drop, until the next keyframe. Fix: keep the
  default policy on links that carry encoded video into a decoder.
- **`queue_depth` does nothing.** Several examples still set it, but a realtime
  link always keeps one pending sample per stream. Raising it does not add
  buffering. Use [`OutputOptions`](../outputs/output-node.md) on the `Output` or
  `nodes::Queue` for buffering, see [queues and overflow](queues-and-overflow.md).
- **The total limit is lower than it looks.** With the default total of 8, eight
  streams at 4 frames each still share 8 frames in flight. Raise
  `max_inflight_total` when a stream stays below its frame rate while the model
  has spare throughput, and measure the rate again. Measured on Neat Core 0.6.2
  with the total unset: four and eight streams of one 720p H.264 URL at
  30000/1001 sharing `yolo26m` w8a8 each kept the source rate, and a total of
  `4 × streams` changed nothing. Four H.264 streams at 25 and 30 fps sharing
  `yolo26m_pose` w8a8 also kept their source rates with both limits unset, the same
  as with 4 per stream and 16 in total. More streams, a slower model, or a faster
  source were not measured.
- **A model fed by one decoder can hold more frames than the limit.** Measured on a DevKit with
  a Neat Core 0.7 pre-release, with one stream's decoder feeding its own model graph through a
  `RealtimeLatestByStream` link with `max_inflight_per_stream = 1`, and the results pulled every
  0.5 s: with the model as the decoder output's only consumer, the link registered no frame
  credit. With a second consumer, a `Latest()` output, that consumer released each frame's
  credit, which sits on the frame's shared storage, when it pulled the frame or a newer frame
  replaced it (`src/pipeline/runtime/RunCore.cpp`, `src/pipeline/runtime/EdgeRouter.cpp`). The
  model then took consecutive frames while its results waited. Neither case bounded the model's
  frames, so bound them with `SimaDecodeOptions::num_buffers`. Several streams sharing one model
  was not measured this way.
- **Streams that share one input need one frame size.** A stream of another
  size fails `build()` with `input spec mismatch for port 'in' (width)`. Fix:
  read each stream's size before building, and give the streams of another size
  their own model and graph.

## Used in

- `multi-stream-object-detector` in the installed examples (`stream_id`)
- `multi-stream-pose-estimator` in the installed examples (`stream_id`)
- `multi-stream-multi-model` in the installed examples (one realtime link into each stream's model)
- `yolo26-tiny-drone-tracker` in the installed examples (`stream_id`, `max_inflight_total`)

## Source

- C++ header: `include/pipeline/GraphOptions.h` (`GraphLinkPolicy`, `GraphLinkOptions`), `include/pipeline/Graph.h` (`Graph::connect`)
- Python binding: `python/src/module.cpp`, `GraphLinkPolicy`, `GraphLinkOptions`, `Graph.connect`
