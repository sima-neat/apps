# GraphLinkOptions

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

Pass `GraphLinkOptions` as the third argument of `connect()` when the link
carries live video to a model and a late frame is worthless, such as the branch
that feeds a model from a camera or a decoder. With the default policy a slow
branch holds back the source, and through the source every other branch.

Keep the default policy on a link that carries encoded H.264 or H.265 video
into a decoder whose frames the application processes. Each encoded frame
depends on the frames before it, so a frame dropped on such a link corrupts the
decoded picture until the next keyframe (a frame that decodes on its own). The
[multi-stream-multi-model](../../../examples/multi-model/multi-stream-multi-model/)
example keeps that link lossless for this reason.

Keep the default policy on every link to a `VideoSender`, whatever feeds it.
Pitfalls says why, and what the plain link costs, which depends on whether Core
fuses the sender into the source pipeline.

Leave the options out when every sample must arrive: offline processing of
files, or the link from a model to its `Output`.

You do not need it when several live sources connect to the same input (live
fan-in). Core then switches those links to `RealtimeLatestByStream` by itself.

## Minimal example

One live source split into a video branch and a model branch. Only the model
branch gets the realtime link.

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

Complete flow, with the realtime link on each stream's decoded frames and a plain link on its encoded video instead of a `Branch`: [high-density-multi-stream-object-detector](../../../examples/object-detection/high-density-multi-stream-object-detector/)

## Options

| Option | C++ | Python | Default | What it does | Why and when to change it |
|---|---|---|---|---|---|
| Policy | `policy` | `policy` | `GraphLinkPolicy::Default` | Chooses how the link behaves when the receiver is slow. See the next table | Set `RealtimeLatestByStream` on live video branches that feed a model. Keep `Default` on the link to a `VideoSender` |
| Stream ID | `stream_id` | `stream_id` | `""` | Stable stream identity stamped on samples before realtime scheduling. Empty derives the identity from the source link. With one source, the pulled sample carries the decoder name instead (see Pitfalls) | Several cameras share a model and you need to tell their results apart, count drops per camera, or keep IDs stable across restarts |
| Inflight per stream | `max_inflight_per_stream` | `max_inflight_per_stream` | `-1` (the framework default, 4) | Maximum decoded frames one stream may have in the graph at once. Applies only to realtime links that carry raw decoder frames. When a decoder feeds its own model graph, the limit may not hold; see Pitfalls | A stream must keep more frames in flight to reach its frame rate, or fewer to leave decoder buffers for others |
| Inflight total | `max_inflight_total` | `max_inflight_total` | `-1` (the per-stream limits added up, at most 8) | Maximum decoded frames all streams together may have in the graph. Applies only to realtime links that carry raw decoder frames | More than two streams share one model: the default total of 8 caps them below their per-stream limits. The pose estimator sets 16 for four streams. The total counts the streams on one link (`src/pipeline/runtime/EdgeRouter.cpp`) |

`GraphLinkOptions` also has `queue_depth`, which is kept so that older code
still compiles. It has no effect, see Pitfalls.

`GraphLinkPolicy`

| Value | C++ | Python | What it does | When to use it |
|---|---|---|---|---|
| Default | `GraphLinkPolicy::Default` | `pyneat.GraphLinkPolicy.Default` | Lossless. A slow receiver makes the sender wait (backpressure) | Offline work where no sample may be lost, links after the model, and every link to a `VideoSender` |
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
  `FromRaw`. Core 0.6.2's `video_sender.md` still sets a realtime link on this
  edge.
- **What a plain link to a `VideoSender` costs depends on fusion.** Core fuses
  the sender behind a `tee` in the source pipeline when an `RtspEncodedInput` or
  `UsbCameraInput` feeds only two graphs. One starts with a `SimaDecode` of the
  same codec, over a plain link. The other holds only an encoded `VideoSender`
  with `async = false` (`src/pipeline/runtime/ExecutionGraphCompiler.cpp`). The
  link after the decoder does not matter. The pipeline the Run prints when it
  starts then holds a `tee` named `neat_encoded_tee_<...>` or
  `n<N>_encoded_tee_<...>` before the sender's payloader. `describe_backend()`
  marks the sender's segment and the source's segment
  `consumed_by_fused_realtime=true`. When the decoder feeds an `Output`, it also
  lists an `EncodedVideoSenderTee` node in the source's segment.
  There the plain link drops no frame, and a slow sender holds back the source
  and its decoder.
  - A `Branch`, a `FromRaw` sender, or a third consumer of the source keeps the
    sender in its own segment. A slow sender there makes Core wait to hand it a
    frame. An RTSP source then drops frames before the split, so the decoder loses
    them too. A wait longer than 5 s stops the Run with `pipeline input
    backpressure timeout`.
  - A `FromRaw` sender on a plain link can hold up to `RunOptions::queue_depth`
    raw frames plus the encoder's own buffers. Give the source pool that headroom
    with `SimaDecodeOptions::num_buffers` or `CameraInputWithCaptureBuffers`. This
    case was not measured.
  - An A/B run on 30 Nov 2026 measured the fused case on a Modalix DevKit with an
    8 GiB single-DRAM SoM, Neat Core 0.6.2, and the MLA at 1 GHz. The
    high-density example received RTSP H.264 streams at 720p30 over TCP and sent
    to a receiver on the DevKit, three 100 s runs per link, language, and stream
    count, in C++ and Python. A message counted as unpaired when its timestamp
    matched no RTP frame of its stream within 1 ms. With 12 streams, which
    arrived at 29.0 to 30.2 frames per second, `RealtimeLatestByStream` to the
    sender left 0.33 to 0.87% of messages per run unpaired, and 4.60% on the
    worst stream. With 20 streams, where the network delivered 24.7 to 30.1
    frames per second per stream, it left 2.09 to 2.95%, and 8.59% on the worst
    stream. With a plain `connect`, none were unpaired, at the same detection
    rate: 359 to 360 per second over 12 streams and 508 to 519 over 20. The
    fused queue before the sender is a one-buffer `leaky=downstream` queue with
    the realtime link, and a one-buffer queue that waits with the plain link.
    With 2 streams, multi-stream-obb-detector paired every message with either
    link. A slow network to Insight was not measured.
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
  `max_inflight_total` together with the stream count.
- **A model fed by one decoder can hold more frames than the limit.** Measured on Neat Core
  0.6.2, with each stream's decoder feeding its own model graph through its own
  `RealtimeLatestByStream` link: with the model as the decoder output's only consumer, the link
  registered no frame credit. With a second consumer, such as a `Latest()` output, that
  consumer's pull released each frame's credit, which sits on the frame's shared storage
  (`src/pipeline/runtime/RunCore.cpp`, `src/pipeline/runtime/EdgeRouter.cpp`). Neither case
  bounded the model's frames, so bound them with `SimaDecodeOptions::num_buffers`. Several
  streams sharing one model was not measured this way.

## Used in

- [single-stream-object-detector](../../../examples/object-detection/single-stream-object-detector/)
- [multi-stream-pose-estimator](../../../examples/pose-estimation/multi-stream-pose-estimator/) (`stream_id`, `max_inflight_per_stream`, `max_inflight_total`)
- [multi-stream-blazepose3d](../../../examples/pose-estimation/multi-stream-blazepose3d/)
- [multi-stream-multi-model](../../../examples/multi-model/multi-stream-multi-model/) (one realtime link into each stream's model)
- [yolo26-tiny-drone-tracker](../../../examples/tracking/yolo26-tiny-drone-tracker/) (`stream_id`, `max_inflight_total`)

## Source

- C++ header: `include/pipeline/GraphOptions.h` (`GraphLinkPolicy`, `GraphLinkOptions`), `include/pipeline/Graph.h` (`Graph::connect`)
- Python binding: `python/src/module.cpp`, `GraphLinkPolicy`, `GraphLinkOptions`, `Graph.connect`
