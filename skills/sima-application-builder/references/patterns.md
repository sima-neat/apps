# Patterns

Complete code patterns that span several Core APIs, and the application-config rule.

[Python spellings](choose-topology.md#python-spellings) converts the C++ names used here.

**Contents**

- [A shared detector for many streams](#a-shared-detector-for-many-streams)
- [Two models with host work between them](#two-models-with-host-work-between-them)
- [A YUYV webcam to a model and to Insight](#a-yuyv-webcam-to-a-model-and-to-insight)
- [Application config](#application-config)

## A shared detector for many streams

All streams share one model inside one parent graph with one `Run`. The
`high-density-multi-stream-object-detector` example in the installed examples wires it like
this (Python, and `main.cpp` makes the same calls):

```python
# The shared detector: three graphs, joined with connect.
frames = pyneat.Graph()
frames.add(pyneat.nodes.input("detector_frame", model.input_appsrc_options(False)))
results = pyneat.Graph()
depth = run_options.queue_depth
output = pyneat.OutputOptions() if depth == -1 else pyneat.OutputOptions.every_frame(depth)
results.add(pyneat.nodes.output("detections", output))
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
    # Insight video: a plain link to the sender.
    graph.connect(rtsp, pyneat.groups.video_sender(video_options(index)))
run = graph.build(run_options)
```

- Each decoder subgraph ends at `Output("detector_frame")`, the name of the detector's `Input`.
- The decoder subgraph ends with `nodes::CapsRaw("NV12", width, height, fps)` before its
  `Output`, which fixes the format handed to the model. Take the caps from the stream, or
  require streams at exactly the configured size and whole-number rate, as
  [Decode and caps](core-api/inputs/decode-and-caps.md#pitfalls) says.
- `model.input_appsrc_options(False)` has `block` set, so frames wait at the model's input and
  the dropping happens on the links. `max_bytes` bounds the bytes queued there.
  [Input](core-api/inputs/input-node.md#options) defines both.
- `detector_link(index)` returns a `pyneat.GraphLinkOptions` with
  `policy = pyneat.GraphLinkPolicy.RealtimeLatestByStream`, `stream_id = f"stream{index}"`,
  `max_inflight_per_stream`, and `max_inflight_total`.
  [GraphLinkOptions](core-api/graph/links.md#options) defines them.
- **Route each result by its stream.** The pulled `Sample` carries the `stream_id`, so one pull
  loop on `detections` routes each result to its stream. With one source, the sample can carry
  the decoder name instead, so route every result to the sole output. With several sources,
  look the `stream_id` up in the channel map and report an unknown ID. A skipped result does
  not show in a clean exit.
- `run_options` is a `pyneat.RunOptions` with `preset = pyneat.RunPreset.Realtime`,
  `queue_depth`, and `output_memory = pyneat.OutputMemory.ZeroCopy`.
- The sender's link stays plain, as [GraphLinkOptions](core-api/graph/links.md#pitfalls) says.

The 30-stream profile sets `inference.queue_depth` to `-1` so [Realtime](core-api/run/run.md)
selects a run depth of 2. The [detections output](core-api/outputs/output-node.md) keeps
its default limit of four results. Passing `-1` to `every_frame()` would remove that limit.
The other profiles use a positive value for both limits.

| Streams and rate | `max_inflight_per_stream` | `max_inflight_total` | Run `queue_depth` | Output `max_buffers` | `internal_queue_depth` | Decoder `num_buffers` |
|---|---|---|---|---|---|---|
| 20 at 30 FPS | 1 | 8 | 16 | 16 | 2 | 8 |
| 30 at 20 FPS | 4 | 30 | -1 (Realtime selects 2) | 4 | 2 | 16 |
| 60 at 10 FPS | 1 | 8 | 1 | 1 | 2 | 4 |

Start with the closest profile and measure what your DevKit can sustain. Use
`sima-application-optimizer` to tune one setting at a time.

## Two models with host work between them

The `rfdetr-detection-segmentation` example in the installed examples shows the pattern.

1. The first model runs in the `Graph` and ends at `Output("backbone")`. The second runs as a
   `Model::Runner`, built with a seed of zero tensors shaped by `input_specs()` and with
   `RunOptions::output_memory = OutputMemory::Owned`.
2. Set `OutputOptions::placement = OutputPlacement::DSP` (Python
   `pyneat.OutputPlacement.DSP`) on the first model's `Output` when the application pushes
   the pulled tensors into a separately built graph or `Model::Runner` whose input stage runs
   on the DSP, which `AUTO` picks whenever the DSP can run it. Core plans each graph on its
   own, so it cannot see that consumer. [Output](core-api/outputs/output-node.md#options)
   gives the errors without the placement and the cases that cannot take it. For a first model
   built with `Model::build`, set `RouteOptions::output.placement` (Python
   `pyneat.ModelRouteOptions().output.placement`).
   - Core 0.6.2 has no `OutputPlacement`, as
     [Check the installed version](../SKILL.md#check-the-installed-version) says. There,
     inspect the consumer's input requirements and test the handoff on the DevKit before you
     choose a design.
3. Leave the first `Run`'s `RunOptions::output_memory` at the default `Auto`. The second
   runner keeps `Owned`.
4. A feeder thread pulls each first-model result from the `Run`, computes on the host, and
   pushes a new `Sample` of kind `TensorSet` to the runner. In Python, `ModelRunner.push`
   takes a list: write `runner.push([sample])`, because a bare `Tensor` or `Sample` raises
   `TypeError`. Copy the frame identity from the
   pulled `Sample` to the pushed one: `frame_id`, `stream_id`, `stream_label`, `input_seq`,
   `orig_input_seq`, `pts_ns`, `dts_ns`, `duration_ns`, and `attributes`.
5. A forwarded sample keeps its loan on the first model's buffer until the second model
   consumes it. [Sample](core-api/run/samples.md#pitfalls) says when the first `Run`'s
   `pull()` then waits.
6. The main thread pulls the runner's results. To stop, set the stop flag, call the runner's
   `close_input()` to release a push that is waiting, join the feeder, then close the runner
   and the `Run`.

## A YUYV webcam to a model and to Insight

Uncompressed YUYV frames need no decoder. The camera graph feeds one branch for the model and
one for Insight, as the `single-stream-object-detector` example in the installed examples
does. [Cameras](core-api/inputs/cameras.md#pitfalls) names the Core that YUYV capture needs.

1. Set `UsbCameraInputOptions::format` to `UsbCameraFormat::YUYV`. Call
   `usb_camera_info(options)` once and pass the result to `UsbCameraInput`.
2. **The model branch:** set
   `preprocess.color_convert.input_format = PreprocessColorFormat::YUYV`. The frames carry no
   color matrix or range, and `Model::Options` has no field for them. So build the model
   route from `nodes::Preproc(PreprocOptions(model))` with `input_color` set to the info's
   `color`, then `model.inference()` and `model.postprocess()`.
   [Model::RouteOptions](core-api/model/routes.md#yuyv-input-nodespreproc-with-input_color)
   shows the code and what `Preproc` rejects on YUYV.
3. **The Insight branch:** put a `ColorConvert` to `ImageFormat::NV12` with
   `ImageSurfaceLayout::EncoderNv12`, and `color` and `input_colorimetry` from the info, in
   one `Graph` with a `FromRaw` sender.
   [ColorConvert](core-api/inputs/color-convert.md#minimal-example) shows the code.
4. Set that sender's `SimaEncodeOptions::input_policy` to
   `EncoderInputPolicy::RequireDirect`. That sender takes only H.264, an even width and
   height, and a camera frame rate equal to the integer `fps`. Other input fails at build.

## Application config

Write a Python application's config in JSON and read it with the standard library. The
DevKit's `~/pyneat` has no PyYAML, so `import yaml` fails there on the first run.

Some application configs ship placeholder values, such as `model.path: <model-path>`. Have the
config reader stop when the application reads a value that is still a placeholder, with one
error that lists every placeholder and the file. Core otherwise reports an unset `model.path`
as a bad model archive, and its hint points at the export. A placeholder is lowercase letters,
digits, or hyphens in angle brackets, also inside a longer value. Check values, not comments,
and only the keys the application reads.
