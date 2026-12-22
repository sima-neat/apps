# Choose the inputs and the graph

Decide where the frames come from, how they reach the model, and how the application drives
the run. Each choice names the Core API page to open next.

The installed headers under `nodes/`, `nodes/groups/`, and `pipeline/` define every node and
option and show each default. Set only the options whose default does not fit.

- [Python spellings](#python-spellings) converts the C++ names used here.
- A value quoted from an example, such as `latency_ms = 100`, is that example's setting for
  its workload. Keep the default until a measurement on the DevKit justifies another value.

**Contents**

- [Choose the API shape](#choose-the-api-shape)
- [Pick the input](#pick-the-input)
- [Probe each live feed](#probe-each-live-feed)
- [A stream that fails](#a-stream-that-fails)
- [Feed the model](#feed-the-model)
- [Keep every frame or the newest](#keep-every-frame-or-the-newest)
- [Combine inputs with models](#combine-inputs-with-models)
- [Many streams, one model](#many-streams-one-model)
- [Drive the run](#drive-the-run)
- [Connect to ROS 2](#connect-to-ros-2)

## Choose the API shape

Classic models load a compiled model archive (`*_mpk.tar.gz`), not ONNX. GenAI models load a
deployed LLiMa model directory.

| The application | Use | Then open |
|---|---|---|
| Supplies images or tensors and waits for each result | `Model::run(...)` | [Model](core-api/model/model.md#running-run-build-and-the-runner) |
| Supplies inputs and pushes and pulls many of them | `Model::build(...)`, which returns a `Model::Runner` | [Model](core-api/model/model.md#running-run-build-and-the-runner) |
| Lets Neat own a camera, file, or RTSP source, or chains several stages, streams, or models | `Graph`, whose `build(...)` returns a `Run` | [Graph](core-api/graph/graph.md#options), then [Pick the input](#pick-the-input) |
| Runs an LLM, VLM, or Whisper ASR model, or serves one over HTTP | `GenAIModel`, `VisionLanguageModel`, `ASRModel`, or `GenAIServer` | [GenAI](core-api/outputs/genai.md#options) |
| Transcribes speech with an encoder package, such as Parakeet, Nemotron, or Fluid Speech Pro | A `Graph` of `Input`, the encoder `Model`, and `Output`, with features prepared and text decoded on the CPU | [GenAI](genai.md#choose-the-handle) |

C++ includes `<neat.h>`. Python imports `pyneat`, and `pyneat.genai` for GenAI.

In every shape, a long-running application handles `SIGINT`, `SIGTERM`, and `SIGHUP` by
setting a stop flag that every pull loop checks between pulls. It closes every `Run` and
`Model::Runner` on every exit path.

### Python spellings

The references write a name in C++ unless it starts with `pyneat.` or stands in a Python code
block. A name with `::` is C++ and never valid Python. Convert it by these rules, and check
the result as [Check the installed version](../SKILL.md#check-the-installed-version) says:

| C++ | Python |
|---|---|
| A class or enum, `GraphLinkOptions`, `RunPreset` | The same name on the module: `pyneat.GraphLinkOptions`, `pyneat.RunPreset` |
| An enum value, `GraphLinkPolicy::RealtimeLatestByStream` | The same value name after a dot: `pyneat.GraphLinkPolicy.RealtimeLatestByStream` |
| A nested class, `Model::Options`, `Model::RouteOptions`, `Model::Runner` | One joined name: `pyneat.ModelOptions`, `pyneat.ModelRouteOptions`, `pyneat.ModelRunner` |
| A field, `options.max_inflight_per_stream` | The same field name on the object |
| A static factory, `OutputOptions::EveryFrame(n)`, `VideoSenderOptions::Passthrough(codec)` | Snake case: `pyneat.OutputOptions.every_frame(n)`, `pyneat.VideoSenderOptions.passthrough(codec)` |
| A node or group factory, `nodes::Input`, `nodes::SimaDecode`, `nodes::groups::RtspEncodedInput`, `graphs::Combine` | Snake case in a submodule: `pyneat.nodes.input`, `pyneat.nodes.sima_decode`, `pyneat.groups.rtsp_encoded_input`, `pyneat.graphs.combine` |
| A method, `run.close_input()`, `graph.describe_backend()` | The same method name. Where the arguments or the return value differ, the API's Core API page gives both forms under "Language differences" |

- A format field, such as `out_format`, takes a `pyneat.Format` value, such as
  `pyneat.Format.NV12`. A string raises `TypeError`.
- C++ namespaces: a node's factory is in `simaai::neat::nodes`, and its options struct and
  enums are in `simaai::neat`, such as `simaai::neat::SimaDecodeOptions`. A group and its
  options are both in `simaai::neat::nodes::groups`. Read the namespace from the header.

## Pick the input

| The frames come from | Start the graph with | Then open |
|---|---|---|
| The application, which pushes images or tensors | `nodes::Input("name", options)` | [Input](core-api/inputs/input-node.md#options) |
| A live RTSP stream that Neat decodes | `nodes::groups::RtspDecodedInput` | [RTSP inputs](core-api/inputs/rtsp.md#rtspdecodedinputoptions) |
| A live RTSP stream that is also forwarded still encoded | `nodes::groups::RtspEncodedInput`, then `nodes::SimaDecode` | [RTSP inputs](core-api/inputs/rtsp.md#rtspencodedinputoptions), then [Decode and caps](core-api/inputs/decode-and-caps.md#options) |
| A video file | `nodes::groups::VideoInputGroup` | The installed header under `nodes/groups/` |
| Still images | `nodes::groups::ImageInputGroup` or `nodes::StillImageInput` | [Graph](core-api/graph/graph.md#when-to-use-it) |
| An HTTP MJPEG camera | `nodes::groups::HttpMjpegDecodedInput` | [Cameras](core-api/inputs/cameras.md#options) |
| A MIPI camera on the board | `nodes::CameraInput` | [Cameras](core-api/inputs/cameras.md#options) |
| A USB webcam | `nodes::UsbCameraInput` | [Cameras](core-api/inputs/cameras.md#options) |
| Streams the PC sends to a Modalix PCIe Card | `nodes::PCIeSrc`, one decoder graph per output `src_N` | [PCIe](core-api/inputs/pcie.md#minimal-example) |

## Probe each live feed

Read each feed's codec, size, and rate before you fix its settings. A Modalix DevKit ships no
`ffprobe`, so run this where FFmpeg is installed and the feed is reachable:

```bash
ffprobe -v error -select_streams v:0 \
  -show_entries stream=codec_name,width,height,avg_frame_rate,has_b_frames \
  -of default=noprint_wrappers=1 <rtsp-url>
```

A URL with `127.0.0.1` or `localhost` names the machine that runs the application. Probe such
a feed with the DevKit's address in its place, and never report it as down from another
machine's loopback.

- **Two rates.** The source rate is what the feed sends. The required result rate is what the
  customer needs at the receiver. `source_fps`, `SimaDecodeOptions::dec_fps`, and the `CapsRaw`
  rate describe the video format. None of them lowers the inference rate.
- **Leave an announced rate open.** Those three rates are whole numbers. Leave them unset for a
  feed that announces its rate, because a declared rate that differs from the stream's can
  stop startup. The measured cases are in the Pitfalls of
  [RTSP inputs](core-api/inputs/rtsp.md#pitfalls) and
  [Decode and caps](core-api/inputs/decode-and-caps.md#pitfalls).
- **The decoder profile.** For a live stream whose results show on its video, set
  `decoder_tuning` to `"throughput-low-latency"` from the start when the probe shows
  `has_b_frames=0`, as [Decode and caps](core-api/inputs/decode-and-caps.md#pitfalls) says.
  Leave `decoder_tuning` unset for a stream with B-frames, and state the condition in the
  application's README.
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
- **Check a camera first:** on the DevKit, `cam -l` lists the cameras libcamera sees, and
  `sima-cli peripherals describe <camera>` lists a camera's modes. Set `width`, `height`, and
  `framerate_num` to one of them. For a mode above 1920 × 1080, set the model's input limits,
  as [PreprocessOptions](core-api/model/preprocessing.md#pitfalls) says.

## A stream that fails

To retry a lost RTSP stream, set `reconnect_interval_sec` and `reconnect_attempts`, as
[RTSP inputs](core-api/inputs/rtsp.md#options) says. Read each transition with
`Run::poll_source_event()`, as
[Push and pull](core-api/run/push-and-pull.md#port-names-and-readiness) says. Core 0.6.2 has
none of these, as [Check the installed version](../SKILL.md#check-the-installed-version)
says. There, keep the plan's stream-failure behavior, and name any fallback in the plan.

## Feed the model

Choose the model's preprocessing by what the frames are. Then open
[PreprocessOptions](core-api/model/preprocessing.md#options) for the fields.

- **Decoded camera or RTSP frames:** set `preprocess.kind = InputKind::Image`,
  `preprocess.color_convert.input_format = PreprocessColorFormat::NV12`, and the normalization
  `preprocess.preset` the model was trained with. Set no `preprocess.rescale_factor` with a
  preset. Letterbox or stretch NV12 frames, and do not set `ResizeMode::Crop` on them. The
  model's preprocessing then converts each NV12 frame on the DSP (EV74), so the decoder can
  hand it frames at the stream's own size. A USB webcam can deliver NV16 or YUYV instead, as
  [Cameras](core-api/inputs/cameras.md#pitfalls) says.
- **Images the application decodes itself,** such as an OpenCV `cv::Mat` or a NumPy array:
  set `preprocess.kind = InputKind::Image`, `preprocess.color_convert.input_format` to the
  image's pixel order (`BGR` for OpenCV), and the normalization the model was trained with.
  Neat never takes normalization from the model package. Confirm that
  `resolved_preprocess_plan().effective.normalize.enable` is `On`, as
  [PreprocessOptions](core-api/model/preprocessing.md#pitfalls) says. For images of different
  sizes, build the model once: one model takes every size up to its capacity, and each
  rebuild loads the model again.
- **A Python image:** pass a writable HWC array of bytes as an image tensor that names its
  pixel format, as [Tensor](core-api/run/tensors.md#pitfalls) says.
- **A model with one gray input channel** takes no NV12: pull the NV12 frames and run their
  Y plane as `GRAY8` through a `Model::Runner`, as
  [PreprocessOptions](core-api/model/preprocessing.md#pitfalls) says.
- **Frames that pass through `VideoConvert`, or `SimaDecode` with `raw_output = false`:**
  convert on the host and run a `Model::Runner`, as
  [Decode and caps](core-api/inputs/decode-and-caps.md#pitfalls) says.
- **Tensors that already match `input_specs()`:** leave preprocessing unset, as
  [Model](core-api/model/model.md#options) says.
- **A model with several inputs the application fills itself:** one `Input` node takes a
  tensor list with one tensor per model input, in the model's input order, and `Run::run`
  returns the outputs in the model's output order. The list may use at most 16 allocations,
  so give a streaming encoder's state tensors views of one allocation, as
  [Tensor](core-api/run/tensors.md#pitfalls) says.
- **A BF16 model run on the MLA alone:** set `inference_terminal.mla_only = true`, and push
  each input as uint16 BF16 bits with `dtype` `BFloat16` through an `Input` whose
  `payload_type` is `Tensor` and `format` is `BF16`; `to_numpy()` reads a BF16 output as
  float32, as [Model](core-api/model/model.md#options) says.

## Keep every frame or the newest

Each of these drops stale frames or results in favor of newer ones:

- `GraphLinkPolicy::RealtimeLatestByStream` on a link (Python
  `pyneat.GraphLinkPolicy.RealtimeLatestByStream`)
- a `nodes::Queue` with `QueueOptions::max_buffers` and `OverflowPolicy::KeepLatest`
- `OutputOptions::Latest()` on an output (Python `pyneat.OutputOptions.latest()`)
- `RunOptions::preset = RunPreset::Realtime`, which sets small queues with `KeepLatest`
  overflow

Keep plain links and `OutputOptions::EveryFrame(n)` (Python
`pyneat.OutputOptions.every_frame(n)`), which holds up to `n` results, on paths that must
process every frame. That includes every link to a `VideoSender`, and every link that carries
encoded H.264 or H.265 into a decoder whose frames the application processes.
[GraphLinkOptions](core-api/graph/links.md#pitfalls) gives the reason for each.

Several live streams that join one model are always latest-by-stream, because Core promotes
their plain links. A waiting frame is replaced only when its stream's next frame arrives first.
So a shared model processes every frame only while it keeps pace: leave rate to spare, and
count each stream's results against its source frames.

To add buffering, use `OutputOptions` on the `Output`, as
[Output](core-api/outputs/output-node.md#options) says, or a `nodes::Queue` with
`max_buffers`, as [Queue and OverflowPolicy](core-api/graph/queues-and-overflow.md#options)
says.

## Combine inputs with models

- **One stream, one model:** `RtspEncodedInput → decoder → model.graph() → Output`. To give the
  model the newest frame when inference lags, put a `KeepLatest` `nodes::Queue` before the
  model, as [Queue and OverflowPolicy](core-api/graph/queues-and-overflow.md#minimal-example)
  shows.
- **One stream, model and Insight video:** read the stream once. Connect the
  `RtspEncodedInput` graph directly, with plain links, to the decoder and to a `VideoSender`.
  Use no `graphs::Branch` and no dropping link on encoded video. Drop frames only after the
  decoder, never before it. The `single-stream-object-detector` example in the installed
  examples is this shape, through the named pull, the box conversion, and the paired
  metadata, so adapt it and write no pattern of your own.
- **[Many streams, one model](#many-streams-one-model).**
- **Many streams, a different model on each:** build one parent graph and run it with one `Run`.
  For each stream, connect `RtspEncodedInput → SimaDecode → model graph → Output("results_<i>")`
  with a `RealtimeLatestByStream` link from the decoder to the model. Pull every `results_<i>` in
  one loop. A slowed model slows only its own stream, as measured on a DevKit with four
  streams. An oversubscribed MLA was not measured. Bound each model's frames with
  `SimaDecodeOptions::num_buffers`, because the link's in-flight cap does not, as
  [GraphLinkOptions](core-api/graph/links.md#pitfalls) says.
- **Results joined by frame:** before a `graphs::Combine` with `CombinePolicy::ByFrame` or
  `ByPts`, use plain links. A latest-by-stream link is safe only before the `Branch` that
  feeds every input of the join, because each input then misses the same frames.
  [Branch and Combine](core-api/graph/branch-and-combine.md#pitfalls) gives the reason.
- **Two models in sequence:** connect the first model's graph to the second model's graph.
  Check each model's `input_specs()` so the formats match.
- **A second model on crops of the detected objects:**
  - Branch the decoded frames to the detector and to `graphs::Combine`, which pairs each frame
    with the detector's `Output` by frame ID. A `Branch` output connects straight to the
    `Combine` input of the same name, with no `Output` between them.
    [Branch and Combine](core-api/graph/branch-and-combine.md#minimal-example) shows the code.
  - Pull the pair, crop each object from that frame on the host, and call `Model::run` once per
    crop. Pass a timeout, because the default waits forever.
  - Say in the plan what an object shows until the second model answers. When the customer
    gave a fixed list of labels, that is a label from the list, such as the detector's class
    mapped to it.
- **Two models with host work between them:** the first model runs in the `Graph` and the
  second as a `Model::Runner`. The steps are in
  [Two models with host work between them](patterns.md#two-models-with-host-work-between-them).
- **MIPI camera into a model:** make the camera the graph's first node and add the model with
  `Model::RouteOptions`: `include_input = false`, and `upstream_name` set to the camera's
  `buffer_name`. The frames then reach the model without a copy or a CPU conversion. The
  route's own `buffer_name` only names its output, so a named `Output` after it is enough.
  [Model::RouteOptions](core-api/model/routes.md#minimal-example) shows the code.
- **Camera to a model and to Insight:** connect the camera graph to the model and to
  `VideoSender` directly, with no `graphs.branch` or `Input` node between them. Link it into the
  model with `RealtimeLatestByStream`, so the model works on the newest frame, and to the sender
  with a plain link, so the video keeps every frame.
- **Camera to a model, to Insight, and to the application:** use this when the application also
  reads each frame, such as to crop the detected objects. Branch the camera's frames as "A
  second model on crops of the detected objects" above describes. Link the camera into the
  `Branch` with `RealtimeLatestByStream`, and to the sender with a plain link. The model then
  reads the `Input` named after its `Branch` output, so add it with the default route:
  `upstream_name` is only for a model the camera feeds directly. Release each pulled frame
  before the next pull, as [Tensor](core-api/run/tensors.md#pitfalls) says.
- **USB webcam:** choose MJPEG, the default, or YUYV for an uncompressed mode, before you
  commit to a camera mode.
  - MJPEG goes to Insight as RTP/JPEG, which carries at most 2040 pixels per side, in
    multiples of 8. Pick a camera mode within that, or the sender's caps fail to negotiate.
  - YUYV needs no decoder, and Insight receives H.264.
    [A YUYV webcam to a model and to Insight](patterns.md#a-yuyv-webcam-to-a-model-and-to-insight)
    has the steps.
  - [Cameras](core-api/inputs/cameras.md#options) gives the options of each.

## Many streams, one model

All streams share one model inside one parent graph with one `Run`. Graphs built with separate
`build()` calls cannot share a model.
[A shared detector for many streams](patterns.md#a-shared-detector-for-many-streams) holds the
code.

- Every stream sharing the model needs the same frame size, as
  [GraphLinkOptions](core-api/graph/links.md#pitfalls) says. Give the streams of another size
  their own model and graph, and state the added model memory in the plan.
- Streams of different frame rates can share the model, under the condition that
  [GraphLinkOptions](core-api/graph/links.md#when-to-use-it) states.
- On a Modalix PCIe Card, when the PC sends the streams and receives the results, start from
  `nodes::PCIeSrc` and connect each stream's output to its own decoder graph. This graph is C++
  only. Do not end it with `nodes::PCIeSink`. [PCIe](core-api/inputs/pcie.md#pitfalls) gives
  the reasons and what to use instead.

## Drive the run

1. `graph.build(run_options)` returns a `Run`. A graph that starts at a source group produces
   its own frames, so the application only pulls. A graph that starts at `nodes::Input` waits
   for `push()`. Building it with a first input, `graph.build(first_input, run_options)`, lets
   Neat derive the frame format from real data.
2. Push with `run.push("input name", inputs)`. Unnamed `push` and `pull` work only when the
   graph has one input or one output.
3. Pull in a loop with a short timeout, such as 100 ms.
   [Push and pull](core-api/run/push-and-pull.md#language-differences) gives the call and the
   stop conditions in each language.

Stop and close the run as [Choose the API shape](#choose-the-api-shape) says.

**Output memory.** Choose `RunOptions::output_memory` by how long the application keeps each
result. [Tensor](core-api/run/tensors.md#outputmemory-a-runoptions-field) defines the values.

- It reads each result and releases it before the next pull: `ZeroCopy`. A held result or open
  `Mapping` keeps its runtime buffer, so holding several stalls the producer.
- It keeps results (frame history, a hand-off to another thread): `Owned`. Each pull copies
  the result into system memory that holds no runtime buffer.

## Connect to ROS 2

`pyneat` and `rclpy` work in one Python process on a DevKit with SiMa's ROS 2 package, which
`sima-cli neat install ros2@v3.0.0` installs. Source `/usr/local/ros2/setup.bash` first and the
Neat environment second.

- When Neat can open the camera, let Neat read it, and publish only the results. The frames then
  stay in device memory and are never copied into a ROS message. On a DevKit, one node published
  600 results per second from 20 streams of 1280×720 at 30 FPS, the same rate as without ROS.
  With more frames than the model could process, a subscriber on every topic lowered the total by
  about 2%.
- When a ROS driver owns the camera, or several nodes need its images, subscribe to them. ROS
  copies each image for the publisher and again for every subscriber: a 1280×720 BGR image took
  about 13 ms to reach a Python node, and a 1920×1080 image about 22 ms.
- Subscribe to images with best effort and a queue of 1. A best effort subscriber receives from
  every driver, but a reliable one receives nothing from a best effort driver. The queue of 1
  gives a slow model the newest image. Check the rate with `ros2 topic hz`: a DevKit lost at most
  1% of the images, and a host with a small network receive buffer lost 10% to 45%.
- Copy the header of the input image to each result, so a subscriber can match the two. For a
  camera that Neat reads, stamp the result with `node.get_clock().now()`, because Neat's
  timestamps are not ROS time.
- Give each model that reads images from a topic its own node, and run the model inside the
  subscription callback. A node that only pulls from a `Run` and never spins needs
  `start_parameter_services=False`, because its parameter services would never answer.
- When one of the nodes runs a GenAI model, start that node last, as
  [GenAI](core-api/outputs/genai.md#pitfalls) says.

`detection-to-vlm`, `high-density-detector`, and `perception-switchboard` in the installed
examples show these choices.
