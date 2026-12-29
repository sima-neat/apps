# Tuning

Make one change that addresses the limit the measurement found.

Read an option's default in its installed header before you set it. The
`sima-build-app` skill's `choose-topology.md` reference shows how these graphs are
built, and its `patterns.md` reference gives the high-density example's starting values. Its
`choose-topology.md` reference ("Python spellings") converts the C++ names used here.

**Contents**

- [Latency or throughput](#latency-or-throughput)
- [Remove copies](#remove-copies)
- [Resize a full frame without antialiasing](#resize-a-full-frame-without-antialiasing)
- [Keep metadata small](#keep-metadata-small)
- [Share the model across streams](#share-the-model-across-streams)
- [Several runs on one host thread](#several-runs-on-one-host-thread)
- [Pace GenAI generation against inference](#pace-genai-generation-against-inference)
- [Queues, buffers, and placement](#queues-buffers-and-placement)
- [CPU threads in Python](#cpu-threads-in-python)
- [Keypoint score threshold](#keypoint-score-threshold)
- [Draw many lines](#draw-many-lines)

## Latency or throughput

For lower latency on live input to a model, use a latest-only control from the builder's
`choose-topology.md` reference ("Keep every frame or the newest"). None raises the model's throughput.

## Remove copies

- Feed decoder or camera output to the model as NV12 frames with the model's NV12
  preprocessing, as the builder's `choose-topology.md` reference ("Feed the model") sets it up.
  That moves color conversion and resizing from the CPU to the DSP (EV74). A gray-input model
  is the exception that reference names.
- Send video to Insight with `VideoSenderOptions::Passthrough(codec)` from the encoded stream,
  which skips decoding and re-encoding for the display path. See the builder's `output.md`
  reference ("Video to Insight") for the sender's link.
- Connect an encoded source to its decoder with a plain `connect`, so Neat runs the source and
  decoder as one pipeline. A `graphs::Branch`, a decoder fed through `nodes::Input`, or a
  realtime link between source and decoder splits them into separate pipelines with a hand-off
  between them.
- For the copy cost of `RunOptions::output_memory = OutputMemory::Owned`, see the builder's
  `choose-topology.md` reference ("Drive the run"). For one read per result, see the builder's
  Core API page `core-api/run/tensors.md` ("Reading and writing" and "Pitfalls").
- A `cv::Mat` or NumPy input is copied into device memory when pushed. Create the tensor in the
  `TensorMemory` its first stage runs on. Keep the default placement, `TensorMemory::DSP`, for a
  model with preprocessing, `MLA` for direct model input, `CPU` for CPU work.
- A model call converts every output, also one the application never reads. When a BF16 model
  has a large output you do not need, and the package only slices and casts after the MLA, end
  the route there with `inference_terminal.mla_only = true` and convert only the outputs you
  read, as the builder's Core API page `core-api/model/model.md` ("Options") describes. On a
  DevKit with the MLA at 1 GHz, a pose model whose 256 × 256 mask nobody read took 5.2 ms
  instead of 6.9 ms per Python call, reading its other outputs included. In C++, `map_read()`
  reads single values in place. Python's `to_numpy()` converts the whole output.
- `EV74`, `A65`, `CVU`, `APU`, and `cvu()` are deprecated aliases. Use `DSP`, `CPU`, and
  `dsp()`.

## Resize a full frame without antialiasing

An antialiased resize costs much more on a large frame. On a DevKit, 1920 × 1080 NV12 camera
frames with `resize.interpolation = BilinearAntialiased` returned about one result every
0.6 s, and the route kept up with the 30 fps camera without it. When the source is much larger
than the model input, leave `interpolation` unset, or downscale the frames before the model.

## Keep metadata small

A `send_metadata` call costs more the larger the message: on a DevKit about 9 ms for 37 KB and
3 ms for 10 KB. For many points per frame, send only the fields Insight draws, in whole pixels.

## Share the model across streams

These `GraphLinkOptions` on each stream's `RealtimeLatestByStream` link control how streams
share one model:

- `max_inflight_per_stream`: frames of one stream the model holds at once. The field's
  default, `-1`, resolves to 4. Lower it to share the model more evenly and keep each stream
  fresh. When each stream's decoder feeds its own model graph, the cap did not bound that
  model's frames on a DevKit with a Neat Core 0.7 pre-release. Bound those frames with
  `SimaDecodeOptions::num_buffers`. The caps here still apply to a model that streams share.
- `max_inflight_total`: frames of all streams the model holds at once. The field's default,
  `-1`, resolves to the sum of the streams' per-stream caps, with an upper bound of 8. The
  bound is not the default: six streams with a per-stream cap of 1 resolve to 6, and two
  streams with the default cap of 4 resolve to 8. Raise it above 8 only when the sum of the
  per-stream caps exceeds 8 and a measurement shows the per-stream rate below target while the
  model has spare throughput.

## Several runs on one host thread

When one host thread polls several runs, pull each with a timeout of 0. Wait on one run only
after a round without a new sample. Otherwise the waits add up across idle runs and can slow every
run below its source rate.

Build independent runs on separate threads, since each `build` waits for its own pipeline to
start.

## Pace GenAI generation against inference

Generation and inference share the MLA even across processes, so generation reduces inference
throughput. Limit outstanding requests. Count running requests as well as queued ones, or the
worker can exceed the limit by one.

Pace generation by how often the application needs an answer, not by how fast it can ask. The
cost of generation varies from run to run, so measure several windows, and read each window's
lowest second as well as its average, because one request shows as a dip the average hides. On
a DevKit, a detector at 30 results/s on a 30 fps camera fell to 25.1 in one of three 60 s
windows while a VLM in a second process generated without a pause. With one request for each
tracked object, it held 30. With the VLM in the detector's process, at a 1 GHz MLA clock, one
request on a camera delivering 29 frames/s took the detector's results, counted where Insight
receives them, to 20 in the second it ran, against a lowest second of 26 to 27 in the windows
without generation, and cost 0.3 results/s over its 60 s window (28.8 against 29.0 to 29.2).
That is one request in one window, so it sizes one dip, not a rate.

## Queues, buffers, and placement

Change these only after a measurement points at them, one at a time:

| Option | What it controls |
|---|---|
| `OutputOptions::EveryFrame(n)`, `max_buffers` | Results waiting on a named `Output` for the application to pull |
| `RunOptions::queue_depth` | The run's input and internal queues. A named `Output` uses its own `max_buffers` instead. |
| `GraphOptions::advanced_execution.internal_queue_depth` | A positive value adds bounded queues before the pre- and postprocessing (`processcvu`), MLA, and decode stages. Model stages then overlap. Unset, live fan-in keeps one chain with no stage queues, and on a linear graph the queues Neat inserts hold 5 frames. On live fan-in at 1, the MLA stage takes one frame at a time, so the model runs at most one frame per MLA stage time, host work and device time together. When the streams' total frame rate is close to that limit, 1 loses frames and 2 keeps up, which is why the high-density example's profiles use 2 |
| `nodes::Queue` with `QueueOptions::max_buffers` and `overflow_policy` | Frames waiting before the stage that follows the queue |
| `InputOptions::max_bytes` on the shared model's `Input` | Bytes queued at the model's input |
| `SimaDecodeOptions::num_buffers`, `input_buffers` | Decoded frames and encoded input buffers each decoder keeps. The high-density example uses `input_buffers = 2` |
| `SimaDecodeOptions::decoder_tuning`, `memory_opt` | Decoder profile and its lower-memory path. The high-density example uses `throughput-low-latency` with `memory_opt = true`. See the builder's Core API page `core-api/inputs/decode-and-caps.md` ("Pitfalls") for `decoder_tuning` conditions |
| `Model::Options::processcvu.pre_run_target`, `post_run_target` | Where the model's pre and post stages run: `AUTO`, `DSP`, or `CPU`. Box decoding always runs on the CPU |
| `RunOptions::startup_preflight` | Whether a build with a first input pushes and pulls it once at startup |

In the high-density detector, a positive `inference.queue_depth` sets both the run depth and
the named output limit. To measure run depth alone, override `RunOptions.queue_depth` after
reading the config and keep `OutputOptions.max_buffers` fixed. At the same offered frame rate,
compare frame age, output FPS and input drops. Choose the depth with the lowest frame age
that meets the application's throughput and input drop requirements.

`RtspDecodedInputOptions` carries the same decoder controls as `num_buffers`,
`decoder_input_buffers`, and `decoder_tuning`.

A model runner fed from its own thread overlaps its stages when `RunOptions::queue_depth` lets it
hold more than one frame, so preprocessing, inference, and postprocessing do not wait on each
other.

## CPU threads in Python

When per-thread CPU use shows OpenCV or BLAS worker threads competing with the pipeline, set
`OPENBLAS_NUM_THREADS=1` before `import cv2` and call `cv2.setNumThreads(1)`.

## Keypoint score threshold

When a keypoint model such as SuperPoint feeds a matcher that takes a fixed number of keypoints,
and per-stage timing shows the CPU keypoint decode as the slowest stage, raise the score
threshold the decode keeps candidates above. On a DevKit with `superpoint_open`
(`MagicLeapDemoV1`), raising the threshold from 0.0005 to 0.005 lowered extraction from about
19 ms to 13 ms per frame on 1280x720 aerial video (and from about 17 ms to 12 ms on 640x480
indoor video), while returning the same best 512 keypoints whenever both thresholds found 512.
On low-texture frames of the aerial video, 0.005 left fewer than 512 candidates and skipped frames
that 0.0005 kept. Other weights give other scores, so compare the best keypoints and skipped-frame
count at both thresholds on your own frames before you raise it for another model, and skip or
report frames that fall short of the keypoint count the matcher needs.

## Draw many lines

When drawing match lines or other many-part overlays is the slowest stage, group the lines by
color and draw each group in one `cv::polylines` call without anti-aliasing. In the
`superpoint-feature-matcher` example, 320 lines on a 2560x720 frame took about 2.5 ms this way and
17 to 21 ms with one anti-aliased call per line. In Python, set many small marks, such as dots, in
one NumPy assignment: an OpenCV call per mark holds the GIL and slows the other worker threads.
