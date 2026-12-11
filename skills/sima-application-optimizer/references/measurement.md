# Measurement

How to measure each KPI on the DevKit, and how to find what limits the run.

From the Palette SDK, deploy, run, and stop the application on the DevKit as the
`sima-application-builder` skill's validation reference says. Its section is "From the Palette
SDK to the DevKit".

## Compare like with like

- Measure each KPI after a warm-up, over a fixed window. Without a project rule, discard the
  first 10 seconds and measure the next 60 seconds.
- Read the MLA clock with `cat /sys/class/devfreq/5000000.mla/cur_freq` and the SoM from
  `MemTotal` in `/proc/meminfo`, because throughput depends on both.
- Compare runs only with the same inputs, warm-up, window, MLA clock, and SoM.
- Record each result with what it measured: `20 streams, 27.4 FPS per stream, MLA 1 GHz`.
  Add the SoM, the Core version, and the input.

## A free DevKit

Before a measurement, check that no other Neat application runs on the DevKit. Look for one
in `ps -ef` and `docker ps`. A process that has Core loaded lists `libsima_neat` in its
`/proc/<pid>/maps`, so `grep -l libsima_neat /proc/[0-9]*/maps 2>/dev/null` names each one.
That check reads only your own processes without root rights, so `ps -ef` and `docker ps`
cover the rest. Two runs share the MLA, so both read low. The SoM power also counts every
process on the DevKit. Record the result with the baseline.

## Frame rate

- Count inference results per stream and in total where they arrive, after the warm-up, over
  the window. In Python, count each result pulled from the `Run` by its `sample.stream_id` (a
  `collections.Counter`), and divide by the window measured with `time.monotonic()`.
  - A count of the results the application sent overstates the rate when a nonblocking
    `MetadataSender` drops messages.
- A source that sends fewer frames per second than the required rate caps the result. Check
  the source rate first.
- Keeping up with the source is not a capacity measurement. To find capacity, feed more than
  the application can process and count what arrives. The same URL repeated does not prove
  capacity for that many distinct streams, so state which one you measured.
- Divide the measured total rate by the stream count to size the application. Split the
  streams across DevKits when the total is too low.
- `Run::start_measurement()` returns a `MeasureScope` for one window of the application's own
  loop. `MeasureOptions` `duration_ms`, `warmup_ms` and `timeout_ms` are deprecated. Core
  validates them and copies them into the report, and they change nothing else. Push the
  warm-up frames before you start the scope, and call `stop()` yourself when the window ends. Its `MeasureReport` gives
  `throughput_batches_per_s` and the counters of pushed, pulled, and dropped samples.

## Find the limit

- **Model or application:** run `Model::benchmark(BenchmarkOptions)` (`model.benchmark(...)` in
  Python) with the application's `Model::Options` and real `inputs`, such as decoded frames
  from the stream. Read `BenchmarkReport::fps`, and set it up as
  [Model::benchmark](#modelbenchmark) says.
  - When the application's total rate is close to that `fps`, the model is the limit.
  - When the total is well below it, the application is the limit: decoding, copies, queues,
    CPU work, or the senders.
- **Where each stage runs:** `Model::execution_plan(...)` takes the same arguments as
  `build(...)` and builds on the device. Its `to_json()` lists each node with its kernel, the
  resolved Preproc and SimaBoxDecode settings, and the tensors between nodes. It names the
  processor each node runs on: `A65` for the CPU, `EV74` for the DSP, or `MLA`. Look for work
  on the CPU that the DSP could do and for conversions to CPU memory between stages. Core's
  `docs/develop-apps/advanced-concepts/data-model-contracts/memory_model.md` describes where
  buffers live between stages.
- **CPU work on every frame:** read per-thread CPU use with `top -H`.

## Latency

- **The application's latency:** `MeasureReport::end_to_end` runs from graph entry to your
  `pull()`, so it includes the time frames wait in queues. It times only frames that the
  application pushes into an `Input` node. Measured at the application's own
  load, it is the latency the customer sees. Read `avg_ms` and `p99_ms`. For a single `add()`
  chain with unnamed endpoints, it times from the pipeline's input to its output, without the
  `Run`'s input and output queues.
- **A source inside the graph,** such as RTSP or a camera: `end_to_end` stays empty, even
  with `MeasureOptions::include_message_latency`.
- **`frame_gap` is empty for most graphs.** Only a single `add()` chain whose `Input` and
  `Output` have no names records output gaps. A named `Input` or `Output`, as the examples use,
  or any `connect()` graph records none. Time the results in the application instead.
- **Without `end_to_end`,** measure with these instead:
  - `node_metrics[].latency`, the time spent in each node that Core measured. Few nodes may
    carry samples. On Neat Core 0.6.2, with two RTSP streams into yolo26m w8a8, only the
    model's fragment had any.
  - `MeasureOptions::include_edge_latency = true`, which fills `edge_latency` with the time
    frames wait between nodes.
  - These are per-node and per-edge figures. Do not add them up into an end-to-end latency,
    because Core marks them non-additive.
  - The interval between results of each stream, timed in the application. It shows the
    pacing, not the latency.
  - The model alone with `Model::benchmark(...)` on a tensor you build, as
    [Model::benchmark](#modelbenchmark) says.
- **Per-frame latency without queueing:** push one frame and pull its result before you push
  the next. With many frames pushed ahead, `end_to_end` grows with the queue, not with the
  model.
- **The model's latency:** `Model::benchmark(...)` reports `latency_ms` and its percentiles.
  They come from a pass that sends one input and waits for its result before the next. They
  leave out video decoding, output, and the application's own work.

## Power

- Start a `TelemetryMonitor` when the window starts and stop it when the window ends. Its
  summary holds the SoM power that Sentinel estimates.
- Sentinel takes a sample about every 2 seconds and does not count samples taken before
  `start()`. Make the window several samples long. Quote a value only when `status` is `ok`
  and the metric reports samples.
- One reading per sample misses short spikes. Use the values as an average over a long
  window, not as a peak.
- `TelemetryMonitor` replaces the deprecated `PowerMonitor` and `RunOptions::power_monitor`.

## Accuracy

- Run the application's route on labeled inputs and score the metric the plan names. The
  inputs can be the customer's own recordings, or the dataset that the
  `sima-application-builder` skill's `scripts/model_numbers.py` names.
- Compare the result with the Model Browser's accuracy only on the same dataset. Use the
  settings that the builder's model reference lists under "Match the measured route".
- A change kept for speed keeps the output correct too. Check it on a recorded file or one
  repeated source, so every run sees the same frames. Compare the boxes per frame and their
  labels with the baseline, and look at the overlays in Insight on every stream.

## Model::benchmark

`Model::benchmark(BenchmarkOptions)` measures the model's route alone, not the application.
Do not quote its `fps` as the throughput of the finished application.

- Keep `min_duration_ms` at its default, 10 s, or raise it when you need power. With
  `min_duration_ms = 0`, the pass can end before Sentinel takes a sample, and power is then
  `0`.
- When the route resizes images, set `original_width` and `original_height` to the camera's
  size, so that the resize cost is in the numbers. When `inputs` holds such an image, leave
  them unset or equal to the image's size. Set both or neither.
- Pass real frames in `inputs` when the model's cost depends on the data. A detector's
  decoding, for example, grows with the number of objects.
- A route that takes NV12 has no synthetic input. `Model::benchmark` then throws `planar image
  input specs are not supported by the synthetic benchmark`, so pass an NV12 tensor in `inputs`.
  In Python, a tensor from `Tensor.from_numpy(..., image_format=NV12)` has no Y and UV planes,
  and `Model::benchmark` then fails with `map_nv12_read: missing Y/UV planes`. Build the planes
  yourself, in the layout Core uses. The Y plane has `h` rows, and the interleaved UV plane
  after it has `h / 2` rows, each `w` bytes.

  ```python
  buf = np.empty((h * 3 // 2, w), np.uint8)  # fill: Y rows, then UV rows
  tensor = pyneat.Tensor.from_numpy(buf)  # copied into DSP memory
  image = pyneat.ImageSpec()
  image.format = pyneat.PixelFormat.NV12
  semantic = tensor.semantic
  semantic.image = image
  tensor.semantic = semantic
  y, uv = pyneat.Plane(), pyneat.Plane()
  y.role, y.shape, y.strides_bytes, y.byte_offset = pyneat.PlaneRole.Y, [h, w], [w, 1], 0
  uv.role, uv.shape, uv.strides_bytes = pyneat.PlaneRole.UV, [h // 2, w], [w, 1]
  uv.byte_offset = w * h
  tensor.shape, tensor.planes = [h, w], [y, uv]
  options = pyneat.BenchmarkOptions()
  options.inputs = [tensor]
  report = model.benchmark(options)
  ```
- `report.save(path)` writes the whole report, as JSON for a `.json` path.
