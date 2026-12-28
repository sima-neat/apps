# Measurement

Measure each KPI of a running application on the DevKit, and find what limits it.

A plan review reads only [Where each KPI is counted](#where-each-kpi-is-counted). Every later
section is for an application that runs, and its details stay out of a review's answer.

From the Palette SDK, deploy, run, and stop the application on the DevKit as the
`sima-build-app` skill's `build-and-run.md` reference says ("From the Palette SDK to
the DevKit"). That skill's `choose-topology.md` reference ("Python spellings") converts the C++
names used here.

**Contents**

- [Where each KPI is counted](#where-each-kpi-is-counted)
- [DevKit conditions](#devkit-conditions)
- [Frame rate](#frame-rate)
- [Find the limit](#find-the-limit)
- [Latency](#latency)
- [Power](#power)
- [Accuracy](#accuracy)
- [Compare model builds](#compare-model-builds)
- [Model::benchmark](#modelbenchmark)

## Where each KPI is counted

Count each KPI where the customer observes it, per stream and in total, over one window after
the warm-up. Include every expected stream, even one that delivers nothing, and compare each
stream with its own target. An average can hide a silent stream.

- **Inference rate:** the results pulled from the `Run`, by `sample.stream_id`.
- **Delivery rate:** the unique frames at the receiver. A send count does not prove delivery,
  because `datagrams_sent` in `MetadataSender`'s `stats()` counts the datagrams that the
  sending kernel accepted, even when no receiver listens.
- **A display KPI is counted at the viewer.** Its pass threshold applies to the distinct
  frames displayed with their own overlay, per channel, over the same window. No count of
  pulled results, sent datagrams, or viewer callbacks replaces that count, and an approximate
  count does not pass an exact threshold. Take it from a viewer trace, or from a test clip
  with a visible frame number and an overlay that shows the same number. Check gaps and
  freezes separately. A hidden or embedded browser tab runs its frame callbacks below the
  stream's rate, so a trace taken there under-counts. Then report the decoded and presented
  frames with Insight's ingest pairing, and name the per-frame display count as unverified.
- **Application latency:** from graph entry to the application's `pull()`, as
  [Latency](#latency) says. It excludes capture before the graph and display after the pull.
- **Camera to display:** the same frame matched at capture and at presentation. Use
  synchronized clocks, or film a running timer and compare it with the same timer on the live
  display. Filming takes a person at the camera and the screen. Frame spacing and stage timings
  cannot establish this delay. If either endpoint is missing, report the measured interval and
  its endpoints. Insight's API reports neither interval below, and its viewer measures them in the
  browser:
  - How late the metadata arrives after its frame: the `Late metadata` row of the viewer's side
    panel, for a selected channel that has a tile on screen. It gives the share of late
    metadata and how long after its frame it arrives.
  - How long H.264 or H.265 video waits in the browser's buffer: the `Sync buffer` row of the
    side panel is the buffer's length, 300 ms by default. A script in the page reads the
    delay itself from the video's WebRTC `inbound-rtp` statistics, as `jitterBufferDelay`
    divided by `jitterBufferEmittedCount`, in seconds.
- **Power and accuracy:** the SoM power as an average over the window, and the plan's metric
  on labeled inputs through the application's route.

## DevKit conditions

Only a measurement on the DevKit needs these. Check them before the baseline:

- **A free DevKit.** No other Neat application runs, because two runs share the MLA and both
  read low, and the SoM power counts every process. Look in `ps -ef` and `docker ps`.
  `grep -l libsima_neat /proc/[0-9]*/maps 2>/dev/null` names each of your own processes that
  has Core loaded.
- **The MLA clock and the SoM.** Read the clock with
  `cat /sys/class/devfreq/5000000.mla/cur_freq` and the SoM from `MemTotal` in
  `/proc/meminfo`, because throughput depends on both.
- **The window.** Measure after a warm-up, over a fixed window. Without a project rule,
  discard the first 10 seconds and measure the next 60 seconds. For a delay KPI, read the
  delay from the first result too, because a backlog from start-up shows only there.
- **Like with like.** Compare runs only with the same inputs, warm-up, window, MLA clock, and
  SoM. Record them and the Core version with each result.

## Frame rate

- **A run that keeps up with its source shows no spare capacity.** A source that sends fewer
  frames per second than the required rate caps the result, so check the source rate first.
  To find capacity, feed more than the application can process and count what arrives. The
  same URL repeated does not prove capacity for that many distinct streams, so state which one
  you measured.
- `Run::start_measurement()` returns a `MeasureScope` for one window of the application's own
  loop. Core only validates and reports the deprecated
  `MeasureOptions` fields `duration_ms`, `warmup_ms` and `timeout_ms`. Push the
  warm-up frames before you start the scope, and call `stop()` yourself when the window ends.
  Its `MeasureReport` gives `throughput_batches_per_s` and the counters of pushed, pulled, and
  dropped samples.

## Find the limit

- **Model or application:** first rule out a source or receiver that caps the rate.
  - Run [Model::benchmark](#modelbenchmark) (`model.benchmark(...)` in Python) with the
    application's `Model::Options` and real `inputs`, such as decoded stream frames. Read
    `BenchmarkReport::fps`. A model near capacity can limit the application. When the model has
    spare capacity, time decoding, copies, queues, CPU work and the senders.
    [Remove copies](tuning.md#remove-copies) covers copies and
    [Queues, buffers, and placement](tuning.md#queues-buffers-and-placement) covers queues.
  - When the model itself is slower than expected, [compare builds](#compare-model-builds)
    before changing the application.
- **Where each stage runs:** `Model::execution_plan(...)` takes the same arguments as
  `build(...)` and builds on the device. Its `to_json()` lists each node with its kernel, the
  resolved Preproc and SimaBoxDecode settings, and the tensors between nodes. It names the
  processor each node runs on: `A65` for the CPU, `EV74` for the DSP, or `MLA`. Look for work
  on the CPU that the DSP could do and for conversions to CPU memory between stages.
- **CPU work on every frame:** read per-thread CPU use with `top -H`. For Python, see
  [CPU threads in Python](tuning.md#cpu-threads-in-python).

## Latency

- **The application's latency:** `MeasureReport::end_to_end` runs from graph entry to your
  `pull()`, so it includes the time frames wait in queues. It times only frames that the
  application pushes into an `Input` node. Read `avg_ms` and `p99_ms`. For a single `add()`
  chain with unnamed endpoints, it times from the pipeline's input to its output, without the
  `Run`'s input and output queues.
- **A source inside the graph,** such as RTSP or a camera: `end_to_end` stays empty, even
  with `MeasureOptions::include_message_latency`.
- **`frame_gap` is empty for most graphs.** Only a single `add()` chain whose `Input` and
  `Output` have no names records output gaps. A named `Input` or `Output`, as the examples use,
  or any `connect()` graph records none. Time the results in the application instead.
- **Delays inside the graph:** these figures are per node and per edge. Do not add them up
  into an end-to-end latency, because Core marks them non-additive.
  - `node_metrics[].latency`, the time spent in each node that Core measured. Few nodes may
    carry samples.
  - `MeasureOptions::include_edge_latency = true`, which fills `edge_latency` with the time
    frames wait between nodes.
  - The interval between results of each stream, timed in the application, which shows the
    pacing only.
- **Per-frame latency without queueing:** push one frame and pull its result before you push
  the next. With many frames pushed ahead, `end_to_end` grows with the queue, not the model.
- **The model's latency:** [Model::benchmark](#modelbenchmark) reports `latency_ms` and its
  percentiles from a pass that sends one input and waits for its result before the next. They
  leave out video decoding, output, and the application's own work.

## Power

- Start a `TelemetryMonitor` when the window starts and stop it when the window ends. Its
  summary holds the SoM power that Sentinel estimates.
- Sentinel takes a sample about every 2 seconds and does not count samples taken before
  `start()`. Make the window several samples long. Quote a value only when `status` is `ok`
  and the metric reports samples.
- One reading per sample misses short spikes. Use the values as an average over a long
  window, not as a peak.
- `TelemetryMonitor` replaces the deprecated `PowerMonitor` and `RunOptions::power_monitor`,
  as the builder's Core API page `core-api/outputs/measuring.md` says under "Pitfalls".

## Accuracy

- Run the application's route on labeled inputs and score the metric the plan names. The
  inputs can be the customer's own recordings, or the dataset that the
  `sima-build-app` skill's `scripts/model_numbers.py` names.
- Compare the result with the Model Browser's accuracy only on the same dataset. Use the
  settings that the builder's `choose-model.md` reference lists under "Match the measured
  route".
- Check a speed change on a recorded file or one repeated source, so every run sees the same
  frames. Compare the boxes per frame and their
  labels with the baseline, and look at the overlays in Insight on every stream.

## Compare model builds

When a model looks slow, do these in order before you blame its compilation:

1. Check the [DevKit conditions](#devkit-conditions).
2. Match the [Model Browser](https://developer.sima.ai/models/) entry by model, variant,
   precision, and workload. A published rate from another precision, image size, or decoder is
   context only. Record what differs.
3. Benchmark the supplied archive and a known-good build on the same DevKit, with the same
   real frames, preprocessing, decoding, runtime, and benchmark settings. Record the archive
   hashes. Alternate the two builds for at least three runs each, and report the spread. If
   the gap is within the run-to-run variation, repeat before you draw a conclusion.

- **Only the supplied archive is slow.** Compare precision, compiler settings, graph changes
  and the execution plans, and check where each stage runs. A different precision alone can
  explain a gap. Confirm the cause before recommending recompilation.
- **Both are slow.** Recheck the clock, competing work, input and runtime against the
  published workload. Report any mismatch that remains.
- **Neither is slow.** Measure the full application. When throughput meets the goal but
  latency grows, check queue depth, batching and waits.
- **Accuracy falls.** Compare labeled predictions on the same inputs. Check preprocessing and
  decoding before investigating quantization and calibration.

With no comparable build, report the measured rate and leave the cause open. When even the
published rate falls short, quantify the gap. Ask the customer before changing the model,
number of boards or target.

## Model::benchmark

`Model::benchmark(BenchmarkOptions)` measures the model's route alone, not the application.
Do not quote its `fps` as the throughput of the finished application.

- Keep `min_duration_ms` at its default, 10 s, or raise it when you need power. With
  `min_duration_ms = 0`, the pass can end before Sentinel takes a sample, and power is then `0`.
- When the route resizes images, set `original_width` and `original_height` to the camera's
  size, so that the resize cost is in the numbers. When `inputs` holds such an image, leave
  them unset or equal to the image's size. Set both or neither.
- Pass real frames in `inputs` when the model's cost depends on the data. A detector's
  decoding, for example, grows with the number of objects.
- A route that takes NV12 has no synthetic input. `Model::benchmark` then throws `planar image
  input specs are not supported by the synthetic benchmark`, so pass an NV12 tensor in `inputs`.
  In Python, a tensor from `Tensor.from_numpy(..., image_format=NV12)` has no Y and UV planes,
  and `Model::benchmark` then fails with `map_nv12_read: missing Y/UV planes`. Build the planes
  yourself, with the code that the builder's Core API page `core-api/run/tensors.md` gives
  under "Pitfalls" ("`Tensor.from_numpy` sets no NV12 planes").
- `report.save(path)` writes the whole report, as JSON for a `.json` path.
