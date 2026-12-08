# Measurement

How to measure each KPI on the DevKit. Measure every run with the same inputs, warm-up,
window, MLA clock, and SoM, as steps 1 and 3 of
[Check measurements](../SKILL.md#check-measurements) say. Without a project rule, discard the
first 10 seconds and measure the next 60 seconds.

## A free DevKit

Before a measurement, check that no other Neat application runs on the DevKit. Look for one
in `ps -ef` and `docker ps`. A process that has Core loaded lists `libsima_neat` in its
`/proc/<pid>/maps`. Two runs share the MLA, so both read low. The SoM power also counts every
process on the DevKit. Record the result with the baseline, in the plan's Results or in your
report, as step 1 of [Check measurements](../SKILL.md#check-measurements) says.

## Frame rate

- Count inference results per stream and in total where they arrive, after the warm-up, over
  the window. In Python, count each result pulled from the `Run` by its `sample.stream_id` (a
  `collections.Counter`), and divide by the window measured with `time.monotonic()`.
- `Run::start_measurement()` returns a `MeasureScope` for one window of the application's own
  loop. On Neat Core 0.6.2, `MeasureOptions` `duration_ms`, `warmup_ms` and `timeout_ms` have
  no effect beyond validation. Push the warm-up frames before you start the scope, and call
  `stop()` yourself when the window ends. Its `MeasureReport` gives
  `throughput_batches_per_s` and the counters of pushed, pulled, and dropped samples.

## Latency

- **The application's latency:** `MeasureReport::end_to_end` runs from graph entry to your
  `pull()`, so it includes the time frames wait in queues. Measured at the application's own
  load, it is the latency the customer sees. Read `avg_ms` and `p99_ms`.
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
- Compare the result with the Model Browser's accuracy only when the dataset and the
  preprocessing match. Use a low score threshold and a high `top_k` for that comparison. The
  builder's model reference, "Match the measured route", lists the settings.
- A change kept for speed keeps the output correct too, as step 4 of
  [Check measurements](../SKILL.md#check-measurements) says.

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
- `report.save(path)` writes the whole report, as JSON for a `.json` path.
