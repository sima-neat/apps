---
name: sima-application-optimizer
description: Review a written plan for a Neat application, and measure a running one against its KPIs and make it faster. Use when someone wants a plan, design, or pipeline reviewed before it is built. Use it when they ask why a running application is slow or drops frames. Use it when they want more frames per second, more streams, lower latency, or lower power from a C++ or Python Neat application.
---

# SiMa Application Optimizer

This skill has two uses: review a plan, and check measurements. When the application has a
`neat-plan.md`, which the `sima-application-builder` skill writes, read its KPIs from it.
When a lead agent asked for the review, return your result to it. Without a plan, ask the
customer for the KPIs, or measure the frame rate per stream and in total.

Start from an application that produces correct output. A faster run with wrong boxes,
labels, video, or metadata is a regression. Building or fixing the application belongs to the
`sima-application-builder` skill. Speeding up a model graph itself belongs to the
`sima-model-optimization` skill when it is installed, otherwise to the Model Compiler
documentation.

## Review a plan

Review a plan before any code exists, and again before a change to the topology, the
model, or the KPIs. Check each point, and give each finding with the plan line it concerns
and a fix:

- **The rate fits.** For each model, the required rate is the stream count times each
  stream's frames per second. Compare it with the model's rate, inside the margin the plan
  states. The rate comes from the `sima-application-builder` skill's
  `scripts/model_numbers.py`, or from `Model::benchmark(...)` on the DevKit for a model the
  Model Browser lacks. One model has one set of hardware lanes. More model graphs or more
  processes add queues, not capacity.
  - A model that runs on each detection, such as a classifier after a detector, runs once per
    detection. Its required rate is the detections per frame times the frame rate.
  - An LLM or VLM has no frame rate in the Model Browser. Compare its time to first token and
    decode rate with the KPIs instead.
- **Core does the work.** When a Neat decoder feeds an image model, its frames reach the
  model as NV12 with the model's preprocessing. The exceptions are the ones the builder's
  model reference ("Construct and configure") names, such as a model with one gray input
  channel. No conversion in the application sits between stages. When Core has a
  `BoxDecodeType` for the model's family, the route decodes the boxes.
- **Copies.** Count the frame copies before the model. Remove each one that
  [tuning](references/tuning.md) ("Remove copies") avoids.
- **Streams share models.** Streams that run the same model share it in one graph. The
  builder's graph topologies reference ("Many streams, one model") shows how.
- **Costs are stated.** Each choice that drops frames, adds latency, or makes the pipeline
  harder to change is in the plan's Costs.

Done when every point is checked and each finding is given, or you state that there is none.

## Check measurements

1. **Record the baseline** on the DevKit. First check that no other Neat application runs on
   it, as [measurement](references/measurement.md#a-free-devkit) says. Read the MLA clock:
   `cat /sys/class/devfreq/5000000.mla/cur_freq`. Throughput depends on it and on the SoM.
   Compare runs only at the same clock on the same SoM (`MemTotal` in `/proc/meminfo`).
   Measure each KPI the plan or the customer names after a warm-up, over a fixed window.
   [Measurement](references/measurement.md) describes how for frame rate, latency, power, and
   accuracy. Done when the baseline names the stream count, each KPI's value, the warm-up and
   window, the MLA clock, and the SoM. It also says that the DevKit ran nothing else.

2. **Find the limit.** Done when you can name the stage or resource that limits the run and
   the measurement that shows it.
   - **Model or application:** run `Model::benchmark(BenchmarkOptions)` (`model.benchmark(...)`
     in Python) with the application's `Model::Options` and real `inputs`, such as decoded
     frames from the stream, and read `BenchmarkReport::fps`. When the application's total rate
     is close to that `fps`, the model is the limit. When the total is well below it, the
     application is the limit: decoding, copies, queues, CPU work, or the senders.
     `min_duration_ms = 0` gives a quick smoke run, and `save()` keeps the report.
   - A source that sends fewer frames per second than the required rate caps the result. Check the
     source rate first.
   - Keeping up with the source is not a capacity measurement. To find capacity, feed more than
     the application can process and count what arrives. The same URL repeated does not prove
     capacity for that many distinct streams, so state which one you measured.
   - Divide the measured total rate by the stream count to size the application. Split the
     streams across DevKits when the total is too low.
   - Count inference results where they arrive. A count of the results the application sent
     overstates the rate when a nonblocking `MetadataSender` drops messages.
   - `Model::execution_plan(...)` takes the same arguments as `build(...)` and builds on the
     device. Its `to_json()` lists each node with the processor it runs on (A65, EV74, or MLA),
     its kernel, the resolved Preproc and SimaBoxDecode settings, and the tensors between
     nodes. Look for work on the A65 that the EV74 could do and for CPU conversions between
     stages. Core's `docs/develop-apps/advanced-concepts/data-model-contracts/memory_model.md`
     describes where buffers live between stages.
   - Read per-thread CPU use with `top -H` to find CPU work on every frame.

3. **Change one thing** from [tuning](references/tuning.md) that addresses that limit, then
   measure again with the same inputs, warm-up, window, and MLA clock. Done when the new
   measurement exists.

4. **Keep or revert.** Keep the change only when the measurement improves and the output is
   still correct. Check correctness on a recorded file or one repeated source, so every run
   sees the same frames: compare the boxes per frame and their labels with the baseline run
   over the same frames, and look at the overlays in Insight on every stream. State each result
   with what it measured: `20 streams, 27.4 FPS per stream, MLA 1 GHz`. Done when every kept
   change has its before and after measurement and its correctness comparison, and every other
   change is undone.
5. **Report.** Give each KPI for the plan's Results, with its target and measured value. Without
   a plan, give them to the customer. Add the MLA clock, the SoM, the Core version, and the
   input. If a KPI is still missed and the model is the limit, list the options with their
   numbers from the `sima-application-builder` skill's `scripts/model_numbers.py`. The options
   are a smaller model or a lower-precision variant of the same model. Others are a model graph
   changed with the `sima-model-optimization` skill, or more DevKits. The application can be the
   limit, with no tuning change that reaches the KPI. Then reread the Core source of the stages
   involved and list the options for the customer. Each option changes the confirmed plan, so
   the customer chooses. Done when every KPI has its values.
