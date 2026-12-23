---
name: sima-application-optimizer
description: Review a written plan for a Neat application, and measure a running one against its KPIs and make it faster. Use when someone wants a plan, design, or pipeline reviewed before it is built. Use it when they ask why a running application is slow or drops frames. Use it when they want more frames per second, more streams, lower latency, or lower power from a C++ or Python Neat application.
---

# SiMa Application Optimizer

Read the KPIs from the application's `neat-plan.md`. The `sima-application-builder` skill writes
that plan and builds or fixes the application. Find its references by title in
`../sima-application-builder/references/`. Speeding up a model graph itself
belongs to the `sima-model-optimization` skill when it is installed, otherwise to the Model
Compiler documentation.

## Review a plan

Review a plan before any code exists, and again before a change to the topology, the model, or
the KPIs. A review reads the plan, the output of the builder's `scripts/model_numbers.py`, and
only the reference sections that the checks below name, each from its heading to the next. It
opens nothing else, inspects no DevKit or environment file, and runs no builder step.

Answer in this order:

1. **The verdict.** Say first whether the design meets its KPIs.
2. **Findings, if any,** each with the plan line it concerns and a fix. A finding is something
   the plan's own numbers show: a missed KPI, lost correct output, a cost the plan does not
   state, or a KPI the plan names without a number or a way to measure it. Raise a queue
   depth, an in-flight count, or a timestamp formula only when it causes a finding.
3. **Open decisions,** separately. These are choices the build cannot start without, such as
   a restricted model license, more Insight channels than the default 4, or a codec the plan
   leaves unstated. They are not defects. Ask for nothing the plan states or implies, and
   offer no KPI or check that the plan does not name.

A plan with no finding is good to build, even when open decisions remain. Say so, and do not
offer to write a plan that nobody asked for.

Check these points:

- **The rate fits.** For each model, the required rate is the stream count times each
  stream's frames per second. Compare it with the model's rate from `model_numbers.py`, inside
  the margin the plan states, or with half the model's rate spare when it states none. One model has one set of hardware lanes. More model graphs or
  more processes add queues, not capacity.
  - A model that runs on each detection needs the detections per frame times the frame rate.
  - An LLM or VLM has no frame rate. Compare its time to first token and decode rate instead.
  - For live video, estimate the decode load too, as the builder's `choose-topology.md`
    reference says under "Probe each live feed" ("Estimate the decode load"). That load and
    the margin are planning estimates. Report
    them as estimates that the DevKit measurement decides, never as limits.
- **Each KPI is counted where the customer observes it,** as
  [Measurement](references/measurement.md#where-each-kpi-is-counted) lists. A delay that
  ends on the screen counts the milliseconds that the viewer adds, and its limit is above them.
  For Insight, the builder's `output.md` reference says under "Insight" how to find them.
- **Core does the work.** The design uses the model's own preprocessing and box decoding and
  Core's source, decoder, and sender nodes. Streams of one model and one frame size share it in one graph.
- **Copies.** Decoded frames reach the model as NV12, and video that the application does not
  change reaches Insight by passthrough. Any other frame copy before the model needs a reason.
- **Costs are stated.** Each choice that drops frames, adds latency, or makes the pipeline
  harder to change is in the plan. A latest-only link, queue, output, or run preset drops
  frames, so it is a finding on a path whose KPI needs every frame. The join of live streams
  into a shared model is always latest-only, so there the fix is spare rate and a per-stream
  count. The builder's `choose-topology.md` reference ("Keep every frame or the newest")
  explains.

## The measurement loop

Start from an application that produces correct output. See
[Where each KPI is counted](references/measurement.md#where-each-kpi-is-counted),
[Frame rate](references/measurement.md#frame-rate), [Latency](references/measurement.md#latency),
[Power](references/measurement.md#power) and [Accuracy](references/measurement.md#accuracy).

1. **Baseline.** Without a plan, first ask the customer in one message for the rate and the
   delay they need. Measure every KPI under the
   [DevKit conditions](references/measurement.md#devkit-conditions).
2. **[Find the limit](references/measurement.md#find-the-limit).**
3. **Make one change** from [tuning](references/tuning.md) that addresses the limit. Before
   the first edit of an application that this session did not build, tell them the limit and the change, wait
   for their yes, and keep a copy of the files you replace.
4. **Measure again** under the baseline's conditions.
5. **Keep or undo.** Keep the change only when the measurement improves and the output stays
   correct, as [Accuracy](references/measurement.md#accuracy) says. Undo every other change,
   except one that a customer requirement needs, such as dropping stale frames.

Repeat from step 2 until every KPI is met or no change helps. Then record each KPI's value in
the plan or for the customer, and name a KPI that you could not observe as unverified.

- **A model looks slow.** Before you recommend a new model build, follow
  [Compare model builds](references/measurement.md#compare-model-builds).
- **A KPI is still missed.** When the model is the limit, offer the options in the builder's
  `choose-model.md` reference ("A model misses a KPI"). When the application is the limit and no tuning
  change reaches the KPI, reread the Core source of the stages involved, then list the
  options. Each option changes the confirmed plan, so the customer chooses.
