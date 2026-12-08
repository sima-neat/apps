---
name: sima-application-optimizer
description: Review a written plan for a Neat application, and measure a running one against its KPIs and make it faster. Use when someone wants a plan, design, or pipeline reviewed before it is built. Use it when they ask why a running application is slow or drops frames. Use it when they want more frames per second, more streams, lower latency, or lower power from a C++ or Python Neat application.
---

# SiMa Application Optimizer

This skill has two uses: review a plan, and check measurements. When the application has a
`neat-plan.md`, which the `sima-application-builder` skill writes, read its KPIs from it.
Without a plan, ask the customer for the KPIs, or measure the frame rate per stream and in
total.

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
- **Core does the work.** The design uses Core's stages where Core has them, as the builder's
  [Core's stages over application code](../sima-application-builder/SKILL.md#keep-in-mind) says.
- **Copies.** Count the frame copies before the model. Remove each one that
  [tuning](references/tuning.md) ("Remove copies") avoids.
- **Streams share models.** Streams that run the same model share it in one graph. The
  builder's graph topologies reference ("Many streams, one model") shows how.
- **Costs are stated.** Each choice that drops frames, adds latency, or makes the pipeline
  harder to change is in the plan.

Done when every point is checked and each finding is given, or you state that there is none.

## Check measurements

Measure on the DevKit, find what limits the run, and change one thing at a time. These are
the goals, in no fixed order. [Measurement](references/measurement.md) says how to reach each.

- **A baseline that later runs can be compared with,** measured on a
  [free DevKit](references/measurement.md#a-free-devkit) under the conditions of
  [Compare like with like](references/measurement.md#compare-like-with-like).
- **The limit, with the measurement that shows it,** as
  [Find the limit](references/measurement.md#find-the-limit) says.
- **One change at a time.** Change one thing from [tuning](references/tuning.md) that
  addresses the limit, and measure again. Keep it only when the measurement improves and the
  output stays correct, as [Accuracy](references/measurement.md#accuracy) says. Undo every
  other change.
- **Every KPI has its value,** in the plan or for the customer, recorded as
  [Compare like with like](references/measurement.md#compare-like-with-like) says.
- **A KPI is still missed.** When the model is the limit, offer the options of the builder's
  [A model misses a KPI](../sima-application-builder/SKILL.md#keep-in-mind). When the
  application is the limit and no tuning change reaches the KPI, reread the Core source of the
  stages involved. Then list the options for the customer. Each option changes the confirmed
  plan, so the customer chooses.
