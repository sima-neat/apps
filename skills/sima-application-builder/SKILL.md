---
name: sima-application-builder
description: Plan and build a Neat application for a SiMa Modalix DevKit in C++ or Python. Use when someone wants an application that detects, counts, tracks, classifies, segments, or estimates pose in camera, RTSP, or video streams, or that runs an LLM, VLM, or speech model. Also use when they ask which model to use, how many streams or what frame rate one board can handle, or whether a model meets their FPS, latency, accuracy, or power targets, and when they want to change a Neat application.
---

# SiMa Application Builder

Build the application the customer needs, and meet the KPIs they set on a Modalix DevKit. A
KPI is a target the customer can measure, such as streams times frames per second, latency,
accuracy, or board power. When the customer sets no target, design for the highest
performance the DevKit reaches.

Work out the goals with the customer, write a plan, and have the customer confirm it before
you build anything. After that, find what the work needs in the places this skill lists. No
fixed order of steps applies.

## First, install the examples to read

Install the Apps bundle under `/tmp` without its dependencies, so that you can read how
similar applications are built while you plan. Name the folder after the application, so
that agents that build other applications at the same time never overwrite it:

```bash
NEAT_APPS_SKIP_DEPENDENCIES=1 sima-cli neat install -d /tmp/neat-apps-<application-name> apps
```

The examples are in
`/tmp/neat-apps-<application-name>/prebuilt-apps/examples/<category>/<example>/`. Each
`README.md` opens with a Metadata table that names the example's tags and model, and the
entrypoints are `src/python/main.py` and `src/cpp/main.cpp`.

## Plan with the customer

- Find before you ask. Read the installed versions, the board, the existing code, and the
  model files yourself. Ask the customer only what you cannot find, such as the KPIs, the
  input streams, or the accuracy they need.
- Write the plan in `neat-plan.md` next to the application's source, as
  [Plan](references/plan.md) describes. Each application has one plan and one lead agent
  that writes it.
- Show the plan to the customer. Build only after they confirm it, and record the
  confirmation in the plan.
- If the work shows that the confirmed plan must change in a way the customer would notice,
  such as another model, a lower KPI, or another board, ask for their confirmation again.

## Keep in mind

- **Performance.** Design for the customer's KPIs. State in the plan what the design costs,
  such as a pipeline that is harder to change or frames dropped under load, so that the
  customer approves it knowingly.
- **Model.** Check a compiled model against its Model Browser numbers, and with only an
  application idea, propose models from them. `scripts/model_numbers.py` in this skill's
  folder prints the numbers, as [Model](references/model.md#choose-a-model) describes. The
  numbers come from one still image, so the plan keeps a margin and the DevKit measures. If
  the Model Browser does not have the model, compile it with the `sima-model-surgery` and
  `sima-model-quantize-compile` skills. An LLM or VLM goes to the `sima-llima-compile-run`
  skill.
- **Examples.** Read the examples closest to the requirements, and adapt the closest one.
  Where an example and the installed headers disagree, follow the headers. The application
  builds only against the installed Neat Library's headers and Python bindings, and never
  compiles, includes, or imports an example's source by path.
- **Core's stages over host code.** When Core already does a job, use it. For image input,
  use the model's preprocessing, which runs Neat's preproc kernel on the EV74, not OpenCV on
  the host, which is slower in most cases. Use the model's box decoding, not decoding in
  application code. `Model::execution_plan(...)` lists the stages a route already runs.
- **KPIs on the DevKit.** Measure every KPI in the plan on the DevKit. If one is missed,
  reread the Core source of the stages involved, list what could help, and bring the options
  to the customer. A bigger change, such as another model, needs their confirmation again.
- **Help.** The `sima-application-optimizer` skill reviews the design before you build and
  checks the measurements after. If you can start subagents, give them independent parts,
  such as the C++ and the Python implementation, or a model compilation while the graph is
  written. Each subagent takes its task from the plan and returns its result to the lead
  agent, which updates the plan.

The work is done when the plan's Results show every KPI measured on the DevKit, each one met
or its limit accepted by the customer.

## Where to find things

| You need | Look in |
|---|---|
| The installed versions | `neat` (or `neat --json`) where the application will run. It reports the installed Core, PyNeat, Scheduler, Runner, and LLiMa versions. In the Palette SDK, `/etc/sdk-release` reports `Neat Core = bundled` and the version in `Neat Core Requested`, or `Neat Core = not bundled` when the image holds no Neat Library to build against. The DevKit must run the same Core the SDK builds against |
| A class, function, or option | The installed headers, under `$SYSROOT/usr/include` in the Palette SDK and under `/usr/include` on the DevKit. The [API surface map](references/api-surface-map.md) names the header that owns each API and the API shape for each kind of application |
| Core source and docs | `/neat-resources/core-src` in Core-bundled images, otherwise the [Core source](https://github.com/sima-neat/core) at the installed version's tag. For Python, read the binding in Core's `python/src/module.cpp` or run `help(pyneat.<Name>)` on the target |
| Model numbers, variants, and licenses | `scripts/model_numbers.py`. People can use the [Model Browser](https://developer.sima.ai/models/) |
| Model options, preprocessing, box decoding, and outputs | [Model](references/model.md) |
| Sources, many streams, many models, and running a graph | [Graph topologies](references/graph-topologies.md) and [Cameras](references/cameras.md) |
| Video and metadata to Insight, or a local window | [Application output](references/application-output.md) |
| LLM, VLM, and speech models | [GenAI](references/genai.md) |
| CMake, the build, and checks on the target | [Validation](references/validation.md) |
| Docker | [Containers](references/containers.md) |
| The Insight viewer | The `sima-use-neat-insight` skill when it is installed, otherwise the Insight documentation |
| Device operations | The Neat Development Environment documentation |
| A PCIe host application | The `simaai::neat::pcie` and `pyneatpcie` APIs, which this skill does not cover. Core's PCIe host installation ships its own skill for them |
