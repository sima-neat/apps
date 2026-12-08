---
name: sima-application-builder
description: Plan and build a Neat application for a SiMa Modalix DevKit in C++ or Python. Use when someone wants an application that detects, counts, tracks, classifies, segments, or estimates pose in camera, RTSP, or video streams, or that runs an LLM, VLM, or speech model. Also use when they ask which model to use, how many streams or what frame rate one DevKit can handle, or whether a model meets their FPS, latency, accuracy, or power targets, and when they want to change a Neat application.
---

# SiMa Application Builder

Build the application the customer needs, and meet the KPIs they set on a Modalix DevKit. A
KPI is a target the customer can measure, such as streams times frames per second, latency,
accuracy, or SoM power. When the customer sets no target, design for the highest performance
the DevKit reaches.

This skill teaches the public APIs. The project's own rules decide layout, configuration, and
packaging.

Work out the goals with the customer, write a plan, and have the customer confirm it before
you build anything. After that, find what the work needs in the places this skill lists.
Apart from the first step below, no fixed order of steps applies.

When the customer only asks a question, answer it from the model numbers and the references.
A plan starts when they want something built, and it covers only what the change touches.

## First, install the examples to read

Install the Apps bundle under `/tmp` without its dependencies. You can then read how similar
applications are built while you plan. Name the folder after the application, so that agents
that build other applications at the same time never overwrite it. The install needs the
network.

```bash
SIMA_CLI_CHECK_FOR_UPDATE=0 NEAT_APPS_SKIP_DEPENDENCIES=1 sima-cli neat install -d /tmp/neat-apps-<application-name> apps
```

The examples are in
`/tmp/neat-apps-<application-name>/prebuilt-apps/examples/<category>/<example>/`. Each
`README.md` opens with a Metadata table that names the example's tags and model. The
entrypoints are `src/python/main.py` and `src/cpp/main.cpp`. The bundle's
`deps/neat-core.json` names the Core version its examples were built for.

If the install fails or there is no network, read the examples under
`/neat-resources/apps-src/examples` in Core-bundled SDK images, or the
[Apps examples](https://github.com/sima-neat/apps/tree/main/examples).

## Plan with the customer

- Find before you ask. Read the installed versions, the DevKit, the existing code, and the
  model files yourself. Ask the customer only what you cannot find, such as the KPIs, the
  input streams, or the accuracy they need.
- Create the application's folder first. Write the plan in `neat-plan.md` in that folder, as
  [Plan](references/plan.md) describes.
- Before you show the plan to the customer, have the `sima-application-optimizer` skill
  review it. Its findings go in the plan's Review.
- Show the plan to the customer. Build only after they confirm it, and record the
  confirmation in the plan.
- The work can show that the confirmed plan must change in a way the customer would notice,
  such as another model, a lower KPI, or another DevKit. Then ask for their confirmation
  again.

## Keep in mind

- **Performance.** Design for the customer's KPIs. State in the plan's Costs what the design
  gives up, such as a pipeline that is harder to change or frames dropped under load. The
  customer then approves it knowingly.
- **Model.** With only an application idea, propose models from their Model Browser numbers.
  When the customer brings a compiled model, look up its numbers and compare them with the
  KPIs. `scripts/model_numbers.py` in this skill's folder prints the numbers, as
  [Model](references/model.md#choose-a-model) describes. The numbers come from one benchmark
  workload, so the plan keeps a margin, as [Plan](references/plan.md) says, and the DevKit
  measures.
- **A model the Model Browser lacks.** Measure a compiled archive with `Model::benchmark(...)`
  on the DevKit. Compile a model that is not compiled yet in the Palette SDK first. Use the
  `sima-model-surgery` and `sima-model-quantize-compile` skills when they are installed,
  otherwise the Model Compiler documentation. An LLM or VLM goes to the
  `sima-llima-compile-run` skill when it is installed, otherwise to the LLiMa documentation.
- **Examples.** For a change, start from the existing application. For a new one, read the
  examples closest to the requirements, and adapt the closest one.
  - `object-detection/high-density-multi-stream-object-detector` runs many RTSP streams on one
    shared model.
  - `object-detection/rfdetr-detection-segmentation` runs two models with host work between
    them.
  - Where an example and the installed headers disagree, follow the headers.
  - When the bundle's Core differs from the installed Core, check every API the starting code
    calls in the installed headers.
  - The application builds only against the installed Neat Library's headers and Python
    bindings. It never compiles, includes, or imports an example's source by path.
- **Core's stages over host code.** When Core already does a job, use it. For image input,
  use the model's preprocessing, not OpenCV on the host, which is slower in most cases. The
  preprocessing runs Neat's preproc kernel on the EV74 when the kernel supports it, and
  `execution_plan` shows where each stage runs. Use the model's box decoding, not decoding in
  application code.
- **KPIs on the DevKit.** Measure every KPI in the plan on the DevKit. If one is missed, first
  find and remove the limit, as the optimizer's "Check measurements" says. If tuning does not
  reach the KPI, reread the Core source of the stages involved and bring the options to the
  customer.
- **Help.** The `sima-application-optimizer` skill reviews the design before you build and
  checks the measurements after. If you can start subagents, give them independent parts.
  Examples are the C++ and the Python implementation, or a model compilation while the graph
  is written. [Plan](references/plan.md) says how they work with the plan.

The work is done when the plan's Results show every KPI. Each one is met, its limit is
accepted by the customer, or it is named with the missing prerequisite that kept it from
being measured.

## Where to find things

| You need | Look in |
|---|---|
| The installed versions | `neat` (or `neat --json`) where the application will run. It reports the installed Core, PyNeat, Scheduler, Runner, and LLiMa versions. In the Palette SDK (also called the Neat Development Environment), `/etc/sdk-release` reports `Neat Core = bundled` and the version in `Neat Core Requested`. It reports `Neat Core = not bundled` when the image holds no Neat Library to build against. The DevKit must run the same Core the SDK builds against |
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
