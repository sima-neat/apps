---
name: sima-application-builder
description: Plan and build a Neat application for a SiMa Modalix DevKit in C++ or Python. Use when someone wants an application that detects, counts, tracks, classifies, segments, or estimates pose in camera, RTSP, or video streams. Also use it for an application that runs an LLM, VLM, or speech model. Use it when they ask which model to use, or how many streams or what frame rate one DevKit can handle. Use it when they ask whether a model meets their frame rate, latency, accuracy, or power targets. Use it when they want to change a Neat application. Use it to deploy and run an application on the DevKit from the Palette SDK.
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
Apart from installing the examples first when you build, no fixed order of steps applies.

When the customer only asks a question, skip the install and the plan, and answer it from
`scripts/model_numbers.py` and the references. For each model you name, give its rate,
latency, SoM power, accuracy, and license from the script. A plan starts when they want
something built. For a change to an existing application, it covers only what the change
touches.

## First, install the examples to read

Install the Apps bundle without its dependencies into `.neat-apps` in the folder you work
from. You can then read how similar applications are built while you plan, and an agent reads
files there without asking for permission. Name the folder after the application, so that
agents that build other applications at the same time never overwrite it. The install needs
the network and takes about 40 MB. When the folder is a git repository, add `.neat-apps/` to
its `.gitignore`. Remove `.neat-apps/<application-name>` when the work ends.

```bash
SIMA_CLI_CHECK_FOR_UPDATE=0 NEAT_APPS_SKIP_DEPENDENCIES=1 sima-cli neat install -d .neat-apps/<application-name> apps
```

The examples are in
`.neat-apps/<application-name>/prebuilt-apps/examples/<category>/<example>/`. Each
`README.md` opens with a Metadata table that names the example's tags and model. The
entrypoints are `src/python/main.py` and `src/cpp/main.cpp`. The bundle's
`deps/neat-core.json` names the Core version its examples were built for.

If the install fails or there is no network, read the examples under
`/neat-resources/apps-src/examples` in Palette SDK images that bundle Core, or the
[Apps examples](https://github.com/sima-neat/apps/tree/main/examples).

## Plan with the customer

- Find before you ask. Find the installed versions, the DevKit's platform and SoM, the
  existing code, and the model files yourself. Ask the customer only what you cannot find,
  such as the KPIs, the input streams, or the accuracy they need.
- Write the plan in `neat-plan.md` in the application's folder, as
  [Plan](references/plan.md) describes. For a new application, create the folder first.
- Before you show the plan to the customer, have the `sima-application-optimizer` skill
  review it. Its findings go in the plan's Review.
- Show the plan to the customer. Build only after they confirm it, and record the
  confirmation in the plan.
- The work can show that the confirmed plan must change in a way the customer would notice.
  Examples are another model, a lower KPI, or another DevKit. Then have the optimizer review
  the change first, and ask for the customer's confirmation again.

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
  - **The customer's model misses a KPI.** Recommend an option that meets every KPI. List
    keeping their model as a trade-off, with the KPI it misses and by how much.
  - **A model the Model Browser lacks.** Measure a compiled model with
    `Model::benchmark(...)` on the DevKit. Compile a model that is not compiled yet in the
    Palette SDK first. Use the `sima-model-surgery` and `sima-model-quantize-compile` skills
    when they are installed, otherwise the Model Compiler documentation. An LLM or VLM goes to
    the `sima-llima-compile-run` skill when it is installed, otherwise to the LLiMa
    documentation. An ASR model that needs compiling goes to the LLiMa documentation.
- **Examples.** For a change, start from the existing application. For a new one, read the
  examples closest to the requirements, and adapt the closest one.
  - `object-detection/high-density-multi-stream-object-detector` runs many RTSP streams on one
    shared model.
  - `object-detection/rfdetr-detection-segmentation` runs two models with work in the
    application between them.
  - Where an example and the installed headers disagree, follow the headers.
  - When the starting code was built for another Core than the installed one, check every API
    it calls in the installed headers.
  - The application builds only against the installed Core's headers and Python bindings. It
    never compiles, includes, or imports an example's source by path.
- **Core's stages over application code.** When Core already does a job, use it. For image
  input, use the model's preprocessing, not OpenCV on the DevKit's CPU, which is slower in most
  cases. The preprocessing runs Neat's preproc kernel on the EV74 when the kernel supports it,
  and `execution_plan` shows where each stage runs. Use the model's box decoding, not decoding
  in application code.
- **KPIs on the DevKit.** Measure every KPI in the plan on the DevKit. From the Palette SDK,
  deploy and run the application as
  [Validation](references/validation.md#from-the-palette-sdk-to-the-devkit) says. If a KPI is
  missed, the `sima-application-optimizer` skill's "Check measurements" finds the limit. It
  also says what to do when no tuning change reaches the KPI.
- **Help.** If you can start subagents, give them independent parts.
  [Plan](references/plan.md) says how they work with the plan.

The work is done when the output matches the application's contract on the DevKit, as
[Validation](references/validation.md) says, and the plan's Results show every KPI. Each KPI
is met, its limit is accepted by the customer, or it is named with the missing prerequisite
that kept it from being measured.

## Where to find things

| You need | Look in |
|---|---|
| The installed versions | `neat` (or `neat --json`) where the application will run. It reports the installed Core, PyNeat, Scheduler, Runner, and LLiMa versions. In the Palette SDK (also called the Neat Development Environment), `/etc/sdk-release` reports `Neat Core = bundled` and the version in `Neat Core Requested`. It reports `Neat Core = not bundled` when the image holds no Core to build against. The DevKit must run the same Core the SDK builds against |
| A class, function, or option | The installed headers, under `$SYSROOT/usr/include` in the Palette SDK and under `/usr/include` on the DevKit. The [API surface map](references/api-surface-map.md) names the header that owns each API and the API shape for each kind of application |
| Core source and docs | `/neat-resources/core-src` in Palette SDK images that bundle Core, otherwise the [Core source](https://github.com/sima-neat/core) at the installed version's tag. For Python, read the binding in Core's `python/src/module.cpp` or run `help(pyneat.<Name>)` on the DevKit |
| Model numbers, variants, and licenses | `scripts/model_numbers.py`. People can use the [Model Browser](https://developer.sima.ai/models/) |
| Model options, preprocessing, box decoding, and outputs | [Model](references/model.md) |
| Sources, many streams, many models, and running a graph | [Graph topologies](references/graph-topologies.md) and [Cameras](references/cameras.md) |
| LLM, VLM, and speech models | [GenAI](references/genai.md) |
| CMake, the build, and checks on the DevKit | [Validation](references/validation.md) |
| Docker | [Containers](references/containers.md) |
| Video and metadata to Insight or a local window, and where Insight runs, its ports, and what it draws | [Application output](references/application-output.md). Insight setup: the `sima-use-neat-insight` skill when it is installed, otherwise the Insight documentation |
| Device operations | The Neat Development Environment documentation |
| A PCIe host application | The `simaai::neat::pcie` and `pyneatpcie` APIs, which this skill does not cover. Core's PCIe host installation ships its own skill for them |
