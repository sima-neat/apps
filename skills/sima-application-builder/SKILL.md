---
name: sima-application-builder
description: Plan and build a Neat application for a SiMa Modalix DevKit in C++ or Python. Use when someone wants an application that detects, counts, tracks, classifies, segments, or estimates pose in camera, RTSP, or video streams. Also use it for an application that runs an LLM, VLM, or speech model. Use it when they ask which model to use, or how many streams or what frame rate one DevKit can handle. Use it when they ask whether a model meets their frame rate, latency, accuracy, or power targets. Use it when they want to change a Neat application. Use it to deploy and run the customer's own application on the DevKit. Only when the customer names an Apps example to run unchanged, use the sima-run-example skill instead.
---

# SiMa Application Builder

Meet the customer's measurable targets (KPIs) on a Modalix DevKit. Examples include streams
times frames per second, latency, accuracy and SoM power. Without a target, design for the highest
performance the DevKit reaches. The project's own rules decide layout, configuration, and
packaging.

To build or change an application, follow steps 1 to 5 in order. For a change, each step covers
only what the change touches. Run none of the steps for a question or a plan review. Answer a
question, such as which model fits or how many streams one DevKit handles, from
`scripts/model_numbers.py` and the references. Review a plan that the customer supplies with
the `sima-application-optimizer` skill's "Review a plan".

Two rules hold in every step:

- Set `SIMA_CLI_CHECK_FOR_UPDATE=0` for every `sima-cli` command to suppress update prompts.
- Install or upgrade nothing, and compile no model, without the customer's consent. This holds
  for sima-cli too, in the Palette SDK and on the DevKit alike. Ask in one message that shows
  the exact command, what it changes, and where it runs, and wait for the answer. Take the
  command from the skill or documentation that owns the step. Record the answer in the plan.
  A command that changes after the customer agreed needs a new answer. Installing the
  `.neat-apps/` bundle in step 1 and downloading a published model that the confirmed plan
  names need no consent.

## 1. Find the facts

Install the Apps examples without dependencies in `.neat-apps/` under the working folder, never
in `/tmp`. The install needs network access and about 40 MB. In a git repository, add
`.neat-apps/` to `.gitignore`.

```bash
SIMA_CLI_CHECK_FOR_UPDATE=0 NEAT_APPS_SKIP_DEPENDENCIES=1 sima-cli neat install -d .neat-apps apps
```

The examples are code to read and adapt. Choose the model in the Model Browser, as
[Choose a model](references/model.md#choose-a-model) says, before you look for an example
that fits.

Then find every fact that [Where to find things](#where-to-find-things) gives: the installed
versions, the DevKit, the existing code, the model files and their numbers, each live feed's
codec, size, and rate, and Insight's address and ports. Ask the customer only for a fact whose
source fails, in step 2's message.

## 2. Ask the customer once

If the customer names a model that the Model Browser lacks, settle the model first, as
[A model the Model Browser lacks](references/model.md#a-model-the-model-browser-lacks) says.
Then send the message below.

Send one short message with one line for each item below that the request and step 1 leave
open. Give each line the default you will use, so that the customer can answer "the defaults
are fine". Never ask the customer to choose a graph, and never repeat a question. The plan
starts only when every line has the customer's answer or a default that they saw.

1. **Language:** C++ or Python.
2. **Inputs:** how many at once. For a feed you cannot reach, its codec, size, and rate.
3. **Result:** what the application reports and where it shows, such as Insight. For a batch,
   the result for one item and what counts as a match.
4. **Rate:** the results per second each input needs at the receiver, and whether every frame
   needs a result or the newest is enough.
5. **Delay:** the longest delay the customer accepts between an input and its result at the
   receiver.
6. **Accuracy:** whether accuracy or spare capacity matters more, and how the customer will
   check that the output is right.
7. **Model:** the Model Browser model you would use, with its rate and license, or a model
   the customer requires.

State these as defaults, not questions: the application stops with an error when a stream
fails, prints its counts at exit, and uses the DevKit folder and score threshold you name.
Add a line only when the request calls for it:

- **A reproduced evaluation:** the resize and crop the evaluation used, as
  [Reproduce an evaluation](references/model.md#reproduce-an-evaluation) says.
- **Several models on a batch:** the largest input, and whether the models must run together.
  Loading one model at a time saves DevKit memory.

## 3. Plan, review, and confirm once

Plan only with what the installed Core has, as
[Check the installed version](references/api-surface-map.md#check-the-installed-version) says.

Write the plan in `neat-plan.md` in the application's folder. It holds:

- the goal, in the customer's words
- each KPI and how the DevKit measures it, or the measure to maximize when there is no target
- the model and variant with its numbers, license, and margin, and the alternatives, as
  [Choose a model](references/model.md#choose-a-model) says
- the design, with the API shape from the
  [API surface map](references/api-surface-map.md#choose-the-api-shape), and what it costs, such
  as frames dropped under load, and the DevKit folder it runs from
- each check you promise, and each install or model compilation that needs consent
- later, the customer's confirmation and each KPI's measured result

**The margin.** State the rate the KPIs need against the model's rate. Plan to keep about half
of the model's rate spare, because the numbers come from one benchmark workload. That margin is
a planning estimate, not a measured capacity, so call every rate you derive from it estimated.
Recommend a model that keeps the margin. When the customer ranks accuracy first, also offer the
most accurate model that meets the rate without the margin. Name its shortfall and say that
the DevKit must measure it. A backlog drains only at the spare rate: on a DevKit, a model with
a published rate of 78.6 inferences per second against 75 needed took 25 seconds after start
to bring the delay from 0.9 seconds down to 0.05.
[A model misses a KPI](references/model.md#a-model-misses-a-kpi) lists the options. For live
video, estimate the decode load too, as
[Probe each live feed](references/graph-topologies.md#probe-each-live-feed) says.

Then check the plan against the `sima-application-optimizer` skill's "Review a plan" and fix
what it finds. That review is your own step, so the customer sees only its result. Show the
customer the plan once, and write no application code before they confirm it. Nothing they
said earlier, such as a request to go as far as you can, replaces that confirmation.

## 4. Build, run, and measure in a loop

Repeat these steps until step 5 holds. End every pass on the DevKit.

1. **Write.** For a change, start from the existing application. For a new one, adapt the
   closest example, and never compile, include, or import an example's source by path. Get the
   model as [Download it](references/model.md#download-it) says. For configuration, see
   [Application config](references/validation.md#application-config). For printed results, see
   [Result lines on stdout](references/application-output.md#result-lines-on-stdout).
   - **Core's stages over application code.** When Core already does a job, use it. For image
     input, use the model's preprocessing, not OpenCV on the DevKit's CPU. Use the model's box
     decoding, not decoding in application code. `execution_plan` shows where each stage runs.
2. **Build** as [C++ build](references/validation.md#c-build) or
   [Python import](references/validation.md#python-import) says.
3. **Deploy and run** as
   [From the Palette SDK to the DevKit](references/validation.md#from-the-palette-sdk-to-the-devkit)
   says.
4. **Check the output** against the application's contract as
   [Run on the DevKit](references/validation.md#run-on-the-devkit) says.
5. **Measure each KPI** of the plan as step 1 of the `sima-application-optimizer` skill's "The
   measurement loop" says, and write each result into the plan.
6. **Fix** the first failure, and repeat from the step that it belongs to. For a missed KPI,
   continue the optimizer's loop from its step 2.

Ask the customer again only when the plan must change in a way they would notice: another
model, a lower KPI, another DevKit, or a promised check that you replace or loosen. Review
that change as in step 3 first. Report a check that you could not run as unverified.

## 5. Done

The work is done when the output matches the application's contract on the DevKit and the plan
shows every KPI's result. Each KPI is met, its limit is accepted by the customer, or it is
named with the missing prerequisite that kept it from being measured. Then clean up and hand
over, as [Validation](references/validation.md#from-the-palette-sdk-to-the-devkit) says.

## Where to find things

| You need | Look in |
|---|---|
| The installed versions | `neat` (or `neat --json`) where the application will run. It reports the installed Core, PyNeat, Scheduler, Runner, and LLiMa versions. In the Palette SDK (also called the Neat Development Environment), `/etc/sdk-release` reports `Neat Core = bundled` and the version in `Neat Core Requested`. It reports `Neat Core = not bundled` when the image holds no Core to build against. The DevKit must run the same Core the SDK builds against |
| The DevKit, its address, and the folder it shares with the Palette SDK | `dk status`, as [Validation](references/validation.md#from-the-palette-sdk-to-the-devkit) says |
| A class, function, or option, and whether the installed Core has it | The installed headers, under `$SYSROOT/usr/include` in the Palette SDK and under `/usr/include` on the DevKit. The [API surface map](references/api-surface-map.md) names the header that owns each API and the API shape for each kind of application |
| Core source and docs | `/neat-resources/core-src` in Palette SDK images that bundle Core, otherwise the [Core source](https://github.com/sima-neat/core) at the installed version's tag. For Python, read the binding in Core's `python/src/module.cpp` or run `help(pyneat.<Name>)` on the DevKit |
| Examples to read | `.neat-apps/prebuilt-apps/examples/<category>/<example>/`. Each `README.md` opens with a Metadata table that names the example's tags and model. The entrypoints are `src/python/main.py` and `src/cpp/main.cpp`. The bundle's `deps/neat-core.json` names the Core version its examples were built for. `object-detection/high-density-multi-stream-object-detector` runs many RTSP streams on one shared model. `object-detection/rfdetr-detection-segmentation` runs two models with work in the application between them. If the install failed, read `/neat-resources/apps-src/examples` in Palette SDK images that bundle Core, or the [Apps examples](https://github.com/sima-neat/apps/tree/main/examples) |
| Model numbers, variants, and licenses | `scripts/model_numbers.py`, as [Choose a model](references/model.md#choose-a-model) says. People can use the [Model Browser](https://developer.sima.ai/models/) |
| Model options, Python image tensors, preprocessing, box decoding and outputs | [Model](references/model.md) |
| A live feed's codec, size, and rate | [Probe each live feed](references/graph-topologies.md#probe-each-live-feed) |
| Sources, many streams, many models, and running a graph | [Graph topologies](references/graph-topologies.md) and [Cameras](references/cameras.md) |
| LLM, VLM, and speech models | [GenAI](references/genai.md) |
| CMake, the build, the deployment, and checks on the DevKit | [Validation](references/validation.md) |
| Measuring a KPI and making the application faster | The `sima-application-optimizer` skill |
| Packaging the application as a Docker image and running it as a container on the DevKit | The `sima-application-containerizer` skill |
| Video and metadata to Insight or a local window, and where Insight runs, its ports, and what it draws | [Insight](references/application-output.md#insight) and [Local display](references/application-output.md#local-display). Insight setup: the `sima-use-neat-insight` skill when it is installed, otherwise the Insight documentation |
| Device operations | The Neat Development Environment documentation |
| A PCIe host application | The `simaai::neat::pcie` and `pyneatpcie` APIs, which this skill does not cover. Core's PCIe host installation ships its own skill for them |
