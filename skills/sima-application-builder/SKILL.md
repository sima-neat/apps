---
name: sima-application-builder
description: Plan and build a Neat application for a SiMa Modalix DevKit in C++ or Python. Use when someone wants an application that detects, counts, tracks, classifies, segments, or estimates pose in camera, RTSP, or video streams. Also use it for an application that runs an LLM, VLM, or speech model. Use it when they ask which model to use, or how many streams or what frame rate one DevKit can handle. Use it when they ask whether a model meets their frame rate, latency, accuracy, or power targets. Use it when they want to change a Neat application. Use it to deploy and run the customer's own application on the DevKit. Only when the customer names an Apps example to run unchanged, use the sima-run-example skill instead.
---

# SiMa Application Builder

Meet the customer's measurable targets (KPIs) on a Modalix DevKit. Examples include streams
times frames per second, latency, accuracy and SoM power. Without a target, design for the highest
performance the DevKit reaches. The project's own rules decide layout, configuration, and
packaging.

Contents: [1. Find the facts](#1-find-the-facts), [2. Ask the customer once](#2-ask-the-customer-once), [3. Plan, review, and confirm once](#3-plan-review-and-confirm-once), [4. Build, run, and measure in a loop](#4-build-run-and-measure-in-a-loop), [5. Done](#5-done), [Check the installed version](#check-the-installed-version), [Where to find things](#where-to-find-things), [Open this file when](#open-this-file-when)

To build or change an application, follow steps 1 to 5 in order. For a change, each step covers
only what the change touches. Run none of the steps for a question or a plan review. Answer a
question, such as which model fits or how many streams one DevKit handles, from
`scripts/model_numbers.py` and the references. Review a plan that the customer supplies with
the `sima-application-optimizer` skill's "Review a plan".

Three rules hold in every step:

- Set `SIMA_CLI_CHECK_FOR_UPDATE=0` for every `sima-cli` command to suppress update prompts.
- Install or upgrade nothing, and compile no model, without the customer's consent. This holds
  for sima-cli too, in the Palette SDK and on the DevKit alike. Ask in one message that shows
  the exact command, what it changes, and where it runs, and wait for the answer. Take the
  command from the skill or documentation that owns the step. Record the answer in the plan.
  A command that changes after the customer agreed needs a new answer. Installing the
  `.neat-apps/` bundle in step 1 and downloading a published model that the confirmed plan
  names need no consent.
- Change nothing outside the application's folder that the confirmed plan does not name. That
  covers media and channels on Insight, a server you start, and any other folder on the
  DevKit or the host. For a change the plan lacks, ask first, as the rule above says.

## 1. Find the facts

Install the Apps examples without dependencies in `.neat-apps/` under the working folder, never
in `/tmp`. The install needs network access and about 40 MB. In a git repository, add
`.neat-apps/` to `.gitignore`.

```bash
SIMA_CLI_CHECK_FOR_UPDATE=0 NEAT_APPS_SKIP_DEPENDENCIES=1 sima-cli neat install -d .neat-apps apps
```

The examples are code to read and adapt. Choose the model in the Model Browser, as
[Choose a model](references/choose-model.md#choose-a-model) says, before you look for an example
that fits.

Then find every fact that [Where to find things](#where-to-find-things) gives: the installed
versions, the DevKit, the existing code, the model files and their numbers, each live feed's
codec, size, and rate, and Insight's address and ports. Ask the customer only for a fact whose
source fails, in step 2's message.

Look at one frame of every feed and video file, or a sample of a large set of images. Name in
the plan what differs between them, such as the camera's angle or the size of the objects,
because a model that fits one view can fail on another.

## 2. Ask the customer once

If the customer names a model that the Model Browser lacks, settle the model first, as
[A model the Model Browser lacks](references/choose-model.md#a-model-the-model-browser-lacks) says.
Then send the message below.

Send one short message with one line for each item below that the request and step 1 leave
open. Give each line the default you will use, so that the customer can answer "the defaults
are fine". Never ask the customer to choose a graph, and never repeat a question. The plan
starts only when every line has the customer's answer or a default that they saw.

1. **Language:** C++ or Python.
2. **Inputs:** how many at once, and how many later if the customer plans more. For a feed
   you cannot reach, its codec, size, and rate.
3. **Result:** what the application reports and where it shows. For Insight, name the
   channels you will use, from 0 upward by default, because others may send to the same
   Insight. For a batch, the result for one item and what counts as a match.
4. **Rate:** the results per second each input needs at the receiver, and whether every frame
   needs a result or the newest is enough.
5. **Delay:** the longest delay the customer accepts, and whether it ends when the result
   reaches the receiver or when it shows on the screen. If the customer named no limit, the
   default is the lowest delay the design reaches, with no limit in numbers. When the result
   shows on a screen, this line also gives the milliseconds that the viewer adds. For Insight,
   find them as [Insight](references/output.md#insight) says.
6. **Accuracy:** whether accuracy or spare capacity matters more, and how the customer will
   check that the output is right.
7. **Model:** the Model Browser model you would use, with its rate and license, or a model
   the customer requires.

State these as defaults, not questions: the application stops with an error when a stream
fails, prints its counts at exit, and uses the DevKit folder and score threshold you name.
Add a line only when the request calls for it:

- **A reproduced evaluation:** the resize and crop the evaluation used, as
  [Reproduce an evaluation](references/choose-model.md#reproduce-an-evaluation) says.
- **Several models on a batch:** the largest input, and whether the models must run together.
  Loading one model at a time saves DevKit memory.
- **Results that change the frame,** such as a blur or a mask: what happens to a frame whose
  result is late or missing. Propose to drop it, because sending it unchanged shows what the
  change hides.

## 3. Plan, review, and confirm once

Read [choose-model.md](references/choose-model.md) and
[choose-topology.md](references/choose-topology.md) before you plan: every plan takes its
model from the first and its design from the second. Plan only with what the installed Core
has, as [Check the installed version](#check-the-installed-version) says.

Write the plan in `neat-plan.md` in the application's folder. It holds:

- the goal, in the customer's words
- each KPI with where and how it is measured, as the `sima-application-optimizer` skill's
  measurement reference says ("Where each KPI is counted"), or the measure to maximize when
  there is no target. If a measurement needs something you lack, name it, and name the part you
  can measure without it. A delay from the camera to the screen, for example, needs a person who
  films both.
- the model and variant with its numbers, license, and margin, and the alternatives, as
  [Choose a model](references/choose-model.md#choose-a-model) says
- the design, with the API shape from
  [Choose the API shape](references/choose-topology.md#choose-the-api-shape), and what it costs, such
  as frames dropped under load, and the DevKit folder it runs from. When a result changes the
  frame, the design says what happens to a frame whose result is late or missing.
- where the results go. For Insight: its address, both port bases, and the last channel each
  range covers, each marked checked or unchecked, as [Insight](references/output.md#insight)
  says
- each check you promise, and each install or model compilation that needs consent
- what the application and its checks change outside its folder: media and channels on
  Insight, a server it starts, and files elsewhere on the DevKit
- the plan review: its verdict and each finding with what you changed
- later, the customer's confirmation and each KPI's measured result

**The margin.** State the rate the KPIs need against the model's rate. Plan to keep about half
of the model's rate spare, because the numbers come from one benchmark workload. That margin is
a planning estimate, not a measured capacity, so call every rate you derive from it estimated.
Recommend a model that keeps the margin. When the customer plans more inputs later, state the
rate that count needs too, and whether this model still meets it. When the customer ranks
accuracy first, also offer the most accurate model that meets the rate without the margin. Name
its shortfall and say that the DevKit must measure it. A backlog drains only at the spare rate,
so with a thin margin the delay after start can take tens of seconds to settle.
[A model misses a KPI](references/choose-model.md#a-model-misses-a-kpi) lists the options. For live
video, estimate the decode load too, as
[Probe each live feed](references/choose-topology.md#probe-each-live-feed) says.

Then review the plan as the `sima-application-optimizer` skill's "Review a plan" says, fix
what it finds, and write the verdict and each finding into the plan. That review is your own
step, so the customer sees only its result. Show the customer the plan once, only after the
plan holds that review, and write no application code before they confirm it. Nothing they
said earlier, such as a request to go as far as you can, replaces that confirmation.

## 4. Build, run, and measure in a loop

Repeat these steps until step 5 holds. End every pass on the DevKit.

1. **Write.** For a change, start from the existing application. For a new one, adapt the
   closest example's code, and never compile, include, or import an example's source by path.
   Get the model as [Download it](references/choose-model.md#download-it) says. Choose the
   graph with [choose-topology.md](references/choose-topology.md). For configuration, see
   [Application config](references/patterns.md#application-config). For printed results, see
   [Result lines on stdout](references/output.md#result-lines-on-stdout).
   - **Core API pages.** Before you write, print the Pitfalls of the page of each Core API the
     plan uses, from [Open this file when](#open-this-file-when), in one command:

     ```bash
     cd <this skill's folder>/references/core-api
     for page in model/model graph/links; do sed -n '/^## Pitfalls/,/^## Used in/p' $page.md; done
     ```

     A page is long because its Options tables list every field. Do not read a page whole.
     For an option you set or change, print its row with `grep -n '<option>' <page>.md`. Open
     another section only when the example does not show the call.
   - **Core's stages over application code.** When Core already does a job, use it. For image
     input, use the model's preprocessing, not OpenCV on the DevKit's CPU. Use the model's box
     decoding, not decoding in application code. `execution_plan` shows where each stage runs.
   - **Host work on every frame.** When the application itself must convert, resize, or copy
     each frame, time that step alone on the DevKit before the first full run, because it adds
     to every frame. On a DevKit, converting one 640x640 image to float32 took 15.8 ms, longer
     than the model it fed. Do once at start whatever is the same for every frame, such as
     reading a model's input names or encoding fixed text.
2. **Build** as [C++ build](references/build-and-run.md#c-build) or
   [Python import](references/build-and-run.md#python-import) says.
3. **Deploy and run** as
   [From the Palette SDK to the DevKit](references/build-and-run.md#from-the-palette-sdk-to-the-devkit)
   says.
4. **Check the output** against the application's contract as
   [Run on the DevKit](references/build-and-run.md#run-on-the-devkit) says.
5. **Measure each KPI** of the plan as step 1 of the `sima-application-optimizer` skill's "The
   measurement loop" says, and write each result into the plan.
6. **Fix** the first failure, and repeat from the step that it belongs to. For a missed KPI,
   continue the optimizer's loop from its step 2.

Ask the customer again only when the plan must change in a way they would notice: another
model, a lower KPI, another DevKit, or a promised check or measurement that you replace, loosen,
or drop. Review that change as in step 3 first. Ask as soon as you know of the change, and
continue the work that does not depend on the answer. Report a check as unverified without
asking only when the confirmed plan names what it needs and that is still missing.

## 5. Done

The work is done when the output matches the application's contract on the DevKit and the plan
shows every KPI's result. Each KPI is met, its limit is accepted by the customer, or it is
named with the missing prerequisite that kept it from being measured, which the customer
already knows from the plan or from your question. When that holds, stop
changing the application. Name what you would tune next and what it could gain, and let the
customer choose. Report each estimate
against its limit as it is: one above the limit exceeds it, so say that and name the setting
that brings it under. Report the worst window you measured along with the best, and each
wrong result you saw along with the right ones. Name where each number was measured, such as
a receiver on the DevKit, and call what the customer's viewer shows unverified unless you
measured it there. Then clean up and hand over, as
[Build and run](references/build-and-run.md#from-the-palette-sdk-to-the-devkit) says.

## Check the installed version

The installed headers and Python binding are the callable contract. They mark deprecated APIs,
and they differ between Core versions. The Core API pages describe the newest Core. Before a
plan or code names a class, function, or option field, find it in the installed Core:

- **C++:** `grep -rn <name> $SYSROOT/usr/include` in the Palette SDK, or under `/usr/include` on
  the DevKit. Each Core API page names the header that owns its API under "Source".
- **Python:** `hasattr(pyneat, "<Name>")` for a class or enum, and `hasattr` on a constructed
  options object for a field. [Python import](references/build-and-run.md#python-import) says
  what an import alone does not check.

List each name you could not find, and promise no behavior that depends on it. Core 0.6.2
lacks `OutputPlacement`, the RTSP input options `reconnect_interval_sec` and
`reconnect_attempts`, `Run::poll_source_event`, `SourceStatus`, and `PullError::source`.
[Python spellings](references/choose-topology.md#python-spellings) converts a C++ name.

## Where to find things

- **The installed versions:** `neat` (or `neat --json`) where the application will run. It reports the installed Core, PyNeat, Scheduler, Runner, and LLiMa versions. In the Palette SDK (also called the Neat Development Environment), `/etc/sdk-release` reports `Neat Core = bundled` and the version in `Neat Core Requested`. It reports `Neat Core = not bundled` when the image holds no Core to build against. The DevKit must run the same Core the SDK builds against.
- **The DevKit, its address, and the folder it shares with the Palette SDK:** `dk status`, as [From the Palette SDK to the DevKit](references/build-and-run.md#from-the-palette-sdk-to-the-devkit) says.
- **Core source and docs:** `/neat-resources/core-src` in Palette SDK images that bundle Core, otherwise the [Core source](https://github.com/sima-neat/core) at the installed version's tag. Paths that the references and pages give start at that source root. `docs/reference/` holds the generated C++ and Python reference. For Python, read the binding in Core's `python/src/module.cpp` or run `help(pyneat.<Name>)` on the DevKit. `docs/reference/pythonapi/` documents the binding when the installed docs include it.
- **An API with no Core API page:** the installed headers under `include/nodes/io/`, `include/nodes/groups/`, `include/nodes/common/`, and `include/nodes/sima/`, which holds `SimaEncode` and the other fixed-function nodes. Core's `docs/reference/lidar_bev_kernel_nodes.md` covers LiDAR voxelization and bird's-eye view.
- **Examples to read:** `.neat-apps/prebuilt-apps/examples/<category>/<example>/`. A reference or page that names an example "in the installed examples" means that folder. Each `README.md` opens with a Metadata table that names the example's tags and model. The entrypoints are `src/python/main.py` and `src/cpp/main.cpp`. The bundle's `deps/neat-core.json` names the Core version its examples were built for. For example, `object-detection/high-density-multi-stream-object-detector` runs many RTSP streams on one shared model, and `object-detection/rfdetr-detection-segmentation` runs two models with work in the application between them. If the install failed, read `/neat-resources/apps-src/examples` in Palette SDK images that bundle Core, or the [Apps examples](https://github.com/sima-neat/apps/tree/main/examples).
- **Measuring and packaging:** the `sima-application-optimizer` skill measures a KPI and makes the application faster. The `sima-application-containerizer` skill packages the application as a Docker image and runs it as a container on the DevKit.
- **Insight setup and device operations:** the `sima-use-neat-insight` skill when it is installed, otherwise the Insight documentation. Device operations are in the Neat Development Environment documentation.
- **A PCIe host application:** the `simaai::neat::pcie` and `pyneatpcie` APIs, which this skill does not cover. Core's PCIe host installation ships its own skill for them.

## Open this file when

| File | Open it when |
|---|---|
| [references/choose-model.md](references/choose-model.md) | You choose, compare, download, or replace a model, a model misses a KPI, the Model Browser lacks a model, you match the registry's measured route or an evaluation, or you map class IDs to labels |
| [references/choose-topology.md](references/choose-topology.md) | You choose the API shape, pick or probe an input, decide between every frame and the newest, combine streams and models, write the push and pull loop, or convert a C++ name to Python |
| [references/patterns.md](references/patterns.md) | You wire one detector for many streams, run two models with host work between them, send a YUYV webcam to a model and to Insight, or write the config reader |
| [references/output.md](references/output.md) | Results go to Insight, stdout, a video file, or a local window: Insight's address and ports, the senders, the overlay payloads, and how a raw H.264 file becomes an MP4 |
| [references/genai.md](references/genai.md) | The application runs an LLM, VLM, or speech model. A detection task never needs it |
| [references/build-and-run.md](references/build-and-run.md) | You build, check a Python import, deploy to the DevKit, run and check the output, stop a run, or hand over |
| [scripts/model_numbers.py](scripts/model_numbers.py) | Run it, and do not read its source: `--help` lists its arguments. You need a model's rate, latency, power, accuracy, license, or measured route settings, as [Choose a model](references/choose-model.md#choose-a-model) says. People can use the [Model Browser](https://developer.sima.ai/models/) |
| [core-api/graph/graph.md](references/core-api/graph/graph.md) | You create a `Graph`, set `GraphOptions`, use `add()` or `connect()`, or read `describe_backend()` |
| [core-api/graph/links.md](references/core-api/graph/links.md) | You pass `GraphLinkOptions` to `connect()`, link live streams into one model, or connect one source to both a decoder and a `VideoSender` |
| [core-api/graph/branch-and-combine.md](references/core-api/graph/branch-and-combine.md) | You split raw frames to several consumers with `graphs::Branch`, or join results with `graphs::Combine` and a `CombinePolicy`. An encoded source that feeds a decoder and a `VideoSender` needs neither |
| [core-api/graph/queues-and-overflow.md](references/core-api/graph/queues-and-overflow.md) | You add a `nodes::Queue` or choose an `OverflowPolicy` |
| [core-api/run/run.md](references/core-api/run/run.md) | You set `RunOptions`, a `RunPreset`, or a `RunMode`, or printed lines go missing at exit |
| [core-api/run/push-and-pull.md](references/core-api/run/push-and-pull.md) | You call `push`, `pull`, or `close_input`, read a `PullStatus`, or handle a lost source |
| [core-api/run/samples.md](references/core-api/run/samples.md) | You read a pulled `Sample`: its kind, its tensors, and its stream and frame identity |
| [core-api/run/tensors.md](references/core-api/run/tensors.md) | You create, read, copy, or keep a `Tensor`, choose `TensorMemory` or `OutputMemory`, or read a decoded frame on the host |
| [core-api/model/model.md](references/core-api/model/model.md) | You load a model, set `Model::Options`, or call `run` or `build` and use the runner |
| [core-api/model/preprocessing.md](references/core-api/model/preprocessing.md) | You set resize, color, or normalization for the images that reach a model |
| [core-api/model/decoding.md](references/core-api/model/decoding.md) | You set a detector's `decode_type`, thresholds, or `top_k`, or read boxes, poses, masks, or keypoints |
| [core-api/model/routes.md](references/core-api/model/routes.md) | You add a model to a `Graph` with `model.graph()`, with the default route or with `Model::RouteOptions`, or build its stages by hand |
| [core-api/model/benchmark.md](references/core-api/model/benchmark.md) | You measure one model's latency, throughput, and power on the DevKit |
| [core-api/inputs/input-node.md](references/core-api/inputs/input-node.md) | The application pushes frames or tensors into `nodes::Input` |
| [core-api/inputs/rtsp.md](references/core-api/inputs/rtsp.md) | The input is an RTSP stream: `RtspDecodedInput` or `RtspEncodedInput` |
| [core-api/inputs/cameras.md](references/core-api/inputs/cameras.md) | The input is a MIPI, USB, or HTTP MJPEG camera |
| [core-api/inputs/decode-and-caps.md](references/core-api/inputs/decode-and-caps.md) | You decode video with `SimaDecode`, or fix a frame format with `CapsRaw` or a video transform |
| [core-api/inputs/pcie.md](references/core-api/inputs/pcie.md) | A PC sends the streams to a Modalix PCIe Card: `PCIeSrc` |
| [core-api/inputs/color-convert.md](references/core-api/inputs/color-convert.md) | You convert raw frames to another pixel format or to the encoder's layout |
| [core-api/inputs/voxelize.md](references/core-api/inputs/voxelize.md) | The input is a LiDAR point cloud that a PointPillars model reads as pillars: `SimaVoxelize`, and the scatter after a BF16 pillar feature network, which `SimaPillarScatter` rejects |
| [core-api/outputs/output-node.md](references/core-api/outputs/output-node.md) | You end a result with `nodes::Output`, set `OutputOptions`, or place an output in DSP memory |
| [core-api/outputs/video-sender.md](references/core-api/outputs/video-sender.md) | You send video to Insight with `Passthrough` or `FromRaw` |
| [core-api/outputs/metadata-sender.md](references/core-api/outputs/metadata-sender.md) | You send boxes, tracks, masks, or poses to Insight |
| [core-api/outputs/genai.md](references/core-api/outputs/genai.md) | You call or serve an LLM, VLM, or speech model, or use a GenAI graph fragment |
| [core-api/outputs/measuring.md](references/core-api/outputs/measuring.md) | You measure a run with `start_measurement()`, or read board power with `TelemetryMonitor` |
