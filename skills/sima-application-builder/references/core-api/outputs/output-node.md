# Output

This page describes the newest Neat Core. The installed headers and Python binding decide: check each name as SKILL.md says. Reading order: Pitfalls first, then Options for the options you set.

Contents: [What it is](#what-it-is), [When to use it](#when-to-use-it), [Minimal example](#minimal-example), [Options](#options), [Language differences](#language-differences), [Pitfalls](#pitfalls), [Used in](#used-in), [Source](#source)

## What it is

`nodes::Output` ends a graph when the application wants to read the results
itself. A graph is the chain of nodes that Core runs. Each result is a
sample: one frame, tensor or set of tensors, with its presentation timestamp
(PTS, the time on the video timeline that the frame belongs to) and its frame
ID. The application reads samples with `Run::pull()`, see the Run page.

`OutputOptions` sets how many samples may wait for the application, what
happens when the application pulls slower than the graph produces, whether
samples are released at video speed, and where Core allocates the output's
tensors.

`nodes::Output("name")` gives the output a name. A graph with several named
outputs is read one output at a time with `run.pull("name", ...)`.

## When to use it

Use `Output` when application code needs the result: it parses model tensors
on the board's CPU, scores an anomaly, counts objects, or builds the metadata
that [MetadataSender](metadata-sender.md) sends to Insight. Insight is the
viewer that shows the video and overlays from the board.

Do not use it for data that only goes to the network. A branch that sends
video to Insight ends in [VideoSender](video-sender.md) and needs no
`Output`. The application does not see those frames.

To end a graph in a GStreamer element that has no Neat node, use
`nodes::Custom(fragment)` (`pyneat.nodes.custom(fragment)`). GStreamer is the
media framework Core builds its pipelines on, and `fragment` is raw GStreamer
launch text, for example `"fakesink sync=false"`. It is an escape hatch:
Core does not check that the elements in the text exist, so a typo fails only
when the graph is built. An empty fragment becomes a pass-through element.
Prefer a typed node when one exists. No Apps example uses `Custom`.

## Minimal example

The model branch ends in a named output. The application pulls each
detection sample from it, with a 20 second timeout. The video branch of the
same graph ends in `VideoSender`.

C++

```cpp
simaai::neat::Graph detections_graph("detections");
detections_graph.add(simaai::neat::nodes::Output("detections"));
runtime.graph.connect(model_graph, detections_graph);

simaai::neat::Sample sample;
simaai::neat::PullError pull_error;
const auto status = runtime.run.pull("detections", 20000, sample, &pull_error);
```

Python

```python
detections_graph = pyneat.Graph("detections")
detections_graph.add(pyneat.nodes.output("detections"))
graph.connect(model_graph, detections_graph)

sample = runtime.run.pull("detections", 20000)
```

Complete flow: `single-stream-thermal-face-detector` in the installed examples

## Options

`nodes::Output` has these forms:

| Form | C++ | Python | What it does |
|---|---|---|---|
| Unnamed | `nodes::Output(opt)` | `pyneat.nodes.output(opt)` | Output read with `pull()` without a name. Options default to `OutputOptions{}` |
| Named | `nodes::Output("name", opt)` | `pyneat.nodes.output("name", opt)` | Output read with `pull("name", ...)`. Other fragments can connect to it by name, see the Links page. `opt` is optional and defaults to `OutputOptions{}` |

`OutputOptions` presets. Pick one and change a field only when the preset is
close but not right.

| Preset | C++ | Python | `max_buffers` | `drop` | `sync` | When to use it |
|---|---|---|---|---|---|---|
| Latest | `OutputOptions::Latest()` | `pyneat.OutputOptions.latest()` | `1` | `true` | `false` | Live view. Only the newest result matters |
| Every frame | `OutputOptions::EveryFrame(n)` | `pyneat.OutputOptions.every_frame(max_buffers=n)` | `n`, default `30` | `false` | `false` | The application must see every result, for example to count or record |
| Clocked | `OutputOptions::Clocked(n)` | `pyneat.OutputOptions.clocked(max_buffers=n)` | `n`, default `1` | `true` | `true` | Results must come out at the speed of the video, not as fast as the board can work |

`OutputOptions`

| Option | C++ | Python | Default | What it does | Why and when to change it |
|---|---|---|---|---|---|
| Max buffers | `max_buffers` | `max_buffers` | `4` | Most samples that can wait for `pull()`. `0` means no limit. A negative value counts as `0` | Raise it when the pull loop pauses now and then, for example to write a file, and frames must not be lost. Use `1` for the lowest latency |
| Drop | `drop` | `drop` | `false` | What happens when `max_buffers` samples are waiting. `false`: the graph waits until the application pulls. `true`: the oldest waiting sample is thrown away | Set `true` for a live camera or RTSP stream. With `false`, an application that is slower than the stream sees the delay to live video grow until the stream stalls |
| Sync | `sync` | `sync` | `false` | `true` holds each sample until the pipeline clock reaches its PTS. The pipeline clock is the running time Core uses to schedule media | A video file that should play at its recorded speed. Leave it `false` for live sources, which already arrive at video speed |
| Combine policy | `combine_policy` | `combine_policy` | `CombinePolicy::None` (`pyneat.CombinePolicy.None_`) | How a named output merges samples when two or more fragments connect to it: `ByFrame`, `ByPts` or `RoundRobin`. The values are explained on the Branch and Combine page | Several producers connect to one output without realtime links, see Pitfalls. The examples use `graphs::Combine` instead |
| Placement | `placement` | `placement` | `OutputPlacement::Auto` | Where Core allocates the tensors that reach this output. `Auto`: Core chooses from the consumers it sees in this graph. `DSP`: DSP-accessible memory (CMA on Modalix). It changes no stage's processor, and `pull()` adds no copy | Set `DSP` when the application pushes the pulled tensors into a separately built graph or `Model::Runner` whose input stage runs on the DSP, which `AUTO` picks whenever the DSP can run it. Core cannot see that consumer when it plans this graph. Without the placement, that stage fails with `Buffer memory is not accessible to the selected device`, as measured on a Modalix DevKit. With a CPU input stage, a DMA-BUF tensor pushes as it is, and the placement only adds CPU work. A tensor in host memory, such as an `Owned` result, fails that push with `CPU-backed Tensor pushed into a device-visible DSP/DMS route` unless `dsp()` copies it first. Keep `Auto` otherwise. Needs `RunOptions::output_memory` `Auto` or `ZeroCopy`, see Pitfalls |

`OutputPlacement`

| Value | C++ | Python | What it does |
|---|---|---|---|
| Auto | `OutputPlacement::Auto` | `pyneat.OutputPlacement.Auto` | Core chooses the storage from the graph's consumers. The default |
| DSP | `OutputPlacement::DSP` | `pyneat.OutputPlacement.DSP` | Core allocates the output in DSP-accessible memory |

`Model::build` adds its own `Output` node: set the same options through
`Model::RouteOptions::output`, see [Model::RouteOptions](../model/routes.md).

## Language differences

- The Python spelling of `CombinePolicy::None` is `CombinePolicy.None_`,
  because `None` is a reserved word in Python.
- `pull()` returns a status and fills a `Sample` in C++. In Python it returns
  the sample, returns `None` on a timeout or when the run is closed, and
  raises on an error. See the Run page.

## Pitfalls

- **Two producers on one output without a policy.** Symptom: the build fails
  with `public endpoint has multiple producers`. It does not fail when every
  producer connects through a realtime link
  (`GraphLinkPolicy::RealtimeLatestByStream`), as several examples do, because
  such a link keeps only the latest sample of each stream. Otherwise, fix it
  by setting `combine_policy`, or join the producers with `graphs::Combine`.
- **`OutputOptions` replace the run's queue settings for the last node.** When
  the graph ends in an `Output`, its `max_buffers`, `drop` and `sync` decide
  the final queue. `RunOptions::queue_depth` and `overflow_policy` do not. A
  graph with an RTSP input and no `Output` drops old results by default.
  Adding a plain `nodes::Output()` turns that into `max_buffers = 4` and
  `drop = false`, so a slow pull loop now holds up the stream. Fix: use
  `OutputOptions::Latest()`, or set `drop = true`, for live sources.
- **`Clocked()` drops samples.** It sets `drop = true` as well as `sync =
  true`. Use `EveryFrame(n)` and set `sync = true` yourself when no sample may
  be lost.
- **A negative `max_buffers` means no limit.** Core turns it into `0`, which
  is an unbounded queue. Memory then grows while the application is slower
  than the graph.
- **`OutputPlacement::DSP` with `OutputMemory::Owned` fails at build**, read
  from Core source. The message is `Output '<name>': DSP placement is
  incompatible with OutputMemory::Owned.` `Owned` would copy the tensors into
  system memory. Fix: leave the default `Auto`. With `DSP` placement, `Auto`
  and `ZeroCopy` both deliver the producer's buffer without a copy, so a
  pulled result holds its runtime buffer until you release it.
- **`OutputPlacement::DSP` needs a tensor that Core allocates**, read from
  Core source. An output with no Core-allocated tensor stage before it fails
  at build with `Output '<name>': DSP placement requires a Core-allocated
  tensor output.` An output whose tensors reuse memory Core imported, such as
  pushed input or decoded frames, fails with `stage '<stage>': DSP placement
  cannot relocate imported backing; use tensor.dsp() for an explicit copy.`
  Fix for both: keep `Auto` and copy the pulled tensor with `tensor.dsp()`.
- **Keep `Auto` on an output of encoded video**, read from Core source. With
  `DSP`, it fails at build with `Output '<name>': DSP placement is
  unsupported for a fused H.264 tap.`

## Used in

- `single-stream-thermal-face-detector` in the installed examples: one named output, default `OutputOptions`
- `face-recognizer` in the installed examples: the `detections` output joined with a `Branch` output by `graphs::Combine`
- `tracked-object-describer` in the installed examples: the `detections` output joined with a `Branch` output by `graphs::Combine`, Python
- `multi-stream-multi-model` in the installed examples: one named output per stream, and `Latest()` on an output of decoded frames
- `superpoint-feature-extractor` in the installed examples: `Latest()` on decoded frames the application pulls
- `patchcore-anomaly-detector` in the installed examples: `Latest()` on RTSP model features the host scores
- `rfdetr-detection-segmentation` in the installed examples: `EveryFrame(8)` with `placement = OutputPlacement::DSP` on the backbone output, whose features the host pushes into the transformer runner, whose input stage `AUTO` puts on the DSP

## Source

- C++ headers: `include/nodes/common/Output.h` (`OutputOptions`, `OutputPlacement`), `include/nodes/common/Caps.h` (`nodes::Custom`)
- Python binding: `python/src/module.cpp`, `OutputOptions`, `OutputPlacement`, `CombinePolicy`, `nodes.output`, `nodes.custom`
- Guide: `docs/develop-apps/development-workflow/pipeline.mdx`, output memory and DSP placement
