# Branch and Combine

This page describes the newest Neat Core. The installed headers and Python binding decide: check each name as SKILL.md says. Reading order: Pitfalls first, then Options for the options you set.

Contents: [What it is](#what-it-is), [When to use it](#when-to-use-it), [Minimal example](#minimal-example), [Options](#options), [Language differences](#language-differences), [Pitfalls](#pitfalls), [Used in](#used-in), [Source](#source)

## What it is

`graphs::Branch` and `graphs::Combine` build the two most common shapes of a
graph. `Branch` sends one input to several outputs (fan-out). `Combine` brings
several inputs into one output (fan-in). Both return an ordinary `Graph`
fragment that you connect like any other, see [links](links.md).

`CombinePolicy` tells a combined output how to match samples from its inputs:
pair them by frame ID or by timestamp into one bundle, forward them one at a
time, or reject more than one producer. A sample is one frame, tensor, or set
of tensors with its frame ID and timestamp. A bundle is a sample whose fields
are the matched samples, see the Run page.

## When to use it

Use `Branch` when one source feeds more than one consumer: video to Insight and
frames to a model, or frames to a model and to a frame saver.

Use `Combine` with `ByFrame` or `ByPts` when a consumer needs results that
belong together, such as a frame and the detections computed from it. Use
`RoundRobin` when independent live streams share one downstream path and must
not be paired.

For a one-way chain, neither is needed: use `Graph::add()`. You can also build
the same shapes by hand with `nodes::Input`, `nodes::Output`, and
`connect("from", "to")`. Do that only when the output needs options the helpers
do not set, such as a deeper queue on a combined output.

## Minimal example

Split the decoded frames and join each frame with its detections by frame ID.
The `face-recognizer` in the installed examples uses
this pair to crop each face from the frame where it was found.

C++

```cpp
auto decoded = simaai::neat::graphs::Branch("decoded", {"detector", "frame"});
auto faces = simaai::neat::graphs::Combine({"frame", "detections"}, "faces");
graph.connect(decoder, decoded);
graph.connect(decoded, detections);
graph.connect(decoded, faces);
graph.connect(detections, faces);
```

Python

```python
decoded = pyneat.graphs.branch("decoded", ["detector", "frame"])
faces = pyneat.graphs.combine(["frame", "detections"], "faces")
graph.connect(decoder, decoded)
graph.connect(decoded, detections)
graph.connect(decoded, faces)
graph.connect(detections, faces)
```

## Options

| Option | C++ | Python | Default | What it does | Why and when to change it |
|---|---|---|---|---|---|
| Branch input | `Branch(input, ...)` | `branch(input, ...)` | required | Name of the single input endpoint. It also becomes the name of the fragment | Name it after what flows in, such as `source` or `decoded` |
| Branch outputs | `Branch(..., outputs)` | `branch(..., outputs)` | required, at least one | Names of the output endpoints. `connect()` matches them to inputs of the same name downstream | Add one name per consumer |
| Combine inputs | `Combine(inputs, ...)` | `combine(inputs, ...)` | required, at least one | Names of the input endpoints. Upstream outputs with these names connect to them | One name per producer whose samples you combine |
| Combine output | `Combine(..., output, ...)` | `combine(..., output, ...)` | required | Name of the combined output endpoint, the name you pass to `Run::pull()` | Name it after the joined result, such as `detector_output` |
| Combine policy | `Combine(..., policy)` | `combine(..., policy)` | `CombinePolicy::ByFrame` | How samples from the inputs are matched. See the next table | `ByPts` when the producers share timestamps but not frame IDs, `RoundRobin` for independent live streams |

A hand-built fan-in on a plain `nodes::Output` takes the same values through
`OutputOptions::combine_policy`, see [Output](../outputs/output-node.md).

`CombinePolicy`

| Value | C++ | Python | What it does | When to use it |
|---|---|---|---|---|
| None | `CombinePolicy::None` | `pyneat.CombinePolicy.None_` | Accepts one producer. More than one producer fails when the graph is built, with the exception in Pitfalls | Default of a plain `Output`, so an accidental fan-in does not mix samples |
| By frame | `CombinePolicy::ByFrame` | `pyneat.CombinePolicy.ByFrame` | Waits for one sample from every input with the same `Sample::frame_id` and emits them as one bundle | A frame and the results computed from it, as in the face recognizer above |
| By PTS | `CombinePolicy::ByPts` | `pyneat.CombinePolicy.ByPts` | Same, matched on `Sample::pts_ns`, the presentation timestamp | Producers that keep media timestamps but do not carry frame IDs |
| Round robin | `CombinePolicy::RoundRobin` | `pyneat.CombinePolicy.RoundRobin` | Forwards samples from all inputs fairly, one at a time, without bundling | Several independent live streams that share one model path |

A `Branch` output connects straight to the `Combine` input of the same name. On a
DevKit with Neat Core 0.6.2, the face recognizer joined its Branch's `frame`
output to the Combine with no `Output` between them, at the same rate and with
the same results.

## Language differences

- The no-combine value is `CombinePolicy.None_` in Python, because `None` is a
  reserved word.
- Otherwise none. Python has both helpers and all policy values.

## Pitfalls

- **Branches share one buffer.** `Branch` does not copy the frame, so every
  branch sees the same frame buffer. A branch that changes the frame in place
  changes it for the others. Copy the frame before you change it.
- **No silent fallback.** `ByFrame` fails when a sample has no frame ID and
  `ByPts` fails when it has no timestamp. Neither falls back to the other. Keep
  frame IDs when samples pass through your own code.
- **Pairing policies wait for every input.** `ByFrame` and `ByPts` emit only
  when each input delivered a matching sample. Independent cameras never match,
  so pairing them stalls. Use `RoundRobin` for independent streams.
- **Two different defaults.** `Combine()` defaults to `ByFrame`, but
  `OutputOptions::combine_policy` defaults to `None`. A hand-built fan-in
  without a policy fails when the graph is built with
  `public endpoint has multiple producers`, unless every producer connects
  through a `RealtimeLatestByStream` link.
- **A batch pushed before the first pull can stall.** `Combine()` gives its
  output the default `OutputOptions`: four waiting samples, and the graph waits
  when they are full. The input and internal queues hold more samples, so more
  than four inputs can go in before the first pull, but how many depends on the
  graph. Pull while you push, or build the fan-in by hand with
  `OutputOptions::EveryFrame(n)` sized for the batch, see
  [Output](../outputs/output-node.md).
- **A branch output connects by name.** `connect()` pairs a `Branch` output
  with the input of the same name. The fragment that takes the `detector`
  branch therefore starts with `nodes::Input("detector")` and ends with
  `nodes::Output("detections")`, the name `Combine` lists. A fragment whose
  input has another name fails with `Graph::connect: cannot infer endpoints`.
  The `face-recognizer` in the installed examples builds its detector
  fragment this way.
- **Endpoint names must be non-empty and unique.** An empty name fails
  immediately with `endpoint name must not be empty`. A repeated name fails with
  `duplicate endpoint name`.
- **A latest-by-stream link before a pairing join stalls it.** The link drops
  frames, and a `ByFrame` or `ByPts` join then waits for frames that never
  arrive. Fix: use plain links before the join. A latest-by-stream link before
  the `Branch` that feeds every input of the join is safe, because each input
  then misses the same frames.

## Used in

- `face-recognizer` in the installed examples (`Branch` output straight into `Combine`, by frame)
- `tracked-object-describer` in the installed examples (`Branch` output straight into `Combine`, by frame, with the branch's other leg running the detector, so each frame is paired with its own detections)

`RoundRobin` and `ByPts` are not used in Apps.

## Source

- C++ header: `include/graphs/Fragments.h` (`Branch`, `Combine`), `include/nodes/common/Output.h` (`CombinePolicy`)
- Python binding: `python/src/module.cpp`, `pyneat.graphs.branch`, `pyneat.graphs.combine`, `CombinePolicy`
- Core docs: `docs/develop-apps/advanced-concepts/application-design/graphs.md`, branching and joining
