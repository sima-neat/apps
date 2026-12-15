# API Surface Map

Paths start at the source root of the installed Core version.

**Contents**

- [Check the installed version](#check-the-installed-version)
- [Choose the API shape](#choose-the-api-shape)
- [Application surface](#application-surface)
- [Data types](#data-types)
- [Nodes and node groups](#nodes-and-node-groups)
- [Preprocessing and decoding](#preprocessing-and-decoding)
- [GenAI](#genai)
- [Diagnostics and measurement](#diagnostics-and-measurement)
- [Python spellings](#python-spellings)

## Check the installed version

The installed headers and Python binding are the callable contract. They mark deprecated APIs,
and they differ between Core versions. Before a plan or code names a class, function, or option
field, find it in the installed Core:

- **C++:** `grep -rn <name> $SYSROOT/usr/include` in the Palette SDK, or under `/usr/include` on
  the DevKit.
- **Python:** `hasattr(pyneat, "<Name>")` for a class or enum, and `hasattr` on a constructed
  options object for a field. [Python import](validation.md#python-import) says what an import
  alone does not check.

List each name you could not find, and promise no behavior that depends on it. Core 0.6.2
lacks `OutputPlacement`, the RTSP input options `reconnect_interval_sec` and
`reconnect_attempts`, `Run::poll_source_event`, `SourceStatus`, and `PullError::source`.

## Choose the API shape

Classic models load a compiled model archive (`*_mpk.tar.gz`), not ONNX. GenAI models load a
deployed LLiMa model directory.

| The application | Use | Read |
|---|---|---|
| Supplies images or tensors and waits for each result | `Model::run(...)` | [Model](model.md) |
| Supplies inputs and pushes and pulls many of them | `Model::build(...)`, which returns a `Model::Runner` | [Model](model.md) |
| Lets Neat own a camera, file, or RTSP source, or chains several stages, streams, or models | `Graph`, whose `build(...)` returns a `Run` | [Graph topologies](graph-topologies.md), and the "Construct and configure", "Detection settings", and "Read outputs" sections of [Model](model.md) |
| Runs an LLM, VLM, or ASR model, or serves one over HTTP | `GenAIModel`, `VisionLanguageModel`, `ASRModel`, or `GenAIServer` | [GenAI](genai.md) |

C++ includes `<neat.h>`. Python imports `pyneat`, and `pyneat.genai` for GenAI.

In every shape, a long-running application handles `SIGINT`, `SIGTERM`, and `SIGHUP` by
setting a stop flag that every pull loop checks between pulls. It closes every `Run` and
`Model::Runner` on every exit path.

## Application surface

- Entry point and development loop: `include/neat.h`, `docs/develop-apps/development-workflow/index.md`
- Generated C++ and Python reference: `docs/reference/`
- `Model`, `Model::Options`, `Model::RouteOptions`, `Model::Runner`: `include/model/Model.h`,
  `docs/develop-apps/development-workflow/model.mdx`
- `Graph`, `GraphOptions`, `GraphLinkOptions`, validation, save and load:
  `include/pipeline/Graph.h`, `include/pipeline/GraphOptions.h`,
  `docs/develop-apps/development-workflow/graph.mdx`, and
  `docs/develop-apps/advanced-concepts/application-design/graphs.md` for branching and joining
- `Run`, `RunOptions`, `OutputMemory`, push and pull, close and drain:
  `include/pipeline/Run.h`, `docs/develop-apps/development-workflow/overview.mdx`,
  `docs/develop-apps/development-workflow/pipeline.mdx`

## Data types

- `Tensor`, `TensorList`, `TensorSpec`, dtype, layout, pixel formats, OpenCV and NumPy
  adapters: `include/pipeline/Tensor.h`, `TensorCore.h`, `TensorSpec.h`, `TensorTypes.h`,
  `docs/develop-apps/development-workflow/core_types.mdx`,
  `docs/develop-apps/advanced-concepts/data-model-contracts/data_formats.md`
- `Sample`, frame identity, and `Sample::attributes`: `include/pipeline/GraphOptions.h`,
  `docs/develop-apps/advanced-concepts/data-model-contracts/frame_attributes.md`
- Memory placement between stages:
  `docs/develop-apps/advanced-concepts/data-model-contracts/memory_model.md`
- Encoded media and payload types: `include/pipeline/EncodedSampleUtil.h`,
  `include/pipeline/PayloadType.h`, `include/pipeline/FormatSpec.h`

## Nodes and node groups

- Umbrella includes: `include/neat/nodes.h`, `include/neat/node_groups.h`,
  `docs/develop-apps/development-workflow/node.mdx`
- C++ namespaces: a node's factory is in `simaai::neat::nodes`, and its options struct and
  enums are in `simaai::neat`, such as `simaai::neat::SimaDecodeOptions`. A group and its
  options are both in `simaai::neat::nodes::groups`. Read the namespace from the header.
- `nodes::Input`, `nodes::Output`, `nodes::Queue`, and other common nodes:
  `include/nodes/io/Input.h`, `include/nodes/common/`
- Cameras, images, video, RTSP, HTTP, UDP, and `MetadataSender`: `include/nodes/io/`,
  `docs/reference/nodes/camera-input.mdx`, and
  `docs/develop-apps/advanced-concepts/application-design/`
- Node groups such as `RtspEncodedInput`, `RtspDecodedInput`, `VideoSender`, and
  `ImageInputGroup`: `include/nodes/groups/`
- `SimaDecode` and `SimaEncode` for H.264, H.265, JPEG, and MJPEG:
  `include/nodes/sima/SimaDecode.h`, `include/nodes/sima/SimaEncode.h`
- Other fixed-function nodes: `include/nodes/sima/`
- LiDAR voxelization and bird's-eye view: `docs/reference/lidar_bev_kernel_nodes.md`

## Preprocessing and decoding

- Preprocessing options: `include/model/PreprocessPlan.h`, `include/nodes/sima/Preproc.h`
- Box decoding and detection types: `include/pipeline/DetectionTypes.h`, `BoxDecodeType.h`,
  `BoxDecodeOptions.h`, `SuperPointTypes.h`, `FeatureTypes.h` (`decode_superpoint`),
  `include/nodes/sima/SimaBoxDecode.h`, `docs/reference/boxdecode_decode_types.md`

## GenAI

- `include/neat/genai.h`, `include/genai/`, and
  `docs/develop-apps/development-workflow/genai-model/` (`index.mdx`, `direct-api.mdx`,
  `genai-server.mdx`)

## Diagnostics and measurement

- Errors and graph reports: `include/pipeline/NeatError.h`, `GraphReport.h`, `ErrorCodes.h`,
  `docs/reference/error-codes.md`
- `Graph::validate`, `describe`, `describe_backend`, `save`, `load`: `include/pipeline/Graph.h`
- `Model::execution_plan`, `BenchmarkOptions`, `BenchmarkReport`: `include/model/Model.h`,
  `include/pipeline/ExecutionPlan.h`
- `Run::start_measurement`, `MeasureScope`, `MeasureReport`: `include/pipeline/Run.h`
- `TelemetryMonitor`: `include/pipeline/TelemetryMonitor.h`

## Python spellings

The references write a name in C++ unless it starts with `pyneat.` or stands in a Python code
block. A name with `::` is C++ and never valid Python. Convert it by these rules, and check
the result as [Check the installed version](#check-the-installed-version) says:

| C++ | Python |
|---|---|
| A class or enum, `GraphLinkOptions`, `RunPreset` | The same name on the module: `pyneat.GraphLinkOptions`, `pyneat.RunPreset` |
| An enum value, `GraphLinkPolicy::RealtimeLatestByStream` | The same value name after a dot: `pyneat.GraphLinkPolicy.RealtimeLatestByStream` |
| A nested class, `Model::Options`, `Model::RouteOptions`, `Model::Runner` | One joined name: `pyneat.ModelOptions`, `pyneat.ModelRouteOptions`, `pyneat.ModelRunner` |
| A field, `options.max_inflight_per_stream` | The same field name on the object |
| A static factory, `OutputOptions::EveryFrame(n)`, `VideoSenderOptions::Passthrough(codec)` | Snake case: `pyneat.OutputOptions.every_frame(n)`, `pyneat.VideoSenderOptions.passthrough(codec)` |
| A node or group factory, `nodes::Input`, `nodes::SimaDecode`, `nodes::groups::RtspEncodedInput`, `graphs::Combine` | Snake case in a submodule: `pyneat.nodes.input`, `pyneat.nodes.sima_decode`, `pyneat.groups.rtsp_encoded_input`, `pyneat.graphs.combine` |
| A method, `run.close_input()`, `graph.describe_backend()` | The same method name. Where the arguments or the return value differ, the reference gives both forms |

- A format field, such as `out_format`, takes a `pyneat.Format` value, such as
  `pyneat.Format.NV12`. A string raises `TypeError`.
- Use integer arithmetic where the C++ type is an integer. `send_metadata` takes
  `timestamp_ms` as an integer, so write `sample.pts_ns // 1_000_000`, not `/`.
- `python/src/module.cpp` is the binding source, and `docs/reference/pythonapi/` documents it
  when the installed docs include it.
- `python/pyneat/_wrappers.py` replaces `Model.run`, `Run.push`, and `ModelRunner.push` and adds
  the NumPy and DLPack helpers. Those calls take a list, so a bare `Tensor` or `Sample` raises
  `TypeError`: pass `[tensor]`.
