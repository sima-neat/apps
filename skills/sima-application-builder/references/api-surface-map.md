# API Surface Map

Where each public API lives in Core source of the installed version. Paths are relative to the
source root. The installed headers are the callable contract and mark deprecated APIs.
Before you build, find every class, function, and option field the planned code names in its
header or binding. List each one that could not be found.

## Choose the API shape

Classic models load a compiled model archive (`*_mpk.tar.gz`), not ONNX. GenAI models load a
deployed LLiMa model directory.

| The application | Use | Read |
|---|---|---|
| Supplies images or tensors and waits for each result | `Model::run(...)` | [Model](model.md) |
| Supplies inputs and pushes and pulls many of them | `Model::build(...)`, which returns a `Model::Runner` | [Model](model.md) |
| Lets Neat own a camera, file, or RTSP source, or chains several stages, streams, or models | `Graph`, whose `build(...)` returns a `Run` | [Graph topologies](graph-topologies.md), and the "Construct and configure", "Detection settings", and "Read outputs" sections of [Model](model.md) |
| Runs an LLM, VLM, or ASR model, or serves one over HTTP | `GenAIModel`, `VisionLanguageModel`, `ASRModel`, or `GenAIServer` | [GenAI](genai.md) |

The shape is chosen when the artifact type and the owner of the input are known and one row
is chosen. The owner is the application or the `Graph`.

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
  `include/nodes/sima/SimaBoxDecode.h`,
  `docs/reference/boxdecode_decode_types.md`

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

## Python

Python spells functions in snake case (`pyneat.nodes.input`,
`pyneat.groups.rtsp_encoded_input`), and names `Model::Options` and `Model::Runner`
`pyneat.ModelOptions` and `pyneat.ModelRunner`.

Python bindings follow the C++ concepts, but names and helper methods can differ.
`python/src/module.cpp` is the binding source, and `docs/reference/pythonapi/` documents it
when the installed docs include it. `python/pyneat/_wrappers.py` replaces `Model.run`,
`Run.push`, and `ModelRunner.push` and adds the NumPy and DLPack helpers. Those calls take a
list, so a bare `Tensor` or `Sample` raises `TypeError`: pass `[tensor]`.
