# SimaVoxelize

This page describes the newest Neat Core. The installed headers and Python binding decide: check each name as SKILL.md says. Reading order: Pitfalls first, then Options for the options you set.

Contents: [What it is](#what-it-is), [When to use it](#when-to-use-it), [Minimal example](#minimal-example), [Options](#options), [Language differences](#language-differences), [Pitfalls](#pitfalls), [Used in](#used-in), [Source](#source)

## What it is

`SimaVoxelize` is a node that turns one LiDAR sweep into PointPillars pillars. It assigns each point to a pillar, a vertical column of the bird's-eye-view grid. It adds each point's offsets from its pillar's mean and centre, and stores the pillars as the pillar feature network's input.

It takes one sample of two tensors, in order: FP32 `points` `[N, 4]` and INT32 `point_count` `[1]`. Only the first `point_count` points are read. It returns three tensors, in order. `decorated` `[1, M, T, 10]` holds the pillars as INT8 or BF16, with an `HWC` layout. INT32 `coordinates` `[M, 2]` holds each pillar's row and column, and INT32 `count` `[1]` the pillars filled.

## When to use it

Use it in front of a PointPillars pillar feature network compiled for `M` pillars of `T` points. The tensor that holds the pillar features on the grid, the canvas, comes after the pillar feature network. For a BF16 network, build it in your own code, as `pointpillars-lidar-detector` does: `SimaPillarScatter` rejects that network's output, see Pitfalls.

## Minimal example

C++

```cpp
neat::SimaVoxelizeOptions vox;
vox.voxel_size = {0.16F, 0.16F, 4.0F};
vox.point_cloud_range = {0.0F, -39.68F, -3.0F, 69.12F, 39.68F, 1.0F};
vox.output_dtype = neat::TensorDType::BFloat16;
vox.max_pillars = 12000;
vox.max_points_per_pillar = 32;
graph.add(neat::nodes::Input(input));  // payload Tensor and the tensor-set caps_override, see Pitfalls
graph.add(neat::nodes::SimaVoxelize(vox));
```

Python

```python
vox = pyneat.SimaVoxelizeOptions()
vox.voxel_size = [0.16, 0.16, 4.0]
vox.point_cloud_range = [0.0, -39.68, -3.0, 69.12, 39.68, 1.0]
vox.output_dtype = pyneat.TensorDType.BFloat16
vox.max_pillars, vox.max_points_per_pillar = 12000, 32
graph.add(pyneat.nodes.sima_voxelize(vox))
```

Complete flow: `pointpillars-lidar-detector` in the installed examples (C++)

## Options

`SimaVoxelizeOptions`

| Option | C++ | Python | Default | What it does | Why and when to change it |
|---|---|---|---|---|---|
| Voxel size | `voxel_size` | `voxel_size` | `{0, 0, 0}` | Metres per pillar in x, y and z. z must span the whole range, one vertical cell | Always set it to the model's training config, such as OpenPCDet's `VOXEL_SIZE` |
| Range | `point_cloud_range` | `point_cloud_range` | `{0, 0, 0, 0, 0, 0}` | `x_lo, y_lo, z_lo, x_hi, y_hi, z_hi` in metres. Points outside are dropped | Always set it to the model's `POINT_CLOUD_RANGE` |
| Output type | `output_dtype` | `output_dtype` | `TensorDType::Int8` | Element type of `decorated`: `Int8` or `BFloat16` | `BFloat16` for a pillar feature network compiled with 16-bit activations, such as `w16a16` |
| Quantization | `quantization` | `quantization` | identity | Scale and zero point of an INT8 `decorated` tensor | Set it to the INT8 network's input quantization. It must stay the identity for `BFloat16` |
| Pillars | `max_pillars` | `max_pillars` | `0` | Pillar capacity `M` | Always set it to the `M` the network was compiled for |
| Points per pillar | `max_points_per_pillar` | `max_points_per_pillar` | `0` | Point capacity `T` of a pillar | Always set it to the network's `T` |
| Target | `target` | `target` | `SimaKernelTarget::CPU` | Processor that runs the kernel, with no fallback. Neat Core 0.6.2 spells the targets `SimaKernelTarget::A65` and `EV74`, and its default is `A65` | Keep the CPU. On a DevKit with Neat Core 0.6.2, a KITTI scan of 3,103 BF16 pillars took 3.1 ms on the CPU and 8.5 ms on the DSP |

## Language differences

C++ adds the node with `nodes::SimaVoxelize(options)`, Python with `pyneat.nodes.sima_voxelize(options)`. The options have the same names in both.

## Pitfalls

- **The `Input` needs the tensor-set caps.** One sample carries both input tensors. The `Input` before `SimaVoxelize` therefore needs `payload_type = Tensor` and a tensor-set `caps_override`, as `pointpillars-lidar-detector` sets. The caps are `application/vnd.simaai.tensor, representation=(string)tensor-set, storage=(string)tensorbuffer`.
- **Pillars beyond `max_pillars` are dropped without a message.** `count` then equals `max_pillars`. A KITTI scan cropped to the front camera's view fills about 3,000 to 9,000 pillars of 12,000. A full 360-degree scan holds about six times as many points.
- **The fourth point channel is passed on unchanged.** Core calls it the sweep time offset, and KITTI files hold intensity there. `SimaVoxelize` copies it into the features as it is, so a model trained on intensity reads intensity.
- **A model's `Input` refuses the pillars in CPU memory.** On a DevKit with Neat Core 0.6.2, pushing them into the pillar feature network's graph failed. The error was `[runtime.element_failed] InputStream::try_push_message: CPU-backed Tensor pushed into a device-visible EV74/DMS route`. Fix on Neat Core newer than 0.6.2: give the voxelize graph's `Output` `placement = OutputPlacement::DSP`, see [Output](../outputs/output-node.md). The pillars then go in with no copy. On a DevKit, voxelize plus the pillar feature network took 6.0 ms for a KITTI scan of 3,103 pillars. Neat Core 0.6.2 has no `OutputPlacement`. Fix on it: copy the first `count` rows of `decorated` into a `Tensor::from_vector` tensor and push that. Its default memory is DSP.
- **Build the pillar feature network's run from a `SimaVoxelize` output.** Core refuses a pushed tensor whose shape or layout differs from the run's build tensor, with `tensor changes are not supported`. `decorated` has an `HWC` layout, and a `Tensor::from_vector` tensor an `Unknown` one. A run built from the output of a voxelize run of zero points takes every later output. On Neat Core 0.6.2 with the DSP target, Core reported the pushed pillars as `[12000, 32, 10]` with an `HWC` layout. On Neat Core newer than 0.6.2 with the CPU target and DSP placement, `decorated` was `[1, 12000, 32, 10]` with an `HWC` layout.
- **`SimaPillarScatter` rejects a BF16 pillar feature network's output.** On a DevKit, a graph of `Input` → `SimaPillarScatter` → `Output` fed with the network's MLA output failed at `build`. It failed on the CPU and DSP targets, with Neat Core 0.6.2 and newer. The error was `[misconfig.pipeline_shape] Graph::build(input): contract compilation failed`, with `SimaPillarScatter: ingress requires typed single-plane tensors; detessellate image/tile inputs first`. The same graph built and ran with a BF16 tensor made by `Tensor::from_vector`. Fix: scatter the features in your own code. Each pillar's row of features goes to its `coordinates` cell of a zeroed canvas, as `pointpillars-lidar-detector` does in `utils/pillars.h`.
- **`SimaVoxelize` and the pillar feature network in one graph lose the coordinates.** On Neat Core 0.6.2 they built and ran together, but the graph's output held only the features. The scatter needs `coordinates` and `count`, so keep `SimaVoxelize` in its own graph.

## Used in

- `pointpillars-lidar-detector` in the installed examples: BF16 pillars on the CPU target, in DSP memory for the pillar feature network

## Source

- C++ header: `include/nodes/sima/SimaVoxelize.h` (`SimaVoxelizeOptions`, `nodes::SimaVoxelize`), `include/nodes/sima/SimaKernelTypes.h` (`SimaKernelTarget`, `SimaKernelQuantization`)
- Python binding: `python/src/module.cpp`, `SimaVoxelizeOptions` and `nodes.sima_voxelize`
