# PointPillars LiDAR Detector

## Metadata

| Field | Value |
| --- | --- |
| Category | 3d-object-detection |
| Difficulty | Advanced |
| Tags | pointpillars, lidar, point-cloud, 3d-detection, kitti, folder-inference |
| Languages | C++ |
| Status | experimental |
| Binary Name | pointpillars-lidar-detector |
| Model | pointpillars (w16a16) |

## Concept

Finds cars, pedestrians, and cyclists in LiDAR point clouds with PointPillars, and saves each frame's 3D boxes as JSON and a bird's-eye-view image.

![pointpillars-lidar-detector graph topology](../../../portal/assets/examples/3d-object-detection/pointpillars-lidar-detector/topology.svg)

- PointPillars comes as two model packages. The pillar feature network encodes the points of each pillar, a 0.16 m column of space. The backbone finds boxes on a bird's-eye-view grid of those features. The step between them is not a neural network, so the application runs three graphs and moves the data between them.
- The application reads each `.bin` file into the input tensor and runs the `SimaVoxelize` graph on it. `SimaVoxelize` groups the points into at most 12,000 pillars of at most 32 points each. It adds the offsets PointPillars needs to each point. It drops points outside x 0 to 69.12 m, y -39.68 to 39.68 m, and z -3 to 1 m.
- The voxelize graph's `Output` places the pillars in DSP memory, so the pillar feature network's `Input` takes them with no copy. Both models take and return BF16 tensors.
- The application scatters each pillar's 64 features to the pillar's cell of a 496 x 432 canvas (in `src/cpp/utils/pillars.h`). It clears only the cells of the previous frame, not the whole 27 MB canvas.
- Neat's `SimaCenterHeadDecode` decodes center heads, and PointPillars has an anchor head. The application therefore decodes the backbone's three heads on the CPU (in `src/cpp/utils/anchor_head.h`). It keeps anchors that reach `inference.min_score`, moves and turns each one by its box and direction heads, and removes overlapping boxes in the bird's-eye view.
- For each point cloud, the application writes `<frame>.json` with the boxes and `<frame>.png` with the bird's-eye view (`src/cpp/utils/bev_image.h`) to `output.dir`.

## Preview

![PointPillars LiDAR detector preview](../../../portal/assets/examples/3d-object-detection/pointpillars-lidar-detector/image.png)

The preview is the application's image of a synthetic street scan with five cars, in which it finds four. The KITTI license keeps real KITTI scans and images made from them out of this repository.

## Prerequisites

- Neat Core newer than 0.6.2, which `sima-cli neat install apps` offers. The example uses `OutputPlacement`, which 0.6.2 lacks.
- `sima-cli` ([documentation](https://developer.sima.ai/software/tools/sima-cli/)) on the Modalix DevKit, or in a Neat SDK container paired with it.
- The two PointPillars model packages you compiled, as [Prepare the Model](#prepare-the-model) describes.
- LiDAR point clouds as KITTI `.bin` files, as [Prepare the Point Clouds](#prepare-the-point-clouds) says.

## Install Apps

Install on the Modalix DevKit, or under `/workspace` in a Neat SDK container paired with it. Only the example itself must run on the DevKit. `sima-cli neat install apps` also offers to install the compatible Neat Library and Insight, and skips them when they are up to date. To keep the Neat Library and Insight you have without being asked, run the install as `NEAT_APPS_SKIP_DEPENDENCIES=1 sima-cli neat install apps`. See [Install Apps](https://github.com/sima-neat/apps/blob/main/README.md#install-apps).

Install the latest Neat Apps runtime and enter the installed bundle:

```bash
sima-cli neat install apps
cd prebuilt-apps
APP_DIR=examples/3d-object-detection/pointpillars-lidar-detector
```

Run the remaining commands from `prebuilt-apps/`.

## Prepare the Model

The available PointPillars weights were trained on the [KITTI dataset](https://www.cvlibs.net/datasets/kitti/), whose license, [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/), allows only non-commercial use. SiMa.ai therefore publishes no compiled PointPillars package, and the model browser does not offer one for download. To run this example, compile the model from its recipe in the [models repository](https://github.com/sima-neat/models/tree/main/models/pointpillars). Use a machine with the Model Compiler, such as the Neat SDK. Review the license terms to confirm that they permit your intended use.

Follow [Getting started](https://github.com/sima-neat/models/blob/main/docs/getting-started.md) in the models repository with model ID `pointpillars` and build profile `w16a16`. That guide converts the checkpoint to ONNX and compiles it into model packages. The recipe has two components, `pfn` and `backbone`, and writes one package for each. `w16a16` declares no calibration dataset, so the build needs only the public checkpoint the recipe pins and no SiMa.ai access.

The compile writes `build/pointpillars/w16a16/pfn/pointpillars_w16a16_pfn_mpk.tar.gz` and `build/pointpillars/w16a16/backbone/pointpillars_w16a16_backbone_mpk.tar.gz`.

Both packages take and return BF16 tensors in NHWC layout. The application reads only `w16a16` packages, because it writes and reads BF16 tensors.

If you compiled the model on another machine, copy both packages to the DevKit first, for example with `scp build/pointpillars/w16a16/*/pointpillars_w16a16_*_mpk.tar.gz <user>@<devkit-ip>:<path>/`.

Then copy the files into `models/pointpillars/w16a16/` under `prebuilt-apps/`. In the commands below, `<path>` is the folder on the DevKit that holds both packages. From `prebuilt-apps/`:

```bash
mkdir -p models/pointpillars/w16a16
cp <path>/pointpillars_w16a16_pfn_mpk.tar.gz models/pointpillars/w16a16/
cp <path>/pointpillars_w16a16_backbone_mpk.tar.gz models/pointpillars/w16a16/
```

The packaged config already points to both files. A relative `path` in a `model` entry starts at the config file. From `${APP_DIR}/src/common/`, `../../../../../models/` is `prebuilt-apps/models/`.

## Prepare the Point Clouds

The example reads every `.bin` file in one folder, in file-name order. Each file holds float32 x, y, z, and intensity per point, as KITTI's Velodyne files do. x points forward, y left, and z up, in metres, with the sensor 1.73 m above the road.

The model was trained on KITTI scans cropped to the front camera's field of view. Crop your scans the same way. The KITTI 3D object benchmark at [cvlibs.net](https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=3d) offers the Velodyne point clouds and the camera calibration after registration. Keep the points that the calibration projects into image 2, as OpenPCDet's KITTI loader does. A cropped KITTI scan holds about 20,000 points and 3,000 to 9,000 pillars. A frame that reports 12,000 pillars has more, and the application drops the pillars beyond 12,000.

Copy the files into `point-clouds/` under `prebuilt-apps/`, the folder the packaged config reads:

```bash
mkdir -p point-clouds
cp <path>/*.bin point-clouds/
```

## Configure

Open `${APP_DIR}/src/common/config.yaml`. The packaged values work as they are. A relative path in `input.source`, `output.dir`, or `labels` starts at the working directory, `prebuilt-apps/`.

- `input.source`: the folder of `.bin` files, `point-clouds` as packaged.
- `output.dir`: the folder for the results, `sandbox/pointpillars-lidar-detector` as packaged.
- `inference.min_score`: the lowest score a box needs, `0.30` as packaged.
- `inference.nms_iou`: the bird's-eye-view overlap above which the weaker of two boxes is dropped, `0.01` as packaged.
- `inference.max_detections`: the most boxes kept per frame, best first, `500` as packaged.

## Run

### C++

```bash
./${APP_DIR}/src/cpp/pre-built/pointpillars-lidar-detector \
  --config ${APP_DIR}/src/common/config.yaml
```

## Expected Result

The application prints one line per point cloud. Each line gives the boxes, the pillars, and the time from points to boxes in each step. At the end it prints the mean time. On 10 cropped KITTI scans, renamed `scan_0.bin` to `scan_9.bin`, it prints:

```text
[1/10] scan_0.bin: 1 box, 3384 pillars, points to boxes 42.3 ms (voxelize 9.8, pfn 3.5, scatter 3.8, backbone 17.2, decode 8.0)
[2/10] scan_1.bin: 3 boxes, 6815 pillars, points to boxes 43.2 ms (voxelize 10.8, pfn 3.2, scatter 4.1, backbone 17.0, decode 8.1)
...
[10/10] scan_9.bin: 2 boxes, 7312 pillars, points to boxes 39.9 ms (voxelize 5.8, pfn 3.6, scatter 4.3, backbone 17.8, decode 8.4)
Done: 10 point clouds, mean points to boxes 42.6 ms
```

These times are slower than the ones in [Performance](#performance), because every frame of a 10-scan run is in the warm-up that Performance describes. `output.dir` then holds `<frame>.json` and `<frame>.png` for each `<frame>.bin`. Each JSON file lists the boxes, best first:

```json
{
 "detections": [
  {
   "box_xyz_lwh_yaw": [
    34.8418,
    -3.1259,
    -1.4296,
    4.0003,
    1.5729,
    1.4709,
    6.3257
   ],
   "label": "Car",
   "score": 0.85
  },
  {
   "box_xyz_lwh_yaw": [
    15.8542,
    3.6849,
    -1.0393,
    1.6942,
    0.5334,
    1.7455,
    3.062
   ],
   "label": "Cyclist",
   "score": 0.3513
  }
 ],
 "frame": "scan_2",
 "pillars": 3103,
 "points": 20210
}
```

`box_xyz_lwh_yaw` holds the box centre x, y, and z, then its length, width, and height, all in metres. Its last value is the yaw in radians, in the LiDAR frame. The PNG shows the scan from above, with x pointing up and 0.1 m per pixel. The points are shaded by height, and each box has its class color, a heading line, and its score.

## Performance

Measured on a Modalix DevKit with the MLA at 1 GHz and no other workload, over 300 cropped KITTI scans (the 10 scans 30 times):

| Step | Mean time |
| --- | --- |
| Voxelize | 5.2 ms |
| Pillar feature network | 2.1 ms |
| Scatter | 3.3 ms |
| Backbone | 15.9 ms |
| Decode and NMS | 4.5 ms |
| Points to boxes | 30.9 ms (p95 31.5 ms) |

The mean includes a warm-up. In each run, the first 11 frames take 35 to 43 ms, because voxelize and decode run up to twice as long. From the 12th frame on, every step settles at the times above, and the mean without the first 20 frames is 30.6 ms. The CPU clock stays at 1.4 GHz throughout, and the cause of the warm-up is not known. Writing the JSON and PNG files is not part of these times.

The detections match the original FP32 model's. On 10 KITTI scans, 38 of the original model's 39 boxes at 0.30 or more are found. Each has the same class, a centre within 5 cm, a size within 0.05 m, and a yaw within 0.05 rad. The one missed car scores 0.3010 in the original model and just under 0.30 here, because BF16 moves scores by up to 0.02.

## Troubleshooting

- `point-cloud folder does not exist: <folder>`: `input.source` names no folder. A relative path starts at the working directory, so run from `prebuilt-apps/`.
- `no .bin files in <folder>`: the folder holds no `.bin` file.
- `<file>: <bytes> bytes is not a whole number of float32 x, y, z, intensity points`: the file is not a KITTI `.bin` file, or it is cut short.
- `<file>: <count> points, more than the 262144 one frame may hold`: crop the scan, as [Prepare the Point Clouds](#prepare-the-point-clouds) says.
- `a backbone output is <tensor>, not a head of <n> channels`: the backbone package is not the `w16a16` `backbone` package that [Prepare the Model](#prepare-the-model) compiles.
- `the backbone package returns <n> outputs, not the class, box, and direction heads`: the same cause.
- If every frame reports 12,000 pillars and finds few boxes, the scans are not cropped to the camera's field of view.

## Source Files

- C++ reference source: `src/cpp/main.cpp`, `src/cpp/utils/pillars.h`, `src/cpp/utils/anchor_head.h`, and `src/cpp/utils/bev_image.h`
- Shared config: `src/common/config.yaml`
- Class names: `support/labels/kitti3.txt` at the root of the installed bundle
- Helpers the examples share: `support/cpp/sima_examples/` at the root of the installed bundle, as reference source.

The packaged C++ source is an implementation reference. Run the executable under `src/cpp/pre-built/`. The installed bundle does not include CMake files.

## Development From Source

To modify, compile, or test this example, use the [Apps contributor workflow](https://github.com/sima-neat/apps/blob/main/CONTRIBUTING.md). In a Neat SDK container with Neat Core newer than 0.6.2, `./build.sh` at the repository root builds this example with the others.
