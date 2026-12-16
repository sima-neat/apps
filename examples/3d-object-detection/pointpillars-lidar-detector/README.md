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
| Model | pointpillars |

## Concept

Finds cars, pedestrians, and cyclists in LiDAR point clouds with PointPillars, and saves each frame's 3D boxes as JSON and a bird's-eye-view image.

![pointpillars-lidar-detector graph topology](../../../portal/assets/examples/3d-object-detection/pointpillars-lidar-detector/topology.svg)

- PointPillars comes as two model packages. The pillar feature network encodes the points of each pillar, a 0.16 m column of space. The backbone finds boxes on a bird's-eye-view grid of those features. A step on the CPU between them is not a neural network, so the application runs three graphs and moves the data between them.
- The application reads each `.bin` file and runs the `SimaVoxelize` graph on it. `SimaVoxelize` groups the points into at most 12,000 pillars of at most 32 points each, and adds the offsets PointPillars needs to each point. It drops points outside x 0 to 69.12 m, y -39.68 to 39.68 m, and z -3 to 1 m.
- `SimaVoxelize` returns its pillars in CPU memory, which a model's `Input` refuses. The application therefore copies them into the pillar feature network's input tensor (Core gap).
- Both models run only their MLA stage (`inference_terminal.mla_only`), with BF16 tensors in and out. The application writes and reads BF16 itself, so neither package runs its FP32 conversion stages.
- The application scatters each pillar's 64 features to the pillar's cell of a 496 x 432 canvas (in `src/cpp/utils/pillars.h`). It clears only the cells of the previous frame, not the whole 27 MB canvas.
- Neat has no box decoder for PointPillars, so the application decodes the backbone's three heads on the CPU (in `src/cpp/utils/anchor_head.h`). It keeps anchors that reach `inference.min_score`, moves and turns each one by its box and direction heads, and removes overlapping boxes in the bird's-eye view.
- For each point cloud, the application writes `<frame>.json` with the boxes and `<frame>.png` with the bird's-eye view (`src/cpp/utils/bev_image.h`) to `output.dir`.

## Preview

![PointPillars LiDAR detector preview](../../../portal/assets/examples/3d-object-detection/pointpillars-lidar-detector/image.png)

The preview is a synthetic scan of a street, drawn the way the application draws a frame, with the objects of the scene as boxes. The KITTI license keeps real KITTI frames and images made from them out of this repository.

## Prerequisites

- `sima-cli` ([documentation](https://developer.sima.ai/software/tools/sima-cli/)) on the Modalix DevKit, or in a Neat SDK container paired with it.
- The two PointPillars model packages, as [Prepare the Model](#prepare-the-model) says.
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

The model browser offers no PointPillars package. The available PointPillars weights were trained on the KITTI dataset, whose license allows only non-commercial use, so SiMa.ai publishes no compiled package of them. You supply the two packages yourself.

The example needs PointPillars from OpenPCDet's `tools/cfgs/kitti_models/pointpillar.yaml`, split into two networks and compiled with the Model Compiler as `w16a16`:

| Package | Network | Input | Outputs |
| --- | --- | --- | --- |
| `pointpillars_pfn_w16a16_mpk.tar.gz` | Pillar feature network | 12,000 pillars x 32 points x 10 features | 64 features per pillar |
| `pointpillars_backbone_w16a16_mpk.tar.gz` | Backbone and anchor head | the 496 x 432 x 64 canvas | class scores, boxes, and directions on a 248 x 216 grid |

If you have the packages on another machine, copy them to the DevKit first, for example with `scp pointpillars_*_w16a16_mpk.tar.gz <user>@<devkit-ip>:<path>/`. Then copy them into `models/pointpillars/w16a16/` under `prebuilt-apps/`. In the commands below, `<path>` is the folder on the DevKit that holds them:

```bash
mkdir -p models/pointpillars/w16a16
cp <path>/pointpillars_pfn_w16a16_mpk.tar.gz models/pointpillars/w16a16/
cp <path>/pointpillars_backbone_w16a16_mpk.tar.gz models/pointpillars/w16a16/
```

The packaged config already points to both files. A relative `path` in a `model` entry starts at the config file. From `${APP_DIR}/src/common/`, `../../../../../models/` is `prebuilt-apps/models/`.

## Prepare the Point Clouds

The example reads every `.bin` file in one folder, in file-name order. Each file holds float32 x, y, z, and intensity per point in the LiDAR frame, as KITTI's Velodyne files do: x points forward, y left, and z up, in metres, with the sensor 1.73 m above the road.

The model was trained on KITTI scans cropped to the front camera's field of view. Crop your scans the same way. The KITTI 3D object benchmark at [cvlibs.net](https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=3d) offers the Velodyne point clouds and the camera calibration after registration. Keep the points that the calibration projects into image 2, as OpenPCDet's KITTI loader does. A cropped KITTI scan holds about 20,000 points and 3,000 to 9,000 pillars. A frame that reports 12,000 pillars has more, and the application drops the pillars beyond 12,000.

Copy the files into a folder under `prebuilt-apps/`, such as `point-clouds/`:

```bash
mkdir -p point-clouds
cp <path>/*.bin point-clouds/
```

## Configure

Open `${APP_DIR}/src/common/config.yaml`. Set:

- `input.source`: the folder of `.bin` files, such as `point-clouds`. A relative path starts at the working directory.

The other keys can stay as shipped:

- `output.dir`: the folder for the results, `sandbox/pointpillars-lidar-detector` as shipped.
- `inference.min_score`: the lowest score a box needs, `0.30` as shipped.

## Run

### C++

```bash
./${APP_DIR}/src/cpp/pre-built/pointpillars-lidar-detector \
  --config ${APP_DIR}/src/common/config.yaml
```

## Expected Result

The application prints one line per point cloud: the boxes it found, the pillars it filled, and the time from points to boxes in each step. At the end it prints the mean time. On 10 cropped KITTI scans, it prints:

```text
[1/10] 000000.bin: 1 boxes, 3384 pillars, points to boxes 38.3 ms (voxelize 7.9, pfn 2.6, scatter 3.9, backbone 17.7, decode 6.2)
[2/10] 000001.bin: 3 boxes, 6815 pillars, points to boxes 36.6 ms (voxelize 7.1, pfn 2.3, scatter 4.1, backbone 16.9, decode 6.3)
...
[10/10] 000009.bin: 2 boxes, 7312 pillars, points to boxes 37.4 ms (voxelize 8.1, pfn 2.2, scatter 4.1, backbone 16.9, decode 6.1)
Done: 10 point clouds, mean points to boxes 36.9 ms
```

`output.dir` then holds `<frame>.json` and `<frame>.png` for each `<frame>.bin`. Each JSON file lists the boxes, best first:

```json
{
 "detections": [
  {
   "box_xyz_lwh_yaw": [34.8418, -3.1259, -1.4296, 4.0003, 1.5729, 1.4709, 6.3257],
   "label": "Car",
   "score": 0.85
  }
 ],
 "frame": "000002",
 "pillars": 3103,
 "points": 20210
}
```

`box_xyz_lwh_yaw` holds the box centre x, y, and z, its length, width, and height, all in metres, and its yaw in radians, in the LiDAR frame. The PNG shows the scan from above, with x pointing up, 0.1 m per pixel, the points shaded by height, and each box in its class color with a heading line and its score.

## Performance

Measured on a Modalix DevKit with Neat Core 0.6.2 and no other workload, over 300 cropped KITTI scans (the 10 scans 30 times):

| Step | Mean time |
| --- | --- |
| Voxelize, with the copy to device memory | 5.7 ms |
| Pillar feature network | 2.0 ms |
| Scatter | 3.4 ms |
| Backbone | 15.9 ms |
| Decode and NMS | 2.7 ms |
| Points to boxes | 29.7 ms (p95 30.3 ms) |

The first ten or so frames after the start take about 37 ms. The 300 scans took 20.9 s in all, including loading the models, reading the files, and writing the JSON and PNG files.

The detections match the original FP32 model's. On 10 KITTI scans, 38 of the 39 boxes that the original model scores 0.30 or more are found with the same class and a centre within 5 cm, 6 mm on average. The one missed car scores 0.2983 here and 0.3010 in the original model, because BF16 moves scores by up to 0.02.

## Troubleshooting

- `<config> has unset values: input.source = <point-cloud-folder>`: set `input.source` to your folder of `.bin` files.
- `point-cloud folder does not exist: <folder>`: `input.source` names no folder. A relative path starts at the working directory, so run from `prebuilt-apps/`.
- `no .bin files in <folder>`: the folder holds no `.bin` file.
- `<file>: <bytes> bytes is not a whole number of float32 x, y, z, intensity points`: the file is not a KITTI `.bin` file, or it is cut short.
- `<file>: <count> points, more than the 262144 one frame may hold`: crop the scan, as [Prepare the Point Clouds](#prepare-the-point-clouds) says.
- `the backbone package has no output with <n> channels`: the backbone package is not the one the table in [Prepare the Model](#prepare-the-model) describes.
- If every frame reports 12,000 pillars and finds few boxes, the scans are not cropped to the camera's field of view.

## Source Files

- C++ reference source: `src/cpp/main.cpp`, `src/cpp/utils/pillars.h`, `src/cpp/utils/anchor_head.h`, and `src/cpp/utils/bev_image.h`
- Shared config: `src/common/config.yaml`
- Class names: `support/labels/kitti3.txt` at the root of the installed bundle
- Helpers the examples share: `support/cpp/sima_examples/` at the root of the installed bundle, as reference source.

The packaged C++ source is an implementation reference. Run the executable under `src/cpp/pre-built/`. The installed bundle does not include CMake files.

## Development From Source

To modify, compile, or test this example, use the [Apps contributor workflow](https://github.com/sima-neat/apps/blob/main/CONTRIBUTING.md).
