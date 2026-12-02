# MIPI Multi-Model

## Metadata

| Field | Value |
| --- | --- |
| Category | benchmarking |
| Difficulty | Intermediate |
| Tags | camera, mipi, zero-copy, insight, yolo26, ssd, pose, segmentation, classification, depth |
| Languages | C++, Python |
| Status | stable |
| Binary Name | mipi-multi-model |
| Model | YOLO26, SSD-MobileNet V2, ResNet-50, MiDaS |

## Concept

Runs one detection, segmentation, pose, classification, or depth model on a MIPI camera. Insight shows the video with each box, outline, or skeleton, and classification and depth results print.

```text
How does a frame move through mipi-multi-model?

╭┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄╮
┆ RUN                                                             ┆
┆  ┌──────────────────────┐  NV12 frames     ┌──────────────────┐ ┆
┆  │ CameraInput          │─────────────────►│ VideoSender      │──────┐
┆  └──────────────────────┘  every frame     └──────────────────┘ ┆    │
┆             │ NV12, latest frame                                ┆    │ video
┆             ▼                                                   ┆    │
┆  ┌──────────────────────┐                                       ┆    │
┆  │ Model                │                                       ┆    │
┆  └──────────────────────┘                                       ┆    │
┆             │ result tensors                                    ┆    │
┆             ▼                                                   ┆    │
┆  ┌──────────────────────┐                                       ┆    │
┆  │ Output "results"     │                                       ┆    │
┆  └──────────────────────┘                                       ┆    │
╰┄┄┄┄┄┄┄┄┄┄┄┄┄│┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄╯    │
              ▼ pull                                                   ▼
   ┌──────────────────────┐   results as JSON                   ┌──────────────┐
   │ MetadataSender       │────────────────────────────────────►│ Insight      │
   └──────────────────────┘                                     └──────────────┘
```

- One process runs one `Model`, the one that `model.id` and `model.path` in the config select. `model.id` also selects the model's preprocessing and the decode of its results.
- `CameraInput` reads the camera mode that `input.width`, `input.height`, and `input.fps` set, as NV12 frames. The model reads the camera's frames by the camera's buffer name, without a copy. Core stops the run on a frame it would have to copy.
- The link into the `Model` passes only the latest frame, so the model never works on a stale one. A model slower than the camera still slows the camera, and the video with it, to the model's rate.
- The link to `VideoSender` is plain, so Insight receives every frame the camera delivers and each result has its frame. `VideoSender` encodes the frames as H.264 at the camera's frame rate.
- The application pulls `results` and, for `yolo26`, `yolo26-seg`, `yolo26-pose`, and `ssd-mobilenet-v2`, sends each result's boxes, outlines, or skeletons on `MetadataSender`.
- For `resnet-50` and `midas-small`, the application prints one result at most once per second instead of sending it. Insight has no depth message, and this application sends no classification message; it prints the top class instead.

## Preview

![MIPI multi-model preview](../../../portal/assets/examples/benchmarking/mipi-multi-model/image.png)

## Prerequisites

- [`sima-cli` 2.1.20 or newer](https://developer.sima.ai/software/tools/sima-cli/), the first release that downloads from the model browser by default, on the Modalix DevKit, or in a Neat SDK container paired with it.
- A MIPI camera that the installed platform supports, connected to the DevKit. With more than one MIPI camera connected, the application uses libcamera's default camera.
- An [Insight](https://developer.sima.ai/software/tools/insight/) URL reachable from the DevKit.

On the DevKit, confirm that libcamera sees the camera:

```bash
cam -l
```

## Install Apps

Install on the Modalix DevKit, or under `/workspace` in a Neat SDK container paired with it. Only the example itself must run on the DevKit. `sima-cli neat install apps` also offers to install the compatible Neat Library and Insight, and skips them when they are up to date. To keep the Neat Library and Insight you have without being asked, run the install as `NEAT_APPS_SKIP_DEPENDENCIES=1 sima-cli neat install apps`. See [Install Apps](https://github.com/sima-neat/apps/blob/main/README.md#install-apps).

Install the latest Neat Apps runtime and enter the installed bundle:

```bash
sima-cli neat install apps
cd prebuilt-apps
APP_DIR=examples/benchmarking/mipi-multi-model
```

Run the remaining commands from `prebuilt-apps/`.

## Prepare the Model

`model.id` in the config names the model's task and decode, and `model.path` names its package. The packaged config selects `yolo26`. Set the two keys, and `model.labels`, to one row of this table:

| `model.id` | Task | Source | `model.path` | `model.labels` |
| --- | --- | --- | --- | --- |
| `yolo26` | YOLO26n object detection | Model browser `yolo26n`, variant `w8a8` | `../../../../../models/yolo26n/w8a8/yolo26n_w8a8_mpk.tar.gz` | `support/labels/coco80.txt` |
| `yolo26-seg` | YOLO26n instance segmentation | Model browser `yolo26n_seg`, variant `w16a16` | `../../../../../models/yolo26n_seg/w16a16/yolo26n_seg_w16a16_mpk.tar.gz` | `support/labels/coco80.txt` |
| `yolo26-pose` | YOLO26n pose estimation | Model browser `yolo26n_pose`, variant `w16a16` | `../../../../../models/yolo26n_pose/w16a16/yolo26n_pose_w16a16_mpk.tar.gz` | none |
| `ssd-mobilenet-v2` | SSD-MobileNet V2 object detection | Model Zoo `ssd_mobilenet_v2_modalix_int8_tess_mla_mpk.tar.gz` | `../../../../../models/ssd_mobilenet_v2_modalix_int8_tess_mla_mpk.tar.gz` | `support/labels/coco91.txt` |
| `resnet-50` | ResNet-50 classification | Model browser `resnet_50`, variant `w8a8` | `../../../../../models/resnet_50/w8a8/resnet_50_w8a8_mpk.tar.gz` | none |
| `midas-small` | MiDaS v2.1 Small depth | Model Zoo `midas_v21_small_256_mpk.tar.gz` | `../../../../../models/midas_v21_small_256_mpk.tar.gz` | none |

A relative `model.path` starts at the config file, and `../../../../../models/` from `${APP_DIR}/src/common/` is `prebuilt-apps/models/`. A relative `model.labels` starts at the working directory, `prebuilt-apps/`.

Download the packages of the models you plan to run into `models/`. The [model browser](https://developer.sima.ai/models/) models download with `sima-cli` 2.1.20 or newer as a ZIP file with the model package and its license. Unpack each one:

```bash
sima-cli models download --id yolo26n --variant w8a8
unzip -o models/yolo26n/w8a8/yolo26n_w8a8_default.zip -d models/yolo26n/w8a8
sima-cli models download --id yolo26n_pose --variant w16a16
unzip -o models/yolo26n_pose/w16a16/yolo26n_pose_w16a16_default.zip -d models/yolo26n_pose/w16a16
sima-cli models download --id yolo26n_seg --variant w16a16
unzip -o models/yolo26n_seg/w16a16/yolo26n_seg_w16a16_default.zip -d models/yolo26n_seg/w16a16
sima-cli models download --id resnet_50 --variant w8a8
unzip -o models/resnet_50/w8a8/resnet_50_w8a8_default.zip -d models/resnet_50/w8a8
```

`unzip` puts each model package, such as `models/yolo26n/w8a8/yolo26n_w8a8_mpk.tar.gz`, next to its ZIP file. The application reads only the `.tar.gz` file.

SSD-MobileNet V2 and MiDaS are not in the model browser yet. Download them from the Model Zoo release below, which can differ from the installed platform version:

```bash
export MODELZOO_VERSION="3.0.0"
mkdir -p models
cd models
sima-cli download "https://docs.sima.ai/pkg_downloads/SDK${MODELZOO_VERSION}/models/modalix/midas_v21_small_256_mpk.tar.gz"
sima-cli download \
  "https://docs.sima.ai/pkg_downloads/SDK${MODELZOO_VERSION}/models/modalix/ssd_mobilenet_v2_modalix_int8_tess_mla_mpk.tar.gz"
cd ..
```

## Prepare Insight

[Insight](https://developer.sima.ai/software/tools/insight/) shows the video and the results. Use the host and UDP ports that `neat` reports for the output settings. Use a host the DevKit can reach, not `localhost`.

## Configure

Open `${APP_DIR}/src/common/config.yaml` and set:

- `model.id`, `model.path`, and `model.labels`: one row of the table in Prepare the Model.
- `input.width`, `input.height`, and `input.fps`: one of the camera's modes. The packaged config sets 1920x1080 at 30 FPS.
- `inference.frames`: `0` runs until you stop the application. A positive number stops it after that many results.
- `inference.min_score`, `inference.nms_iou`, and `inference.max_detections`: the values for the chosen `model.id` from the table below.
- `output.insight.host`: the Insight host.
- `output.insight.video_port_base` and `output.insight.metadata_port_base`: the Insight video and metadata ports.

| `model.id` | `inference.min_score` | `inference.nms_iou` | `inference.max_detections` |
| --- | ---: | ---: | ---: |
| `yolo26` | 0.55 | 0.45 | 50 |
| `yolo26-seg` | 0.55 | 0.60 | 50 |
| `yolo26-pose` | 0.30 | 0.60 | 50 |
| `ssd-mobilenet-v2` | 0.55 | 0.60 | 100 |
| `resnet-50`, `midas-small` | not read | not read | not read |

The application reads only the keys the chosen `model.id` uses. `yolo26-pose`, `resnet-50`, and `midas-small` read no `model.labels`, and `resnet-50` and `midas-small` read none of the three `inference` thresholds. A key the application does not read can stay in the file.

## Run

Run the application on the DevKit the camera is connected to.

### C++

```bash
"$APP_DIR/src/cpp/pre-built/mipi-multi-model" --config "$APP_DIR/src/common/config.yaml"
```

### Python

```bash
source ~/pyneat/bin/activate
pip install -r "$APP_DIR/src/python/requirements.txt"
python3 "$APP_DIR/src/python/main.py" --config "$APP_DIR/src/common/config.yaml"
```

Open the Insight web page and view the channel that receives the configured ports. Stop a continuous run with Ctrl-C.

## Expected Result

This application writes nothing to disk. Its output is the Insight stream, a startup line, and a closing line, the same from C++ and Python:

```text
mipi-multi-model yolo26: MIPI camera (1920x1080@30) -> Insight <insight-host-ip> video=9000 metadata=9100
mipi-multi-model yolo26: sent 200 results to Insight
```

The startup line names the model ID, the camera mode, and the Insight host and ports. Insight shows the camera's video for every `model.id`:

- `yolo26` and `ssd-mobilenet-v2`: a box and label on each detected object.
- `yolo26-seg`: an outline on each detected object.
- `yolo26-pose`: a skeleton on each detected person.
- `resnet-50` and `midas-small`: the video only.

For `resnet-50` and `midas-small`, the application prints one result at most once per second, and its closing line counts the results it processed instead of the results it sent:

```text
class_id=<n> score=<v>
depth min=<v> max=<v>
mipi-multi-model resnet-50: processed 200 results
```

`class_id` is the highest-scoring class and `score` its score. `depth min` and `max` are the smallest and largest values of the depth map. Scores and depth values print with three decimals.

The closing line prints when `inference.frames` results are done, and after Ctrl-C too. Two further lines can follow it:

- `<n> segments over the metadata budget` or `<n> poses over the metadata budget`: a frame's outlines or skeletons did not fit one metadata message, and the lowest-confidence ones were left out.
- `<n> metadata messages dropped`: the nonblocking metadata sender dropped messages because the socket buffer was full.

## Troubleshooting

- `ModelPack: invalid_archive: archive path does not exist` means `model.path` resolved from the config file to a missing file. Download the package and set `model.path` to the `.tar.gz` file from the table in Prepare the Model, not to the ZIP file.
- `model.id: unknown value '<id>' (expected midas-small, resnet-50, ssd-mobilenet-v2, yolo26, yolo26-pose, yolo26-seg)` means `model.id` names a model this application does not run. Use one of the listed IDs.
- `<config> is missing <key>` or `<key> must be <type>` names a key the config lacks or sets to the wrong type. Compare it with the packaged config.
- If camera discovery fails, confirm that `cam -l` reports a camera and that the camera's overlay is installed.
- If the run stops with `Camera buffer is not one forwardable DMA-BUF and copying is disabled`, the camera delivered a frame that is not one DMA-BUF. Use the platform `libcamera` package, which delivers each frame as one DMA-BUF.
- `results output closed unexpectedly: <reason>` means the run stopped before the application had all its results. The reason names the cause.
- `no result from the camera for 30 s` means the model returned no result for 30 seconds, from the start or since its last result, so the camera most likely delivered no frames. Confirm that `cam -l` lists the camera and that no other application is using it, then start the application again.
- If Insight shows no video or no results, check `output.insight.host` and the UDP ports. Make sure no other application sends to the same ports.

## Source Files

- C++ reference source: `src/cpp/main.cpp`, with the printed result lines in `src/cpp/utils/results.cpp`
- Python source: `src/python/main.py`, with the printed result lines in `src/python/utils/results.py`
- Shared config: `src/common/config.yaml`
- Class labels: `support/labels/coco80.txt` and `support/labels/coco91.txt` in `prebuilt-apps/`, shared with the other examples that score the same classes
- Helpers shared with other examples, with no Neat API calls: `support/python/sima_examples/` in `prebuilt-apps/`, and their C++ reference source in `support/cpp/sima_examples/`

The packaged C++ source is an implementation reference. Run the executable under `src/cpp/pre-built/`. The installed bundle does not include CMake files.

## Development From Source

To modify, compile, or test this example, use the [Apps contributor workflow](https://github.com/sima-neat/apps/blob/main/CONTRIBUTING.md).
