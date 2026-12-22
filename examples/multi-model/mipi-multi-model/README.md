# MIPI Multi-Model

## Metadata

| Field | Value |
| --- | --- |
| Category | multi-model |
| Difficulty | Intermediate |
| Tags | camera, mipi, zero-copy, insight, yolo26, ssd, pose, segmentation |
| Languages | C++, Python |
| Status | stable |
| Binary Name | mipi-multi-model |
| Model | YOLO26, SSD-MobileNet V2 |

## Concept

Runs one detection, segmentation, or pose model on a MIPI camera. Insight shows the video with each box, outline, or skeleton.

![mipi-multi-model graph topology](../../../portal/assets/examples/multi-model/mipi-multi-model/topology.svg)

The application runs the one `Model` that `model.id` and `model.path` select. `model.id` also selects the model's preprocessing and the decode of its results. The application pulls each result from the `results` `Output` and turns it into boxes, outlines, or skeletons. `MetadataSender` sends them with the frame's timestamp, so Insight draws them on the frame they came from.

`CameraInput` reads the camera's NV12 frames, and the model's route reads them by the camera's `buffer_name`, which the application sets as `ModelRouteOptions.upstream_name`. The frames then reach the model without a copy. The link to the `Model` uses `GraphLinkPolicy::RealtimeLatestByStream`, so a slow model drops older frames instead of holding back the camera. The plain link to `VideoSender` sends every frame, so each result has its frame in Insight. `VideoSender` encodes the frames as H.264 at the camera's frame rate.

## Preview

![MIPI multi-model preview](../../../portal/assets/examples/multi-model/mipi-multi-model/image.png)

## Prerequisites

- `sima-cli` ([documentation](https://developer.sima.ai/software/tools/sima-cli/)) on the Modalix DevKit, or in a Neat SDK container paired with it.
- A MIPI camera that the installed platform supports, connected to the DevKit. `Prepare the Input` checks that the DevKit sees it.
- [Insight](https://developer.sima.ai/software/tools/insight/) running on a host the DevKit can reach. `Configure` names its host and ports.

## Install Apps

Install on the Modalix DevKit, or under `/workspace` in a Neat SDK container paired with it. Only the example itself must run on the DevKit. `sima-cli neat install apps` also offers to install the compatible Neat Library and Insight, and skips them when they are up to date. To keep the Neat Library and Insight you have without being asked, run the install as `NEAT_APPS_SKIP_DEPENDENCIES=1 sima-cli neat install apps`. Use it only when the installed Neat Library already matches the bundle. See [Install Apps](https://github.com/sima-neat/apps/blob/main/README.md#install-apps).

Install the latest Neat Apps runtime and enter the installed bundle:

```bash
sima-cli neat install apps
cd prebuilt-apps
APP_DIR=examples/multi-model/mipi-multi-model
```

Run the remaining commands from `prebuilt-apps/`.

## Prepare the Model

The application runs one model at a time. `model.id` names the model's task and the decode of its results, and `model.path` names its package. The shipped config runs `yolo26`. Set `model.id`, `model.path`, and `model.labels` in `${APP_DIR}/src/common/config.yaml` to one row of this table:

| `model.id` | Task | Source | `model.path` | `model.labels` |
| --- | --- | --- | --- | --- |
| `yolo26` | YOLO26n object detection | Model browser `yolo26n`, variant `w8a8` | `../../../../../models/yolo26n/w8a8/yolo26n_w8a8_mpk.tar.gz` | `support/labels/coco80.txt` |
| `yolo26-seg` | YOLO26n instance segmentation | Model browser `yolo26n_seg`, variant `w16a16` | `../../../../../models/yolo26n_seg/w16a16/yolo26n_seg_w16a16_mpk.tar.gz` | `support/labels/coco80.txt` |
| `yolo26-pose` | YOLO26n pose estimation | Model browser `yolo26n_pose`, variant `w16a16` | `../../../../../models/yolo26n_pose/w16a16/yolo26n_pose_w16a16_mpk.tar.gz` | none |
| `ssd-mobilenet-v2` | SSD-MobileNet V2 object detection | Model Zoo `ssd_mobilenet_v2_modalix_int8_tess_mla_mpk.tar.gz` | `../../../../../models/ssd_mobilenet_v2_modalix_int8_tess_mla_mpk.tar.gz` | `support/labels/coco91.txt` |

A relative `model.path` starts at the config file, so `../../../../../models/` from `${APP_DIR}/src/common/` is `prebuilt-apps/models/`. A relative `model.labels` starts at the working directory, `prebuilt-apps/`. `yolo26-pose` reads no `model.labels`, so the key can stay in the file.

The default model, `yolo26n` with the `w8a8` variant, comes from the [model browser](https://developer.sima.ai/models/). Download it and unpack it with `sima-cli` 2.1.20 or newer:

```bash
sima-cli models download --id yolo26n --variant w8a8
unzip -o models/yolo26n/w8a8/yolo26n_w8a8_default.zip -d models/yolo26n/w8a8
```

The download is a ZIP file with the model package and its license. `unzip` puts the model package, `models/yolo26n/w8a8/yolo26n_w8a8_mpk.tar.gz`, next to the ZIP file. The shipped `model.path` already names that file.

A variant names the number format the model was compiled with. `w8a8` stores the weights and the activations as 8-bit integers. `w16a16` stores both in BF16, a 16-bit floating-point format.

For `yolo26-seg` or `yolo26-pose`, download the model in the `w16a16` variant. The loop downloads every model it lists, so delete from the list each ID that you do not use:

```bash
for id in yolo26n_seg yolo26n_pose; do
  sima-cli models download --id ${id} --variant w16a16
  unzip -o models/${id}/w16a16/${id}_w16a16_default.zip -d models/${id}/w16a16
done
```

Then set `model.path` to the package in the model's row of the table.

For `ssd-mobilenet-v2`, the model package comes from the Model Zoo release below, which can differ from the installed platform version. Model Zoo downloads need your SiMa Developer Portal login. Run `sima-cli login` once, or follow the device-login prompt that the first download prints.

```bash
export MODELZOO_VERSION="3.0.0"
mkdir -p models
cd models
sima-cli download "https://docs.sima.ai/pkg_downloads/SDK${MODELZOO_VERSION}/models/modalix/ssd_mobilenet_v2_modalix_int8_tess_mla_mpk.tar.gz"
cd ..
```

The download puts `models/ssd_mobilenet_v2_modalix_int8_tess_mla_mpk.tar.gz` in `prebuilt-apps/`, which the `model.path` of its row names.

If the model fails to load, check that `model.path` names the `_mpk.tar.gz` file, not the ZIP file.

## Prepare the Input

On the DevKit, confirm that libcamera sees the camera:

```bash
cam -l
```

If `cam -l` lists no camera, enable the sensor's device-tree overlay in the DevKit's boot configuration, and check again with `cam -l`. With more than one MIPI camera connected, the application uses libcamera's default camera.

`sima-cli peripherals describe <camera>` lists every mode of a camera that `sima-cli peripherals list` shows. `Configure` sets the mode the application opens.

The C++ and the Python application print each error with the prefix `[ERR] `, which the messages below leave out.

- If the run fails because the camera delivered a frame that is not one DMA-BUF, install the platform `libcamera` package. It delivers each frame as one DMA-BUF.
- If the run stops with `no result from the camera for 30 s`, no result arrived for 30 seconds, from the start or since the last result. Check that `cam -l` lists the camera and that no other application uses it, then run again.
- If the run stops with `results output closed unexpectedly`, the run stopped before the application had all its results. The message names the cause after it when the run reports one.

## Configure

Open `${APP_DIR}/src/common/config.yaml` and set:

- `input.width`, `input.height`, and `input.fps` hold `1920`, `1080`, and `30`. Set them to one of the camera's modes from `Prepare the Input`, because the application opens the camera in the mode the config names.
- `output.insight.host` holds `<insight-host-ip>`. Set it to the address of the Insight host as the DevKit reaches it.
- `output.insight.video_port_base` holds `9000`, and `output.insight.metadata_port_base` holds `9100`. Set them to the video and metadata ports of Insight channel 0, from the `videoUDP` and `metadataUDP` ranges that `neat --json` reports. To show the stream on another channel, add the channel's number to both ports.
- If Insight shows no video or no results, check `output.insight.host` and both ports. Make sure that no other application sends to the same ports.
- If the run ends with `<count> metadata messages dropped`, the socket buffer was full and those results did not reach Insight. The run went on without them.
- `inference.min_score`, `inference.nms_iou`, and `inference.max_detections` hold the values for `yolo26`. When you change `model.id`, set them to the values of its row in the table below.
- If the run ends with `<count> segments over the metadata budget` or `<count> poses over the metadata budget`, some frames had more outlines or skeletons than fit one metadata message, and the application left out the lowest-confidence ones. Lower `inference.max_detections` or raise `inference.min_score`.
- `inference.frames` holds `0`, so the run goes on until you stop it with Ctrl-C. Set a positive number for a run that ends after that many results.

| `model.id` | `inference.min_score` | `inference.nms_iou` | `inference.max_detections` |
| --- | ---: | ---: | ---: |
| `yolo26` | 0.55 | 0.45 | 50 |
| `yolo26-seg` | 0.55 | 0.60 | 50 |
| `yolo26-pose` | 0.30 | 0.60 | 50 |
| `ssd-mobilenet-v2` | 0.55 | 0.60 | 100 |

## Run

### C++

```bash
./${APP_DIR}/src/cpp/pre-built/mipi-multi-model \
  --config ${APP_DIR}/src/common/config.yaml
```

### Python

```bash
source ~/pyneat/bin/activate
pip install -r ${APP_DIR}/src/python/requirements.txt
python3 ${APP_DIR}/src/python/main.py \
  --config ${APP_DIR}/src/common/config.yaml
```

## Expected Result

Insight shows the camera's video on the channel that `output.insight.video_port_base` and `output.insight.metadata_port_base` select. For `yolo26` and `ssd-mobilenet-v2`, it draws a box and a label on each detected object. For `yolo26-seg`, it draws an outline on each detected object. For `yolo26-pose`, it draws a skeleton on each detected person. When the run stops, it prints `mipi-multi-model <model-id>: sent <count> results to Insight`, where `<count>` counts the results it sent.
