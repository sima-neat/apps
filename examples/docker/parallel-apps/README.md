# Parallel Apps in Docker

## Metadata

| Field | Value |
| --- | --- |
| Category | docker |
| Difficulty | Intermediate |
| Tags | docker, containers, multistream, rtsp, insight |
| Languages | C++ |
| Status | stable |
| Binary Name | parallel-apps.sh |
| Model | Each example's default model |

## Concept

Runs six Neat applications side by side in Docker containers on one Modalix DevKit, each sending live video and results to its own Insight channel.

![parallel-apps graph topology](../../../portal/assets/examples/docker/parallel-apps/topology.svg)

The six are instance segmentation, RF-DETR object detection, multi-class tracking, pose estimation, tiny-drone tracking, and BlazePose 3D. `parallel-apps.sh` packs each example into an ARM64 image in the Neat SDK and pushes it to the SDK's container registry, and the DevKit pulls it from there. Each image holds only the example's binary, its `src/common` files, the shared label files, and its model. All six share the DevKit's machine learning accelerator (MLA).

Each container mounts the DevKit's installed Neat and system libraries read-only and gets the accelerator and video codec devices. It therefore runs the same Neat as a native run, and the image needs no library of its own. The working directory in the image mirrors the Apps root, so the relative model and label paths in a shipped config resolve as they do in a normal run.

## Preview

![Six Docker containers on six Insight channels](../../../portal/assets/examples/docker/parallel-apps/image.png)

## Prerequisites

- The Neat SDK set up with your Modalix DevKit (`sima-cli sdk setup --devkit <devkit-ip>`). This sets up the SDK's container registry and the `dk` commands that reach the DevKit.
- Neat Core 0.6.0 or newer on the DevKit, the Core that the installed Apps bundle was built against. `Install Apps` offers to install it. An older Core identifies the board from `/proc/device-tree`, which Docker hides.
- If every application exits with `closed owned platform capability unavailable`, the installed Core predates container support. Update Core on the DevKit and in the SDK.
- If an application runs on the DevKit but fails to open the MLA in a container, update the DevKit with `sima-cli update`.
- Docker on the DevKit. If it is missing, `dk container setup` installs it.
- An H.264 video of your own that shows small drones in the sky, for the drone tracker. `Prepare the Input` names the catalog videos for the other five applications.
- [Insight](https://developer.sima.ai/software/tools/insight/) with at least six channels, reachable from the DevKit. `Configure` names its host and ports. Running Insight on the DevKit itself is the most reliable choice, because the applications then send to `127.0.0.1`.
- Insight inside the SDK publishes four channels unless the SDK was set up with more. To get six, set up the SDK again with `sima-cli sdk setup --devkit <devkit-ip> --insight-video-channels 8`, which removes the SDK container and creates it again.
- If Insight runs inside the SDK on macOS and some channels stay blank, Docker Desktop is not forwarding all of Insight's UDP ports. Run Insight on the DevKit.

## Install Apps

Install under `/workspace` in the Neat SDK container paired with your DevKit. The images are built there, and the containers run on the DevKit. `sima-cli neat install apps` also offers to install the compatible Neat Library and Insight, and skips them when they are up to date. To keep the Neat Library and Insight you have without being asked, run the install as `NEAT_APPS_SKIP_DEPENDENCIES=1 sima-cli neat install apps`. Use it only when the installed Neat Library already matches the bundle. See [Install Apps](https://github.com/sima-neat/apps/blob/main/README.md#install-apps).

Install the latest Neat Apps runtime and enter the installed bundle:

```bash
cd /workspace
sima-cli neat install apps
cd prebuilt-apps
APP_DIR=examples/docker/parallel-apps
```

Run the remaining commands in the Neat SDK container, from `prebuilt-apps/`. `parallel-apps.sh build` packs the binaries of all six examples, so install the whole bundle, not one example with `scripts/get-example.sh`.

## Prepare the Model

Each container gets its own folder under `models/`, named after the container, and its image holds only that folder. Inside the image that folder appears as `/apps/models/`, which is where every config's relative `model.path` lands. Download each model to the path its config already names.

```bash
mkdir -p models/neat-segmentation models/neat-detection models/neat-tracking \
  models/neat-pose models/neat-drone models/neat-blazepose
```

Four models come from the [model browser](https://developer.sima.ai/models/). Download each into its container's folder with `sima-cli` 2.1.20 or newer, unpack the model package, and delete the ZIP files so the images do not carry each model twice:

```bash
while read -r container id variant; do
  sima-cli models download --id "${id}" --variant "${variant}" --output "models/${container}"
  unzip -o "models/${container}/${id}/${variant}/${id}_${variant}_default.zip" \
    -d "models/${container}/${id}/${variant}"
done <<'MODELS'
neat-segmentation yolo26m_seg w8a8
neat-detection rf_detr_small w8a8_mixed_w16a16
neat-tracking yolo26m w8a8
neat-pose yolo26m_pose w8a8
MODELS
rm models/neat-*/*/*/*_default.zip
```

The drone detector and BlazePose are not in the model browser. Download them from the Model Zoo release below, which can differ from the installed platform version, and give BlazePose a copy of the person detector. Model Zoo downloads need your SiMa Developer Portal login. Run `sima-cli login` once, or follow the device-login prompt that the first download prints.

```bash
export MODELZOO_VERSION="3.0.0"
MODELS="https://docs.sima.ai/pkg_downloads/SDK${MODELZOO_VERSION}/models/modalix"
(cd models/neat-drone && sima-cli download "${MODELS}/yolo26n_p2_tiny_drone_int8_qat_b1_mpk.tar.gz")
(cd models/neat-blazepose && sima-cli download "${MODELS}/blazepose_ghum_heavy_w16a16_mpk.tar.gz")
mkdir -p models/neat-blazepose/yolo26m/w8a8
cp models/neat-tracking/yolo26m/w8a8/yolo26m_w8a8_mpk.tar.gz models/neat-blazepose/yolo26m/w8a8/
```

Six applications share one MLA, so this example uses the `w8a8` segmentation model, with 8-bit integer weights and activations, instead of the `w16a16` BF16 build that its config ships with. Set `model.path` in `examples/segmentation/single-stream-instance-segmenter/src/common/config.yaml` to `../../../../../models/yolo26m_seg/w8a8/yolo26m_seg_w8a8_mpk.tar.gz`, the `w8a8` package downloaded above. Every other config already names its model.

To use another model anywhere, follow that example's README and place the file in the container's folder, keeping the path its config names.

## Prepare the Input

[Insight](https://developer.sima.ai/software/tools/insight/) hosts the input streams and shows the video and results. In the Insight Web UI, install each container's video from the catalog and start it at 30 FPS in a source slot of its own, six slots in all:

| Container | Video |
| --- | --- |
| `neat-segmentation` | `catalog/sj_intersection/sj_intersection_1080p30_30fps_h264.mp4` |
| `neat-detection` | `catalog/parking_garage_cars/parking_garage_cars_1080p30_30fps_h264.mp4` |
| `neat-tracking` | `catalog/sj_intersection/sj_intersection_1080p30_30fps_h264.mp4` |
| `neat-pose` | `catalog/person_gym_workout/person_gym_workout_1080p30_30fps_h264.mp4` |
| `neat-drone` | your drone video from `Prerequisites` |
| `neat-blazepose` | `catalog/person_gym_workout/person_gym_workout_1080p30_30fps_h264.mp4` |

The Insight catalog has no video that shows drones. For `neat-drone`, open Media Sources and upload your drone video, then start it under Streaming Sources. Copy each slot's RTSP URL into the `input.source` of its container's config. When Insight runs on another machine, use a host and port that the DevKit can reach, not `localhost`.

## Configure

Each image holds a copy of its example's `src/common/config.yaml`, the file `examples/<example>/src/common/config.yaml` under `prebuilt-apps/`. Set these keys in each of the six configs, with the channel the table gives:

| Container | Example | Insight channel | Ports with the default base |
| --- | --- | --- | --- |
| `neat-segmentation` | `segmentation/single-stream-instance-segmenter` | 0 | `9000` and `9100` |
| `neat-detection` | `object-detection/rfdetr-detection-segmentation` | 1 | `9001` and `9101` |
| `neat-tracking` | `tracking/multi-stream-tracker` | 2 | `9002` and `9102` |
| `neat-pose` | `pose-estimation/multi-stream-pose-estimator` | 3 | `9003` and `9103` |
| `neat-drone` | `tracking/yolo26-tiny-drone-tracker` | 4 | `9004` and `9104` |
| `neat-blazepose` | `pose-estimation/multi-stream-blazepose3d` | 5 | `9005` and `9105` |

- `input.source` holds `rtsp://<rtsp-source-ip>:<port>/<stream-name>` in the segmentation and detection configs. Set it to the container's RTSP URL from `Prepare the Input`.
- In the other four configs, `input.source` is a list of placeholders, from `<rtsp-url-1>` on. Set the first entry to the container's RTSP URL and delete the other entries, so every container drives one stream.
- `output.insight.host` holds `<insight-host-ip>`. Set it to `127.0.0.1` when Insight runs on the DevKit, otherwise to the address of the Insight host as the DevKit reaches it.
- `output.insight.video_port_base` holds `9000`, and `output.insight.metadata_port_base` holds `9100`, in all six configs. Set them to the video and metadata ports of Insight channel 0, from the `videoUDP` and `metadataUDP` ranges that `neat --json` reports. To show the stream on another channel, add the channel's number to both ports. Add each container's channel from the table, so each application has a channel of its own.
- If two applications appear on one Insight channel, their configs use the same Insight ports.
- The config is copied into the image, so after a config change run `build` and `deploy` again.
- If a container exits at startup, read its log with `dk container logs <container>`. The application reports configuration and model errors as it does in a normal run. After a config edit, the usual cause is a `model.path` that resolves outside `/apps`.
- The MLA runs one model at a time, so each application's frame rate depends on the combined model time of all six. RF-DETR is the heaviest and is the first to fall below its source rate. If the applications drop frames because the six sources together need more model time than the MLA has, lower a source's frame rate or choose a smaller model in its config.

## Run

`build` uses the SDK's Docker and container registry, and `deploy`, `dk container logs`, and `stop` reach the DevKit through `dk`. Run them in the Neat SDK container, not on the DevKit.

Build the six ARM64 images and push them to the SDK's container registry:

```bash
${APP_DIR}/src/common/parallel-apps.sh build
```

Start the six containers on the DevKit, one after another:

```bash
${APP_DIR}/src/common/parallel-apps.sh deploy
```

To start only some of them, name them, for example `${APP_DIR}/src/common/parallel-apps.sh deploy neat-tracking neat-pose`.

If `deploy` prints `error: <container> failed to start; removing the apps started by this deploy`, it has stopped and removed the containers it started before that one. Fix the error that `dk container deploy` printed above that line, and run `deploy` again.

Follow one application's log:

```bash
dk container logs neat-tracking --follow
```

Stop and remove the containers:

```bash
${APP_DIR}/src/common/parallel-apps.sh stop
```

`stop` sends SIGINT, which the applications handle as a clean shutdown.

## Expected Result

`dk container list` shows six running containers: `neat-segmentation`, `neat-detection`, `neat-tracking`, `neat-pose`, `neat-drone`, and `neat-blazepose`. Each container's Insight channel, from the table in `Configure`, shows its video with the overlays of its application. The `neat-blazepose` channel also shows the 3D Pose panel, which needs an Insight that includes the `blazepose-3d` renderer.

## Container Settings

`src/common/Dockerfile` builds one image per container. It starts `FROM scratch` and copies only the example's binary (`src/cpp/pre-built` in the installed bundle, the build tree in a checkout), its `src/common` files, `support/labels/`, and the container's model folder. Because it runs no commands, it builds for ARM64 on any SDK host without emulation.

`deploy` starts every container with the same settings: `--network host`, so RTSP sources and Insight need no port mapping and older DevKit kernels need no NAT; `--user` with the DevKit user's IDs so no application runs as root; `--stop-signal SIGINT`, because the applications shut down cleanly on SIGINT and as the container's main process would ignore Docker's default SIGTERM; `--tmpfs /tmp`, where Neat unpacks model packages; `--device` for the MLA, the computer vision unit, their memory heaps, and the video decoder and encoder; and `--mount` for the DevKit's `/usr`, `/bin`, `/lib`, `/etc/alternatives`, and dynamic linker cache, read-only. `parallel-apps.sh run-args <uid>:<gid> [--rootless]` prints these settings, one per line, and the example's end-to-end test starts its container with them. `parallel-apps.sh apps` prints the containers with their examples.

On a DevKit running rootless Docker, `deploy` and the test detect `name=rootless` in Docker's security options. They add `--mount type=bind,src=/sys,dst=/sys,readonly` because host networking can hide the CPU and platform information under `/sys`. They also add `--group-add 0` because the DevKit user's group owns the devices and maps to group 0 inside the container.
