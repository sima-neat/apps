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

The six are instance segmentation, RF-DETR object detection, multi-class tracking, pose estimation, tiny-drone tracking, and BlazePose 3D. You install the Apps bundle in the Neat SDK, pack each example into an ARM64 image, and push the images to the SDK's container registry. The DevKit pulls them from there. Each image holds only the example's binary, its `src/common` files, the shared label files, and its model. The working directory in the image mirrors the Apps root, so the relative model and label paths in a shipped config resolve as they do in a normal run. Each container mounts the DevKit's installed Neat and system libraries read-only and gets the accelerator and video codec devices. All six share the DevKit's machine learning accelerator (MLA).

## Preview

![Six Docker containers on six Insight channels](../../../portal/assets/examples/docker/parallel-apps/image.png)

## Prerequisites

- The Neat SDK set up with your Modalix DevKit (`sima-cli sdk setup --devkit`). This starts the SDK's container registry and the `dk` DevKit commands. Run every command below in the Neat SDK shell.
- A Neat Core that admits Modalix in containers (Neat Core 0.6.0 or newer). Older Cores identify the board from `/proc/device-tree`, which Docker hides, and every application exits with `closed owned platform capability unavailable`. The DevKit needs the same Core as the installed Apps bundle; the Install Apps step installs it.
- Docker on the DevKit. If it is missing, `dk container setup` installs it.
- Six H.264 RTSP sources: people for segmentation and both pose examples, traffic for detection and tracking, and drones for the drone tracker. [Insight](https://developer.sima.ai/software/tools/insight/) can host them under Streaming Sources, and its video catalog under Media Sources has the people and traffic clips. It has no drone clip, so upload a drone video of your own.
- Insight with at least six channels, reachable from the DevKit. Running Insight on the DevKit itself is the most reliable choice: the applications then send to `127.0.0.1`. Insight inside the SDK publishes four channels by default (set up the SDK with `--insight-video-channels 8` for six), and on macOS Docker Desktop can fail to forward some of its UDP ports.

## Install Apps

Install under `/workspace` in the Neat SDK container paired with your DevKit; the images are built there and the containers run on the DevKit. `sima-cli neat install apps` also offers to install the compatible Neat Library and Insight, and skips them when they are up to date. To keep the Neat Library and Insight you have without being asked, run the install as `NEAT_APPS_SKIP_DEPENDENCIES=1 sima-cli neat install apps`. See [Install Apps](https://github.com/sima-neat/apps/blob/main/README.md#install-apps).

```bash
cd /workspace
sima-cli neat install apps
cd prebuilt-apps
APP_DIR=examples/docker/parallel-apps
```

Run the remaining commands in the Neat SDK container, from `prebuilt-apps/`. `scripts/get-example.sh` cannot fetch this example on its own, because it names the six examples it packages; install the whole bundle as above.

## Prepare the Model

Each container gets its own folder under `models/`, named after the container, and its image holds only that folder. Inside the image that folder appears as `/apps/models/`, which is where every config's relative `model.path` lands. Download each model to the path its config already names. Only `neat-segmentation` needs its `model.path` edited, because this example runs a different variant of that model; Configure below gives the value.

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

The drone detector and BlazePose are not in the model browser yet. Download them from the Model Zoo release below, which can differ from the installed platform version, and give BlazePose a copy of the person detector:

```bash
export MODELZOO_VERSION="3.0.0"
MODELS="https://docs.sima.ai/pkg_downloads/SDK${MODELZOO_VERSION}/models/modalix"
(cd models/neat-drone && sima-cli download "${MODELS}/yolo26n_p2_tiny_drone_int8_qat_b1_mpk.tar.gz")
(cd models/neat-blazepose && sima-cli download "${MODELS}/blazepose_ghum_heavy_w16a16_mpk.tar.gz")
mkdir -p models/neat-blazepose/yolo26m/w8a8
cp models/neat-tracking/yolo26m/w8a8/yolo26m_w8a8_mpk.tar.gz models/neat-blazepose/yolo26m/w8a8/
```

Six applications share one MLA, so this example uses the `w8a8` segmentation model, with 8-bit integer weights and activations, instead of the `w16a16` BF16 build its config ships with. That is the one `model.path` to edit, and Configure below names it. To use another model anywhere, follow that example's README and place the file in the container's folder, keeping the path its config names.

## Configure

Each image holds its example's own `src/common/config.yaml`. Every config already points at its model, so the edits below are the stream, the Insight channel, and the one segmentation model path. Insight maps video port `9000 + N` and metadata port `9100 + N` to channel `N`, and all six configs ship on channel 0.

| Container | Example | Set in its config |
| --- | --- | --- |
| `neat-segmentation` | `segmentation/single-stream-instance-segmenter` | `input.source`; `model.path: ../../../../../models/yolo26m_seg/w8a8/yolo26m_seg_w8a8_mpk.tar.gz`, the `w8a8` package downloaded above; ports `9000` and `9100` |
| `neat-detection` | `object-detection/rfdetr-detection-segmentation` | `input.source`; ports `9001` and `9101` |
| `neat-tracking` | `tracking/multi-stream-tracker` | `input.source`; ports `9002` and `9102` |
| `neat-pose` | `pose-estimation/multi-stream-pose-estimator` | `input.source`; ports `9003` and `9103` |
| `neat-drone` | `tracking/yolo26-tiny-drone-tracker` | `input.source`; ports `9004` and `9104` |
| `neat-blazepose` | `pose-estimation/multi-stream-blazepose3d` | `input.source`; ports `9005` and `9105` |

The two ports are `output.insight.video_port_base` and `output.insight.metadata_port_base`. Set `output.insight.host` in all six: `127.0.0.1` when Insight runs on the DevKit, otherwise the Insight host's address. `input.source` is one RTSP URL for the first two examples and a list for the other four; leave a single entry in each list, so every container drives one stream. The config is copied into the image, so after a config change run `build` and `deploy` again.

## Run

Run these commands in the Neat SDK container, from `prebuilt-apps/`, not on the DevKit. `build` uses the SDK's Docker and container registry, and `deploy`, `dk container logs`, and `stop` reach the DevKit through `dk`.

Build the six ARM64 images and push them to the SDK's container registry:

```bash
${APP_DIR}/src/common/parallel-apps.sh build
```

Start the six containers on the DevKit, one after another:

```bash
${APP_DIR}/src/common/parallel-apps.sh deploy
```

To start only some of them, name them, for example `${APP_DIR}/src/common/parallel-apps.sh deploy neat-tracking neat-pose`.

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

`dk container list` shows six running containers: `neat-segmentation`, `neat-detection`, `neat-tracking`, `neat-pose`, `neat-drone`, and `neat-blazepose`. Insight shows channels 0 to 5, each with video and overlays from a different application. Channel 5 also carries BlazePose's 3D skeleton for Insight's 3D Pose view.

The MLA runs one model at a time, so each application's frame rate depends on the combined model time of all six. RF-DETR is the heaviest and is the first to fall below its source rate. When the six sources together need more model time than the MLA has, the applications drop frames. Lower a source's frame rate or choose a smaller model in its config.

## Container Settings

`src/common/Dockerfile` builds one image per container. It starts `FROM scratch` and copies only the example's binary (`src/cpp/pre-built` in the installed bundle, the build tree in a checkout), its `src/common` files, `support/labels/`, and the container's model folder. Because it runs no commands, it builds for ARM64 on any SDK host without emulation.

`deploy` starts every container with the same settings: `--network host`, so RTSP sources and Insight need no port mapping and older DevKit kernels need no NAT; `--user` with the DevKit user's IDs so no application runs as root; `--stop-signal SIGINT`, because the applications shut down cleanly on SIGINT and as the container's main process would ignore Docker's default SIGTERM; `--tmpfs /tmp`, where Neat unpacks model packages; `--device` for the MLA, the computer vision unit, their memory heaps, and the video decoder and encoder; and `--mount` for the DevKit's `/usr`, `/bin`, `/lib`, `/etc/alternatives`, and dynamic linker cache, read-only. `parallel-apps.sh run-args <uid>:<gid> [--rootless]` prints these settings, one per line, and the example's end-to-end test starts its container with them. `parallel-apps.sh apps` prints the containers with their examples.

On a DevKit running rootless Docker, `deploy` and the test detect `name=rootless` in Docker's security options. They add `--mount type=bind,src=/sys,dst=/sys,readonly` because host networking can hide the CPU and platform information under `/sys`. They also add `--group-add 0` because the DevKit user's group owns the devices and maps to group 0 inside the container.

## Troubleshooting

- `build` reports a missing binary: run it from `prebuilt-apps/` after `sima-cli neat install apps`, or build the checkout as Development From Source describes. A missing `support/labels` or an empty model folder reports the same way.
- A container exits at startup: read its log with `dk container logs <container>`. The application reports configuration and model errors as it does in a normal run. A model path that resolves outside `/apps` is the usual cause after a config edit.
- Every application exits with `closed owned platform capability unavailable`: the installed Core predates container support. Update Core on the DevKit and in the SDK.
- An application runs on the DevKit but fails to open the MLA in a container: update the DevKit with `sima-cli update`.
- Insight runs inside the SDK on macOS and some channels stay blank: Docker Desktop is not forwarding all of Insight's UDP ports. Run Insight on the DevKit and set `output.insight.host: 127.0.0.1`.
- Two applications appear on one Insight channel: their configs use the same Insight ports.

## Source Files

- Build, deploy, stop, and the run settings, with the list of containers and examples: `src/common/parallel-apps.sh`
- Container image: `src/common/Dockerfile`

## Development From Source

To modify, compile, or test this example, use the [Apps contributor workflow](https://github.com/sima-neat/apps/blob/main/CONTRIBUTING.md).

The e2e test under `tests/` runs `neat-tracking` from an image file on a DevKit with Docker, with the settings `deploy` uses. The [testing guide](https://github.com/sima-neat/apps/blob/main/tests/README.md) says how CI builds the images.

`parallel-apps.sh` also runs from the root of an Apps checkout in the Neat SDK shell, using the binaries under `build/`. On a new SDK container, install Core before the first build:

```bash
./build.sh --only-install-neat-core
./build.sh
```
