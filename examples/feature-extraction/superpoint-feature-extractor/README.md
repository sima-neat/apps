# SuperPoint Feature Extractor

## Metadata

| Field | Value |
| --- | --- |
| Category | feature-extraction |
| Difficulty | Intermediate |
| Tags | superpoint, feature-extraction, rtsp, insight |
| Languages | C++, Python |
| Status | stable |
| Binary Name | superpoint-feature-extractor |
| Model | superpoint (w16a16) |

## Concept

Finds SuperPoint feature points in one H.264 RTSP stream and sends the video and the points to Insight.

![superpoint-feature-extractor graph topology](../../../portal/assets/examples/feature-extraction/superpoint-feature-extractor/topology.svg)

The application pulls each decoded NV12 frame from the `frames` output and sends its Y plane to the SuperPoint `Model` as a `GRAY8` image. It scales the keypoints from the model's input size to the stream's frame size. `MetadataSender` sends each frame's points to Insight's `pose-estimation` overlay as the keypoints of one pose, with the frame's timestamp, so Insight draws them as dots on the frame they came from.

The application connects one `RtspEncodedInput` to both `SimaDecode` and `VideoSender` with `Graph::connect()`, and sets `VideoSenderOptions::Passthrough`. One RTSP connection then feeds both the model and Insight, and the DevKit encodes no video for Insight. The `frames` output uses `OutputOptions::Latest()` and keeps only the newest frame, so a slow loop skips frames instead of holding back the video.

## Preview

![SuperPoint feature overlay](../../../portal/assets/examples/feature-extraction/superpoint-feature-extractor/image.png)

## Prerequisites

- `sima-cli` ([documentation](https://developer.sima.ai/software/tools/sima-cli/)) on the Modalix DevKit, or in a Neat SDK container paired with it.
- A machine with the Model Compiler, such as the Neat SDK, to compile the SuperPoint model as `Prepare the Model` says.
- [Insight](https://developer.sima.ai/software/tools/insight/) running on a host the DevKit can reach. It streams the input video and shows the output. `Configure` names its host and ports.

## Install Apps

Install on the Modalix DevKit, or under `/workspace` in a Neat SDK container paired with it. Only the example itself must run on the DevKit. `sima-cli neat install apps` also offers to install the compatible Neat Library and Insight, and skips them when they are up to date. To keep the Neat Library and Insight you have without being asked, run the install as `NEAT_APPS_SKIP_DEPENDENCIES=1 sima-cli neat install apps`. Use it only when the installed Neat Library already matches the bundle. See [Install Apps](https://github.com/sima-neat/apps/blob/main/README.md#install-apps).

Install the latest Neat Apps runtime and enter the installed bundle:

```bash
sima-cli neat install apps
cd prebuilt-apps
APP_DIR=examples/feature-extraction/superpoint-feature-extractor
```

Run the remaining commands from `prebuilt-apps/`.

## Prepare the Model

Magic Leap licenses SuperPoint under the [SuperPoint Software License Agreement](https://github.com/magicleap/SuperPointPretrainedNetwork/blob/master/LICENSE). It restricts the software to noncommercial research use and prohibits its distribution to third parties. Redistribution of a compiled SuperPoint model package is therefore prohibited, and the model browser does not offer one for download. To run this example, compile the model from its recipe in the [models repository](https://github.com/sima-neat/models/tree/main/models/superpoint). Use a machine with the Model Compiler, such as the Neat SDK. Review the license terms to confirm that they permit your intended use.

Follow [Getting started](https://github.com/sima-neat/models/blob/main/docs/getting-started.md) in the models repository with model ID `superpoint` and build profile `w16a16`. A profile names the number format the model is compiled with: `w16a16` stores the weights and the activations in BF16, a 16-bit floating-point format. That guide converts the checkpoint to ONNX and compiles it into a model package. `w16a16` declares no calibration dataset, so the build needs only the public checkpoint the recipe pins and no SiMa.ai access.

The compile writes `build/superpoint/w16a16/model/superpoint_w16a16_mpk.tar.gz`.

If you compiled the model on another machine, copy it to the DevKit first, for example with `scp superpoint_w16a16_mpk.tar.gz <user>@<devkit-ip>:<path>/`.

Then copy the file into `models/superpoint/w16a16/` under `prebuilt-apps/`. In the commands below, `<path>` is the folder on the DevKit that holds `superpoint_w16a16_mpk.tar.gz`. From `prebuilt-apps/`:

```bash
mkdir -p models/superpoint/w16a16
cp <path>/superpoint_w16a16_mpk.tar.gz models/superpoint/w16a16/
```

The shipped `model.path` already names that file. A relative `model.path` starts at the config file, so from `${APP_DIR}/src/common/`, `../../../../../models/` is `prebuilt-apps/models/`.

For another build profile, copy its package into `models/superpoint/<build-profile>/` and set `model.path` to it, or to the absolute path of the `.tar.gz` file. The `w8a8` profile calibrates on the `hpatches-cal` dataset that its [`model.yaml`](https://github.com/sima-neat/models/blob/main/models/superpoint/model.yaml) names, which downloads only with SiMa.ai Dataset Registry access.

If the model fails to load when the run starts, check that `model.path` names the `superpoint_w16a16_mpk.tar.gz` you compiled, or the package of the build profile you compiled.

## Prepare the Input

[Insight](https://developer.sima.ai/software/tools/insight/) hosts the input stream and shows the video and the feature points. In the Insight Web UI, install `catalog/sj_intersection/sj_intersection_1080p30_30fps_h264.mp4` from the catalog, start it at 30 FPS, and copy its RTSP URL into `input.source`. When Insight runs on another machine, use a host and port that the DevKit can reach, not `localhost`. Any other H.264 RTSP stream works too, such as a video installed through Insight's YouTube support. The application reads only H.264.

The C++ and the Python application print each error with the prefix `[ERR] `, which the messages below leave out.

- If the run prints `failed to probe RTSP frame size: <url>; set input.width and input.height` or `failed to probe RTSP frame rate: <url>; set input.fps`, check the URL from the DevKit. If the stream plays but does not report its size or rate, set the keys that the message names, as `Configure` says.
- If the run stops with `frame size <width>x<height> differs from the stream's <width>x<height>; the stream must keep one size`, the stream changed its resolution during the run. Restart the application after the change.
- If the run stops with `frames output closed unexpectedly`, the stream ended or dropped. The message names the cause after it when the run reports one. Check that the stream still plays and that the DevKit reaches its URL, then run again.

## Configure

Open `${APP_DIR}/src/common/config.yaml` and set:

- `input.source` holds `rtsp://<rtsp-source-ip>:<port>/<stream-name>`. Set it to the RTSP URL from `Prepare the Input`.
- `input.width`, `input.height`, and `input.fps` hold `0`, so the application reads each value from the RTSP stream. Set a value only for a stream that does not report it.
- `output.insight.host` holds `<insight-host-ip>`. Set it to the address of the Insight host as the DevKit reaches it.
- `output.insight.video_port_base` holds `9000`, and `output.insight.metadata_port_base` holds `9100`. Set them to the video and metadata ports of Insight channel 0, from the `videoUDP` and `metadataUDP` ranges that `neat --json` reports. To show the stream on another channel, add the channel's number to both ports.
- If Insight shows no video or no feature points, check `output.insight.host` and both ports.
- If the run ends with `<count> metadata messages dropped`, the socket buffer was full and the points of that many frames did not reach Insight. The run went on with the next frame.
- `inference.frames` holds `0`, so the run goes on until you stop it with Ctrl-C. Set a positive number of frames, such as `200`, for a run that ends by itself.

## Run

### C++

```bash
./${APP_DIR}/src/cpp/pre-built/superpoint-feature-extractor \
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

The Insight channel that `output.insight.video_port_base` and `output.insight.metadata_port_base` select shows the video of the stream with a dot on every feature point. When the run stops, it prints `frames=<frames> average_points=<points> descriptor_dim=<length> video_sender=<host>:<port>`, where `<points>` is the average number of feature points per frame and at most 600, the decoder's limit per frame. A `<points>` value near 0 means that the model found almost no feature points, even though the run exits with code 0.
