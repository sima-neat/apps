# Multi-Stream BlazePose 3D

## Metadata

| Field | Value |
| --- | --- |
| Category | pose-estimation |
| Difficulty | Advanced |
| Tags | blazepose, yolo26, keypoints, rtsp, multistream, insight |
| Languages | C++, Python |
| Status | stable |
| Binary Name | multi-stream-blazepose3d |
| Model | YOLO26 detection and BlazePose Heavy 3D |

## Concept

Tracks people in one to four H.264 or H.265 RTSP streams with YOLO26 and BlazePose Heavy, and sends each frame's 2D landmarks and 3D world landmarks to Insight.

![multi-stream-blazepose3d graph topology](../../../portal/assets/examples/pose-estimation/multi-stream-blazepose3d/topology.svg)

For each stream, the application finds people with YOLO26 and runs BlazePose Heavy on a square crop around each person, which returns 33 body landmarks in the frame and in 3D world coordinates. YOLO26 runs when the stream tracks nobody, and every 0.2 s to find people who enter. Between those runs, each person's box comes from the landmarks of the stream's previous frame. The stream's `MetadataSender` sends two messages per frame, the 2D skeleton over the video and the 3D Pose panel.

Each stream is its own run. Its `RtspEncodedInput` connects to both `SimaDecode` and `VideoSender` with `Graph::connect()`, and `VideoSenderOptions::Passthrough` sends the video to Insight as received. A stream that drops or never answers then stops only itself, and the others go on. The `frames` output uses `OutputOptions::Latest()`, which keeps only the newest frame, so a stream the application falls behind on skips frames instead of delaying its video.

## Preview

![Multi-stream BlazePose 3D preview](../../../portal/assets/examples/pose-estimation/multi-stream-blazepose3d/image.png)

## Prerequisites

- `sima-cli` ([documentation](https://developer.sima.ai/software/tools/sima-cli/)) on the Modalix DevKit, or in a Neat SDK container paired with it.
- [Insight](https://developer.sima.ai/software/tools/insight/) running on a host the DevKit can reach. It streams the input videos and shows the output. `Configure` names its host and ports.
- For H.265 streams, the computer that shows Insight needs hardware HEVC decoding.

## Install Apps

Install on the Modalix DevKit, or under `/workspace` in a Neat SDK container paired with it. Only the example itself must run on the DevKit. `sima-cli neat install apps` also offers to install the compatible Neat Library and Insight, and skips them when they are up to date. To keep the Neat Library and Insight you have without being asked, run the install as `NEAT_APPS_SKIP_DEPENDENCIES=1 sima-cli neat install apps`. Use it only when the installed Neat Library already matches the bundle. See [Install Apps](https://github.com/sima-neat/apps/blob/main/README.md#install-apps).

Install the latest Neat Apps runtime and enter the installed bundle:

```bash
sima-cli neat install apps
cd prebuilt-apps
APP_DIR=examples/pose-estimation/multi-stream-blazepose3d
```

Run the remaining commands from `prebuilt-apps/`.

## Prepare the Model

The example uses two models, one per entry of `model` in the config. The person detector comes from the [model browser](https://developer.sima.ai/models/), and BlazePose comes from the Model Zoo.

| ID | Variants | Role |
| --- | --- | --- |
| `yolo26m` | `w8a8` | Person detector (`model` entry `detector`) |

The person detector is `yolo26m` with the `w8a8` variant. Download it and unpack it with `sima-cli` 2.1.20 or newer:

```bash
sima-cli models download --id yolo26m --variant w8a8
unzip -o models/yolo26m/w8a8/yolo26m_w8a8_default.zip -d models/yolo26m/w8a8
```

The download is a ZIP file with the model package and its license. `unzip` puts the model package, `models/yolo26m/w8a8/yolo26m_w8a8_mpk.tar.gz`, next to the ZIP file. The shipped `path` of the `detector` entry, `../../../../../models/yolo26m/w8a8/yolo26m_w8a8_mpk.tar.gz`, already names that file, because a relative `path` starts at the folder of the config file.

The BlazePose package comes from the Model Zoo release below, which can differ from the installed platform version. Model Zoo downloads need your SiMa Developer Portal login. Run `sima-cli login` once, or follow the device-login prompt that the first download prints.

| Model file | Role |
| --- | --- |
| `blazepose_ghum_heavy_w16a16_mpk.tar.gz` | 2D and 3D landmarks (`model` entry `pose`) |

```bash
export MODELZOO_VERSION="3.0.0"
mkdir -p models
cd models
sima-cli download "https://docs.sima.ai/pkg_downloads/SDK${MODELZOO_VERSION}/models/modalix/blazepose_ghum_heavy_w16a16_mpk.tar.gz"
cd ..
```

The shipped `path` of the `pose` entry, `../../../../../models/blazepose_ghum_heavy_w16a16_mpk.tar.gz`, names this file, so neither model needs an edit.

If a model fails to load, check that the `detector` entry's `path` names the `_mpk.tar.gz` file that `unzip` made, not the ZIP file. Check that the `pose` entry's `path` names the downloaded `_mpk.tar.gz` file.

## Prepare the Input

[Insight](https://developer.sima.ai/software/tools/insight/) hosts the input streams and shows the video and metadata. In the Insight Web UI, install `catalog/person_gym_workout/person_gym_workout_1080p30_30fps_h264.mp4` from the catalog. Start it at 30 FPS in one source slot per stream, one to four slots, and copy each slot's RTSP URL into `input.source`. Every stream can play the same video. When Insight runs on another machine, use a host and port that the DevKit can reach, not `localhost`. For H.265, use `catalog/person_gym_workout/person_gym_workout_1080p30_30fps_hevc.mp4` instead.

The streams can have different frame sizes. The 3D Pose panel needs an Insight that includes the `blazepose-3d` renderer.

The application prints each warning for one stream as `[warn] stream <i> stopped: <reason>`, in C++ and in Python, and goes on with the other streams.

- If a stream stops with `failed to probe RTSP frame size: <url>; set input.width and input.height` or `failed to probe RTSP frame rate: <url>; set input.fps` as its reason, check the URL from the DevKit. If the stream plays but does not report that value, set the keys that the message names.
- If a stream stops with `frames output closed unexpectedly` in C++ or `frames output closed` in Python as its reason, the stream ended or dropped. Check that its source slot still plays and that the DevKit reaches its URL, then run again.
- If the run stops with `[ERR] no stream could be read`, no stream started. Fix each stream's reason above, then run again.

## Configure

Open `${APP_DIR}/src/common/config.yaml` and set:

- `input.source` holds one placeholder, `<rtsp-url-1>`. Set it to an RTSP URL from `Prepare the Input`. To add streams, add a `- <url>` line under `input.source` for each, up to four.
- `input.codec` holds `h264`. Set it to `h265` for H.265 streams. Every stream uses this codec.
- `input.width`, `input.height`, and `input.fps` hold 0, which reads each value from the stream. Set a value only for a stream that does not report it.
- `output.insight.host` holds `<insight-host-ip>`. Set it to the address of the Insight host as the DevKit reaches it.
- `output.insight.video_port_base` holds `9000`, and `output.insight.metadata_port_base` holds `9100`. Set them to the video and metadata ports of Insight channel 0, from the `videoUDP` and `metadataUDP` ranges that `neat --json` reports. Stream `i`, counted from 0, sends to each port plus `i`, so it shows on channel `i`. To start at another channel, add the channel's number to both ports.
- If a channel shows no video or no skeleton, check `output.insight.host` and the stream's two ports against the ports that Insight listens on.
- If Insight shows `Metadata late` and no skeleton, the landmarks arrived after their video frame was shown. Open the badge and raise the channel's video sync buffer to the value it offers.
- If a stream's last line reads `stream <i>: <n> metadata messages dropped`, the socket buffer was full and those landmarks did not reach Insight. The run went on without them.
- `inference.max_detections` holds 1, the number of people tracked per stream. Raise it to track more people. Each person adds one BlazePose run per frame, so the frame rate of each stream drops as it rises.
- If a person who enters the view gets no skeleton, lower `inference.min_score`.
- If a skeleton disappears while its person stays in view, lower `app.presence_threshold`, the lowest BlazePose presence a pose needs to be sent.
- `inference.frames` holds 0, which runs until you press Ctrl-C. Set it to a positive number to stop after each stream sent that many frames.

## Run

### C++

```bash
./${APP_DIR}/src/cpp/pre-built/multi-stream-blazepose3d \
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

Each stream's Insight channel shows its video with a 2D skeleton over each tracked person, and a 3D Pose panel with the world landmarks. When the run stops, it prints `stream <i>: frames=<frames>` for each stream, with the number of frames whose landmarks it sent.

## Output Metadata

For every frame, each stream sends two metadata messages with the same timestamp and frame ID. A frame with nobody in it sends empty messages, which clears the overlay.

`pose-estimation` carries each person's box and 33 named landmarks, in source-frame pixels (`keypoints`) and in 3D world coordinates (`world_keypoints`). `bbox` is `[x, y, width, height]` in pixels. `confidence` is the person box's score: YOLO26's score on a frame it detected the person in, otherwise the presence of the pose the box was tracked from. `presence` is BlazePose's probability that the crop contains a person, and each landmark `confidence` is the probability that the landmark is present and visible:

```json
{
  "stream_id": "stream0",
  "poses": [
    {
      "id": "pose_1",
      "label": "person",
      "presence": 0.99,
      "confidence": 0.91,
      "bbox": [120, 80, 240, 520],
      "keypoints": [
        {"name": "nose", "x": 242, "y": 135, "confidence": 0.98}
      ],
      "world_keypoints": [
        {"name": "nose", "x": 0.01, "y": -0.42, "z": -0.08, "confidence": 0.98}
      ]
    }
  ]
}
```

`auxiliary-visualization` repeats the world landmarks for Insight's 3D Pose panel:

```json
{
  "schema_version": 1,
  "id": "world-pose",
  "renderer": "blazepose-3d",
  "title": "3D Pose",
  "stream_id": "stream0",
  "payload": {
    "poses": [
      {
        "id": "pose_1",
        "presence": 0.99,
        "keypoints": [
          {"name": "nose", "x": 0.01, "y": -0.42, "z": -0.08, "confidence": 0.98}
        ]
      }
    ]
  }
}
```
