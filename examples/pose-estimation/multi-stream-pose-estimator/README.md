# Multi-Stream Pose Estimator

## Metadata

| Field | Value |
| --- | --- |
| Category | pose-estimation |
| Difficulty | Advanced |
| Tags | pose-estimation, keypoints, rtsp, multistream, insight, yolo26 |
| Languages | C++, Python |
| Status | stable |
| Binary Name | multi-stream-pose-estimator |
| Model | yolo26m_pose (w8a8) |

## Concept

Estimates 17-point COCO poses in up to four RTSP streams with one shared YOLO26 Pose model, and sends each stream's video and poses to Insight.

![multi-stream-pose-estimator graph topology](../../../portal/assets/examples/pose-estimation/multi-stream-pose-estimator/topology.svg)

The application pulls each frame's pose tensor from the `poses` output and turns it into poses. The result's stream ID picks the stream's `MetadataSender`, which sends the poses with the frame's timestamp, so Insight draws the skeletons on the frame they came from.

For each stream, the application connects one `RtspEncodedInput` to both `SimaDecode` and `VideoSender` with `Graph::connect()`, and sets `VideoSenderOptions::Passthrough`. Each stream then needs one RTSP connection, and the DevKit encodes no video for Insight. The link from each `SimaDecode` to the shared `Model` uses `GraphLinkPolicy::RealtimeLatestByStream`. A stream that the model falls behind on then drops frames instead of slowing the other streams. The link to `VideoSender` sends every encoded frame, so each pose message has its frame in Insight. A `VideoSender` that falls behind can then hold back its stream's decoder and slow that stream's results.

## Preview

![Multi-stream pose estimator preview](../../../portal/assets/examples/pose-estimation/multi-stream-pose-estimator/image.png)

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
APP_DIR=examples/pose-estimation/multi-stream-pose-estimator
```

Run the remaining commands from `prebuilt-apps/`.

## Prepare the Model

The [model browser](https://developer.sima.ai/models/) has the YOLO26 pose models in five sizes, from `yolo26n_pose` (nano) to `yolo26x_pose` (extra large). The default model is `yolo26m_pose` with the `w8a8` variant. Download it and unpack it with `sima-cli` 2.1.20 or newer:

```bash
sima-cli models download --id yolo26m_pose --variant w8a8
unzip -o models/yolo26m_pose/w8a8/yolo26m_pose_w8a8_default.zip -d models/yolo26m_pose/w8a8
```

The download is a ZIP file with the model package and its license. `unzip` puts the model package, `models/yolo26m_pose/w8a8/yolo26m_pose_w8a8_mpk.tar.gz`, next to the ZIP file. The shipped `model.path` already points to that file, `../../../../../models/yolo26m_pose/w8a8/yolo26m_pose_w8a8_mpk.tar.gz`, because a relative `model.path` starts at the config file.

| ID | Variants | Role |
| --- | --- | --- |
| `yolo26m_pose` | `w8a8`, `w8a16`, `w16a16` | Default (`w8a8`) |
| `yolo26n_pose` | `w8a16`, `w16a16` | Supported |
| `yolo26s_pose` | `w8a8`, `w8a16`, `w16a16` | Supported |
| `yolo26l_pose` | `w8a8`, `w8a16`, `w16a16` | Supported |
| `yolo26x_pose` | `w8a8`, `w8a16`, `w16a16` | Supported |

A variant names the number format the model was compiled with. `w8a8` stores the weights and the activations as 8-bit integers. `w8a16` stores the weights as 8-bit integers and the activations in BF16, a 16-bit floating-point format. `w16a16` stores both in BF16. The model browser lists the accuracy and speed of each size and variant.

To use another model, download it in the `w8a8` variant. `yolo26n_pose` has no `w8a8`, so download it in `w8a16`. The loop downloads every model it lists, so delete from the list each ID that you do not use. Skip the `yolo26n_pose` commands if you do not use it:

```bash
for id in yolo26s_pose yolo26l_pose yolo26x_pose; do
  sima-cli models download --id ${id} --variant w8a8
  unzip -o models/${id}/w8a8/${id}_w8a8_default.zip -d models/${id}/w8a8
done
sima-cli models download --id yolo26n_pose --variant w8a16
unzip -o models/yolo26n_pose/w8a16/yolo26n_pose_w8a16_default.zip -d models/yolo26n_pose/w8a16
```

Then set `model.path` in `${APP_DIR}/src/common/config.yaml` to the package of the model you use, the `.tar.gz` file and not the ZIP file:

- `yolo26n_pose`: `../../../../../models/yolo26n_pose/w8a16/yolo26n_pose_w8a16_mpk.tar.gz`
- `yolo26s_pose`: `../../../../../models/yolo26s_pose/w8a8/yolo26s_pose_w8a8_mpk.tar.gz`
- `yolo26l_pose`: `../../../../../models/yolo26l_pose/w8a8/yolo26l_pose_w8a8_mpk.tar.gz`
- `yolo26x_pose`: `../../../../../models/yolo26x_pose/w8a8/yolo26x_pose_w8a8_mpk.tar.gz`

## Prepare the Input

[Insight](https://developer.sima.ai/software/tools/insight/) hosts the input streams and shows the video and poses. In the Insight Web UI, install one catalog video per stream. Start each at 30 FPS in its own source slot, and copy the RTSP URLs into `input.source` in this order:

1. `catalog/person_gym_bike/person_gym_bike_1080p30_30fps_h264.mp4`: one person on an exercise bike
2. `catalog/person_gym_jumping/person_gym_jumping_1080p30_30fps_h264.mp4`: one person jumping
3. `catalog/person_gym_threadmill/person_gym_threadmill_1080p30_30fps_h264.mp4`: one person on a treadmill
4. `catalog/person_gym_workout/person_gym_workout_1080p30_30fps_h264.mp4`: one person lifting weights

For fewer streams, use the first videos of the list. When Insight runs on another machine, use a host and port that the DevKit can reach, not `localhost`.

Every stream needs the same frame size, because the streams share one model. For streams of different sizes, run one application per size. For H.265, use the files of the same names that end in `_hevc.mp4`.

The C++ and the Python application print each error with the prefix `[ERR] `, which the messages below leave out.

- If the run prints `every input.source stream needs the same frame size, because the streams share one model: <url> is <width>x<height>, <url> is <width>x<height>`, use streams of one size.
- If the run prints `failed to probe RTSP frame size: <url>; set input.width and input.height` or `failed to probe RTSP frame rate: <url>; set input.fps`, check the URL from the DevKit. If the stream plays but does not report that value, set the keys that the message names.
- If the run stops with `poses output closed unexpectedly`, a stream ended or dropped. The message names the cause after it when the run reports one. Check that each source slot still plays and that the DevKit reaches its URL, then run again.

## Configure

Open `${APP_DIR}/src/common/config.yaml` and set:

- `input.source` holds four placeholders, from `<rtsp-url-1>` to `<rtsp-url-4>`. Set one to four RTSP URLs, one per line, from `Prepare the Input`, and delete each line you do not use.
- `input.codec` holds `h264`. Set it to `h265` for H.265 streams. Every stream uses this codec.
- `input.width`, `input.height`, and `input.fps` hold 0, which reads each value from the stream. Set a value only for a stream that does not report it.
- For a stream at a fractional rate, such as 30000/1001, keep `input.fps` at 0, because a whole-number rate fails the build.
- `output.insight.host` holds `<insight-host-ip>`. Set it to the address of the Insight host as the DevKit reaches it.
- `output.insight.video_port_base` holds `9000`, and `output.insight.metadata_port_base` holds `9100`. Set them to the video and metadata ports of Insight channel 0, from the `videoUDP` and `metadataUDP` ranges that `neat --json` reports. Stream `i`, counted from 0, sends to each port plus `i`, so it shows on channel `i`. To start at another channel, add the channel's number to both ports.
- If a channel shows no video or no poses, check `output.insight.host` and the stream's two ports against the ports that Insight listens on.
- If a stream's last line reads `stream <i>: <n> metadata messages dropped`, the socket buffer was full and those pose messages did not reach Insight. The run went on without them.
- To send only the poses, set `output.video_enabled` to `false`.
- If people you expect are missing, lower `inference.min_score`.
- Keep `inference.max_detections` at 50 or below, because 50 poses fit one metadata message.
- `inference.frames` holds 0, which runs until you press Ctrl-C. Set it to a positive number, such as 200, to stop after each stream sent that many frames.

## Run

### C++

```bash
./${APP_DIR}/src/cpp/pre-built/multi-stream-pose-estimator \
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

Insight shows one channel per `input.source` entry, from the channel that `output.insight.video_port_base` and `output.insight.metadata_port_base` select. Each channel shows that stream's video and a box and a skeleton on each person. When the run stops, it prints `stream <i>: frames=<frames> poses=<poses>` for each stream.

## Output Metadata

Each stream publishes `pose-estimation` metadata. Every pose carries the person box as `[x, y, width, height]`, the person score, and the 17 COCO keypoints by name:

```json
{
  "poses": [
    {
      "label": "person",
      "confidence": 0.77,
      "bbox": [163, 403, 130, 315],
      "keypoints": [
        {
          "name": "nose",
          "x": 238,
          "y": 421,
          "confidence": 0.99
        }
      ]
    }
  ]
}
```

Keypoint coordinates are in source-frame pixels, like the box. A pose has no `id`, because the application does not follow a person across frames.
