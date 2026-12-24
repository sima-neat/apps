# Multi Stream Multi Model

## Metadata

| Field | Value |
| --- | --- |
| Category | multi-model |
| Difficulty | Advanced |
| Tags | multi-model, multi-stream, detection, segmentation, pose, yolo11, yolo26, rtsp, insight |
| Languages | C++, Python |
| Status | experimental |
| Binary Name | multi-stream-multi-model |
| Model | yolo11s (w8a8), yolo26s_seg (w8a16), yolo26m_pose (w8a8), yolo26m (w8a8) |

## Concept

Runs a different YOLO model on each of up to four RTSP cameras. Insight shows each camera's video with its detection, segmentation, or pose results.

![multi-stream-multi-model graph topology](../../../portal/assets/examples/multi-model/multi-stream-multi-model/topology.svg)

Each stream has its own `SimaDecode`, its own `Model`, and its own `Output` `results_i`, all in one graph and one `Run`. The application pulls each result, turns its tensors into objects, segments, or poses, and the stream's `MetadataSender` sends them to the stream's Insight channel. It also pulls the newest frame from `Output` `frames_i` to watch for a stalled model. If a stream's decoder sends frames and its model returns no result for 10 seconds, or 30 seconds for the first result, the application stops with an error. A paused stream sends no frames, so it can wait without a limit.

For each stream, the application connects one `RtspEncodedInput` to both `SimaDecode` and `VideoSender` with `Graph::connect()`, and sets `VideoSenderOptions::Passthrough`. Each stream then needs one RTSP connection, and the DevKit encodes no video for Insight. These plain links send every encoded frame, so each result has its frame in Insight, and a sender that falls behind holds back its stream's decoder. The link from each `SimaDecode` to its `Model` uses `GraphLinkPolicy::RealtimeLatestByStream`, so a slow model drops frames of its own stream and does not slow the other streams.

## Preview

![Multi stream multi model preview](../../../portal/assets/examples/multi-model/multi-stream-multi-model/image.png)

## Prerequisites

- `sima-cli` ([documentation](https://developer.sima.ai/software/tools/sima-cli/)) on the Modalix DevKit, or in a Neat SDK container paired with it.
- [Insight](https://developer.sima.ai/software/tools/insight/) running on a host the DevKit can reach. It streams the input videos and shows the output. `Configure` names its host and ports.
- For H.265, the computer that shows Insight needs hardware HEVC decoding.

## Install Apps

Install on the Modalix DevKit, or under `/workspace` in a Neat SDK container paired with it. Only the example itself must run on the DevKit. `sima-cli neat install apps` also offers to install the compatible Neat Library and Insight, and skips them when they are up to date. To keep the Neat Library and Insight you have without being asked, run the install as `NEAT_APPS_SKIP_DEPENDENCIES=1 sima-cli neat install apps`. Use it only when the installed Neat Library already matches the bundle. See [Install Apps](https://github.com/sima-neat/apps/blob/main/README.md#install-apps).

Install the latest Neat Apps runtime and enter the installed bundle:

```bash
sima-cli neat install apps
cd prebuilt-apps
APP_DIR=examples/multi-model/multi-stream-multi-model
```

Run the remaining commands from `prebuilt-apps/`.

## Prepare the Model

The four default models come from the [model browser](https://developer.sima.ai/models/), one per stream. These four are the tested set.

| Stream | Task | ID | Variant | `id` in the `model` entry |
| --- | --- | --- | --- | --- |
| 0 | Detection | `yolo11s` | `w8a8` | `yolov8` |
| 1 | Segmentation | `yolo26s_seg` | `w8a16` | `yolo26-seg` |
| 2 | Pose | `yolo26m_pose` | `w8a8` | `yolo26-pose` |
| 3 | Detection | `yolo26m` | `w8a8` | `yolo26` |

The variant names the number format the model was compiled with. `w8a8` stores the weights and the activations as 8-bit integers. `w8a16` stores the weights as 8-bit integers and the activations in BF16, a 16-bit floating-point format.

Download and unpack the models with `sima-cli` 2.1.20 or newer. The loop downloads every model it lists, so delete from the list each ID that no `model` entry uses. Skip the `yolo26s_seg` commands if no entry uses it:

```bash
for id in yolo11s yolo26m_pose yolo26m; do
  sima-cli models download --id ${id} --variant w8a8
  unzip -o models/${id}/w8a8/${id}_w8a8_default.zip -d models/${id}/w8a8
done
sima-cli models download --id yolo26s_seg --variant w8a16
unzip -o models/yolo26s_seg/w8a16/yolo26s_seg_w8a16_default.zip -d models/yolo26s_seg/w8a16
```

Each download is a ZIP file with the model package and its license. `unzip` puts the model package, the `_mpk.tar.gz` file, next to the ZIP file. A relative `path` starts at the config file, so the shipped `model` entries already point to these packages:

- Stream 0: `../../../../../models/yolo11s/w8a8/yolo11s_w8a8_mpk.tar.gz`
- Stream 1: `../../../../../models/yolo26s_seg/w8a16/yolo26s_seg_w8a16_mpk.tar.gz`
- Stream 2: `../../../../../models/yolo26m_pose/w8a8/yolo26m_pose_w8a8_mpk.tar.gz`
- Stream 3: `../../../../../models/yolo26m/w8a8/yolo26m_w8a8_mpk.tar.gz`

If the streams fall below the source rate, the MLA (machine learning accelerator) is oversubscribed. Use lighter models or fewer streams.

## Prepare the Input

[Insight](https://developer.sima.ai/software/tools/insight/) hosts the input streams and shows the video and metadata. In the Insight Web UI, install one catalog video per stream, each chosen for the model of its stream. Start each at 30 FPS in its own source slot, and copy the RTSP URLs into `input.source` in this order:

1. `catalog/sj_intersection/sj_intersection_1080p30_30fps_h264.mp4`: a city intersection, for the `yolo11s` detector
2. `catalog/sj_almaden_street/sj_almaden_street_1080p30_30fps_h264.mp4`: a street corner, for the `yolo26s_seg` segmenter
3. `catalog/person_gym_workout/person_gym_workout_1080p30_30fps_h264.mp4`: one person exercising, for the `yolo26m_pose` pose model
4. `catalog/sj_train_cars/sj_train_cars_1080p30_30fps_h264.mp4`: a light-rail crossing from above, for the `yolo26m` detector

For fewer streams, use the first videos of the list. When Insight runs on another machine, use a host and port that the DevKit can reach, not `localhost`.

Every stream uses the same codec, H.264 or H.265. For H.265, use the files of the same names that end in `_hevc.mp4`.

The decoder admits four 1920x1080 streams at 30 FPS. Four 1920x1080 H.265 streams at 60 FPS exceed what it admits. For such streams, lower the rate at the source or use fewer streams.

The C++ and the Python application print each error with the prefix `[ERR] `, which the messages below leave out.

- If the run prints `failed to probe RTSP frame size: <url>; set input.width and input.height` or `failed to probe RTSP frame rate: <url>; set input.fps`, check the URL from the DevKit. If the stream plays but does not report that value, set the keys that the message names.
- If the run stops with `results_<i> output closed unexpectedly`, stream `<i>` ended or dropped. In C++ the message can also name `frames_<i>`. The message names the cause after it when the run reports one. Check that each source slot still plays and that the DevKit reaches its URL, then run again.

## Configure

Open `${APP_DIR}/src/common/config.yaml` and set:

- `input.source` holds four placeholders, from `<rtsp-url-1>` to `<rtsp-url-4>`. Set one to four RTSP URLs, one per line, from `Prepare the Input`. Stream `i`, counted from 0, runs `model` entry `i`.
- `model` holds one entry per stream, in `input.source` order. Each entry sets `id` and `path`, as the table in `Prepare the Model` gives them. A detection or segmentation entry also sets `labels`, the class-label file, which the shipped entries take from `support/labels/coco80.txt`. A pose entry needs none. A relative `labels` path starts at the working directory. To run fewer streams, delete the same entries from `input.source` and `model`.
- `id` names the task and the head layout of the entry's package, because the package does not name its decoder. YOLO11 packages carry the YOLOv8 heads, so they take `yolov8`, `yolov8-seg`, or `yolov8-pose`. YOLO26 packages take `yolo26`, `yolo26-seg`, or `yolo26-pose`.
- If boxes appear in about the right places but at the wrong sizes, the entry's `id` does not match its package's heads. Check it against the table in `Prepare the Model`.
- If the run stops with `stream <i>: model <path> returned no result for 10 s while its decoder sent frames`, the model of stream `<i>` stopped. Check its package and its `id`, then run again. The same message with `30 s` means the model never returned its first result.
- `input.codec` holds `h264`. Set it to `h265` for H.265 streams. Every stream uses this codec.
- `input.width`, `input.height`, and `input.fps` hold 0, which reads each value from the stream. Set a value only for a stream that does not report it.
- `output.insight.host` holds `<insight-host-ip>`. Set it to the address of the Insight host as the DevKit reaches it.
- `output.insight.video_port_base` holds `9000`, and `output.insight.metadata_port_base` holds `9100`. Set them to the video and metadata ports of Insight channel 0, from the `videoUDP` and `metadataUDP` ranges that `neat --json` reports. Stream `i`, counted from 0, sends to each port plus `i`, so it shows on channel `i`. To start at another channel, add the channel's number to both ports.
- If a channel shows no video or no results, check `output.insight.host` and the stream's two ports against the ports that Insight listens on. Make sure that no other application sends to the same ports.
- If the run ends with `[stream <i>] <count> metadata messages dropped`, the network buffer was full and those results did not reach Insight. The run went on without them.
- If the run ends with a positive `left_out` for a stream, some frames had more results than fit one metadata message, and the application left out the lowest-confidence ones. Lower `inference.max_detections` or raise `inference.min_score`.
- `inference.frames` holds `0`, so the run goes on until you stop it with Ctrl-C. Set a positive number for a run that ends once each stream sent that many results.

## Run

### C++

```bash
./${APP_DIR}/src/cpp/pre-built/multi-stream-multi-model \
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

Insight shows one channel per `input.source` entry, from the channel that `output.insight.video_port_base` and `output.insight.metadata_port_base` select. Each channel shows that stream's video, with boxes on a detection channel, mask outlines on the segmentation channel, and skeletons on the pose channel. When it stops, the application prints `[stream <i>] processed=<count> left_out=<count>` for each stream.
