# Multi-Stream Tracker

## Metadata

| Field | Value |
| --- | --- |
| Category | tracking |
| Difficulty | Advanced |
| Tags | object-detection, yolo26, rtsp, multistream, insight, multi-object-tracking, bytetrack |
| Languages | C++, Python |
| Status | stable |
| Binary Name | multi-stream-tracker |
| Model | yolo26m (w8a8) |

## Concept

Tracks up to five classes in up to four RTSP streams with one YOLO26 model and ByteTrack, and sends the video and tracks to Insight.

![multi-stream-tracker graph topology](../../../portal/assets/examples/tracking/multi-stream-tracker/topology.svg)

The application pulls each frame's box tensor from the `detections` output and turns it into boxes. The stream's tracker gives every object of a class under `tracking` an ID that lasts across frames. `MetadataSender` sends each stream's tracks with the frame's timestamp, so Insight draws them on the frame they came from.

For each stream, the application connects one `RtspEncodedInput` to both `SimaDecode` and `VideoSender` with `Graph::connect()`, and sets `VideoSenderOptions::Passthrough`. Each stream then needs one RTSP connection, and the DevKit encodes no video for Insight. The link from each `SimaDecode` to the shared `Model` uses `GraphLinkPolicy::RealtimeLatestByStream`. A stream that the model falls behind on then drops frames instead of slowing the other streams.

Each stream runs one ByteTrack tracker per class under `tracking`, so a track never changes class, and track IDs count from 1 in each stream. A track appears in Insight once `min_confirmed_hits` detections matched it. An object gets a new ID when it stays hidden for more than `max_missing_frames` frames. It also gets one when it crosses another object of its class while both are hidden, and after a scene cut.

## Preview

![Multi-stream tracker preview](../../../portal/assets/examples/tracking/multi-stream-tracker/image.png)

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
APP_DIR=examples/tracking/multi-stream-tracker
```

Run the remaining commands from `prebuilt-apps/`.

## Prepare the Model

The [model browser](https://developer.sima.ai/models/) has the YOLO26 detection models in five sizes, from `yolo26n` (nano) to `yolo26x` (extra large). The default model is `yolo26m` with the `w8a8` variant. Download it and unpack it with `sima-cli` 2.1.20 or newer:

```bash
sima-cli models download --id yolo26m --variant w8a8
unzip -o models/yolo26m/w8a8/yolo26m_w8a8_default.zip -d models/yolo26m/w8a8
```

The download is a ZIP file with the model package and its license. `unzip` puts the model package, `models/yolo26m/w8a8/yolo26m_w8a8_mpk.tar.gz`, next to the ZIP file. The shipped `model.path` already names that file.

| ID | Variants | Role |
| --- | --- | --- |
| `yolo26m` | `w8a8`, `w8a16`, `w16a16` | Default (`w8a8`) |
| `yolo26n` | `w8a8`, `w8a16`, `w16a16` | Supported |
| `yolo26s` | `w8a8`, `w8a16`, `w16a16` | Supported |
| `yolo26l` | `w8a16`, `w16a16` | Supported |
| `yolo26x` | `w8a8`, `w8a16`, `w16a16` | Supported |

The variant is the number format that the model was compiled with. `w8a8` stores weights and activations as 8-bit integers. `w8a16` keeps 8-bit integer weights and stores activations in BF16, a 16-bit float format. `w16a16` uses BF16 for both. The model browser lists the measured accuracy and speed of each size and variant.

To use another model, download it in the `w8a8` variant. `yolo26l` has no `w8a8`, so download it in `w8a16`:

```bash
for model in yolo26n yolo26s yolo26x; do
  sima-cli models download --id "${model}" --variant w8a8
  unzip -o "models/${model}/w8a8/${model}_w8a8_default.zip" -d "models/${model}/w8a8"
done
sima-cli models download --id yolo26l --variant w8a16
unzip -o models/yolo26l/w8a16/yolo26l_w8a16_default.zip -d models/yolo26l/w8a16
```

Then set `model.path` in `${APP_DIR}/src/common/config.yaml` to the package of the model you use:

- `yolo26n`: `../../../../../models/yolo26n/w8a8/yolo26n_w8a8_mpk.tar.gz`
- `yolo26s`: `../../../../../models/yolo26s/w8a8/yolo26s_w8a8_mpk.tar.gz`
- `yolo26l`: `../../../../../models/yolo26l/w8a16/yolo26l_w8a16_mpk.tar.gz`
- `yolo26x`: `../../../../../models/yolo26x/w8a8/yolo26x_w8a8_mpk.tar.gz`

If the model fails to load, check that `model.path` names the `_mpk.tar.gz` file that `unzip` made, not the ZIP file.

## Prepare the Input

[Insight](https://developer.sima.ai/software/tools/insight/) hosts the input streams and shows the video and tracks. In the Insight Web UI, install one catalog video per stream. Start each at 30 FPS in its own source slot, and copy the RTSP URLs into `input.source` in this order:

1. `catalog/sj_intersection/sj_intersection_1080p30_30fps_h264.mp4`: a city intersection
2. `catalog/sj_intersection_san_carlos/sj_intersection_san_carlos_1080p30_30fps_h264.mp4`: an intersection by a hotel
3. `catalog/sj_train_cars/sj_train_cars_1080p30_30fps_h264.mp4`: a light-rail crossing from above
4. `catalog/sj_highway3/sj_highway3_1080p30_30fps_h264.mp4`: a wide highway

For fewer streams, use the first videos of the list. When Insight runs on another machine, use a host and port that the DevKit can reach, not `localhost`.

Every stream needs the same frame size, because the streams share one model. For streams of different sizes, run one application per size.

The application prints each error after `[ERR] `, in C++ and in Python. The messages below leave that prefix out.

- If the run prints `failed to probe RTSP frame size: <url>; set input.width and input.height` or `failed to probe RTSP frame rate: <url>; set input.fps`, check the URL from the DevKit. If the stream plays but does not report that value, set the keys that the message names.
- If the run stops with `detections output closed unexpectedly`, a stream ended or dropped. The message names the cause after it when the run reports one. Check that each source slot still plays and that the DevKit reaches its URL, then run again.

## Configure

Open `${APP_DIR}/src/common/config.yaml` and set:

- `input.source` holds four placeholders, from `<rtsp-url-1>` to `<rtsp-url-4>`. Set one to four RTSP URLs, one per line, from `Prepare the Input`, and delete each line you do not use.
- If the run prints `config.yaml has unset values:` with a list of keys, replace each placeholder in the list or delete its `input.source` line.
- `input.codec` holds `h264`. Set it to `h265` for H.265 streams. Every stream uses this codec.
- `input.width`, `input.height`, and `input.fps` hold 0, which reads each value from the stream.
- `output.insight.host` holds `<insight-host-ip>`. Set it to the address of the Insight host as the DevKit reaches it.
- `output.insight.video_port_base` holds `9000`, and `output.insight.metadata_port_base` holds `9100`. Set them to the video and metadata ports of Insight channel 0, from the `videoUDP` and `metadataUDP` ranges that `neat --json` reports. Stream `i` sends to each port plus `i`, so it shows on channel `i`. To start at another channel, add the channel's number to both ports.
- If a channel shows no video or no tracks, check `output.insight.host` and the stream's two ports against the ports that Insight listens on.
- If a stream's last line reads `stream <i>: <n> metadata messages dropped`, the network buffer was full and those tracking messages did not reach Insight. The run went on without them.
- `tracking` holds one entry for `person` and one for `car`. Set one to five entries, each with a `class` from `model.labels` and its tracker settings. Each entry needs all ten keys of a packaged entry. To track another class, copy an entry and change `class` to its label. The packaged settings suit the default `yolo26m` `w8a8` model.
- Keep `inference.min_score` at or below every class's `low_score_threshold`. Otherwise the model drops the weak detections that keep tracks alive.
- If tracks of fast objects change IDs often, lower the class's `match_iou_threshold`.
- If objects get a new ID after they were hidden, raise the class's `max_missing_frames`.
- `inference.frames` holds 0, which runs until you press Ctrl-C. Set it to a positive number, such as 200, to stop after each stream tracked that many frames.

## Run

### C++

```bash
./${APP_DIR}/src/cpp/pre-built/multi-stream-tracker \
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

Each stream's Insight channel shows its video with a box, a label, an ID, and a trail on every confirmed track. When the run stops, it prints `stream <i>: frames=<frames>` for each stream, and `<frames>` is above 0.
