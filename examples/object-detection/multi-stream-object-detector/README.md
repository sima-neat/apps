# Multi-Stream Object Detector

## Metadata

| Field | Value |
| --- | --- |
| Category | object-detection |
| Difficulty | Advanced |
| Tags | object-detection, rtsp, multistream, insight, yolo26 |
| Languages | C++, Python |
| Status | stable |
| Binary Name | multi-stream-object-detector |
| Model | yolo26m (w8a8) |

## Concept

Runs one YOLO26 object detector on several RTSP streams. Each stream's video and detection boxes go to Insight on their own channel.

![multi-stream-object-detector graph topology](../../../portal/assets/examples/object-detection/multi-stream-object-detector/topology.svg)

The application pulls every result from the `detections` output and turns its box tensor into boxes. The result's stream ID picks the stream's `MetadataSender`, which sends the boxes to that stream's Insight channel.

For each stream, the application connects one `RtspEncodedInput` to both `SimaDecode` and `VideoSender` with `Graph::connect()`, and sets `VideoSenderOptions::Passthrough`. Each stream then needs one RTSP connection, and the DevKit encodes no video for Insight. The link from each `SimaDecode` to the shared `Model` uses `GraphLinkPolicy::RealtimeLatestByStream`, which keeps only the newest frame of each stream.

## Preview

![Four live RTSP streams with detection boxes in Insight](../../../portal/assets/examples/object-detection/multi-stream-object-detector/image.png)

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
APP_DIR=examples/object-detection/multi-stream-object-detector
```

Run the remaining commands from `prebuilt-apps/`.

## Prepare the Model

The default model is `yolo26m` with the `w8a8` variant. Download it from the [model browser](https://developer.sima.ai/models/) and unpack it with `sima-cli` 2.1.20 or newer:

```bash
sima-cli models download --id yolo26m --variant w8a8
unzip -o models/yolo26m/w8a8/yolo26m_w8a8_default.zip -d models/yolo26m/w8a8
```

The download is a ZIP file with the model package and its license. `unzip` puts the model package, `models/yolo26m/w8a8/yolo26m_w8a8_mpk.tar.gz`, next to the ZIP file. The shipped `model.path` already points to that file, `../../../../../models/yolo26m/w8a8/yolo26m_w8a8_mpk.tar.gz`, because a relative `model.path` starts at the config file.

| ID | Variants | Role |
| --- | --- | --- |
| `yolo26m` | `w8a8`, `w8a16`, `w16a16` | Default (`w8a8`) |
| `yolo26n` | `w8a8`, `w8a16`, `w16a16` | Supported |
| `yolo26s` | `w8a8`, `w8a16`, `w16a16` | Supported |
| `yolo26l` | `w8a16`, `w16a16` | Supported |
| `yolo26x` | `w8a8`, `w8a16`, `w16a16` | Supported |

A variant names the number format the model was compiled with. `w8a8` stores the weights and the activations as 8-bit integers. `w8a16` stores the weights as 8-bit integers and the activations in BF16, a 16-bit floating-point format. `w16a16` stores both in BF16. The model browser lists the accuracy and speed of each size and variant.

To use another model, download it in the `w8a8` variant. `yolo26l` has no `w8a8`, so download it in `w8a16`. The loop downloads every model it lists, so delete from the list each ID that you do not use. Skip the `yolo26l` commands if you do not use it:

```bash
for id in yolo26n yolo26s yolo26x; do
  sima-cli models download --id ${id} --variant w8a8
  unzip -o models/${id}/w8a8/${id}_w8a8_default.zip -d models/${id}/w8a8
done
sima-cli models download --id yolo26l --variant w8a16
unzip -o models/yolo26l/w8a16/yolo26l_w8a16_default.zip -d models/yolo26l/w8a16
```

Then set `model.path` in `${APP_DIR}/src/common/config.yaml` to the package of the model you use, the `.tar.gz` file and not the ZIP file:

- `yolo26n`: `../../../../../models/yolo26n/w8a8/yolo26n_w8a8_mpk.tar.gz`
- `yolo26s`: `../../../../../models/yolo26s/w8a8/yolo26s_w8a8_mpk.tar.gz`
- `yolo26l`: `../../../../../models/yolo26l/w8a16/yolo26l_w8a16_mpk.tar.gz`
- `yolo26x`: `../../../../../models/yolo26x/w8a8/yolo26x_w8a8_mpk.tar.gz`

All streams share one model, so a slower model gives each stream fewer results per second. For a box on every frame with a larger model, use fewer streams.

## Prepare the Input

[Insight](https://developer.sima.ai/software/tools/insight/) hosts the input streams and shows the video and metadata. In the Insight Web UI, install these four videos from the catalog. Start each at 30 FPS in its own source slot, and copy the RTSP URLs into `input.source` in this order:

1. `catalog/sj_almaden_street/sj_almaden_street_1080p30_30fps_h264.mp4`: a street corner
2. `catalog/sj_highway/sj_highway_1080p30_30fps_h264.mp4`: highway traffic
3. `catalog/sj_highway2/sj_highway2_1080p30_30fps_h264.mp4`: highway traffic from above
4. `catalog/sj_train_cars/sj_train_cars_1080p30_30fps_h264.mp4`: a light-rail crossing from above

For H.265, use the files of the same names that end in `_hevc.mp4`. When Insight runs on another machine, use a host and port that the DevKit can reach, not `localhost`.

The C++ and the Python application print each error with the prefix `[ERR] `, which the messages below leave out.

- If the run prints `every input.source stream needs the same frame size, because the streams share one model: <url> is <width>x<height>, <url> is <width>x<height>`, use streams of one size.
- If the run prints `failed to probe RTSP frame size: <url>; set input.width and input.height` or `failed to probe RTSP frame rate: <url>; set input.fps`, check the URL from the DevKit. If the stream plays but does not report that value, set the keys that the message names.

## Configure

Open `${APP_DIR}/src/common/config.yaml` and set:

- `input.source` holds four placeholders, from `<rtsp-url-1>` to `<rtsp-url-4>`. Set each entry to an RTSP URL from `Prepare the Input`. Add or remove entries to change the number of streams.
- `input.codec` holds `h264`. Set it to `h265` for H.265 streams. Every stream uses this codec.
- `input.width`, `input.height`, and `input.fps` hold 0, which reads each value from the stream. Set a value only for a stream that does not report it.
- For a stream at a fractional rate, such as 30000/1001, keep `input.fps` at 0, because a whole-number rate fails the build.
- `output.insight.host` holds `<insight-host-ip>`. Set it to the address of the Insight host as the DevKit reaches it.
- `output.insight.video_port_base` holds `9000`, and `output.insight.metadata_port_base` holds `9100`. Set them to the video and metadata ports of Insight channel 0, from the `videoUDP` and `metadataUDP` ranges that `neat --json` reports. Stream `i`, counted from 0, sends to each port plus `i`, so it shows on channel `i`. To start at another channel, add the channel's number to both ports.
- If the Insight tile stays empty while the run reports no error, check that `output.insight.host` and both ports match what Insight listens on.
- If the run ends with `[stream <i>] <count> metadata messages dropped`, the socket buffer was full and those boxes did not reach Insight. The run went on without them.
- To send only the boxes, set `output.video_enabled` to `false`.
- If objects are missed, lower `inference.min_score`. If boxes appear on the background, raise it.
- If one object gets two boxes, lower `inference.nms_iou`. If the boxes of objects that overlap, such as people in a crowd, disappear, raise it.
- `inference.frames` holds `0`, so the run goes on until you stop it with Ctrl-C. Set a positive number of frames for a run that ends once each stream sent that many.

## Run

### C++

```bash
./${APP_DIR}/src/cpp/pre-built/multi-stream-object-detector \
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

Insight shows one channel per `input.source` entry, from the channel that `output.insight.video_port_base` and `output.insight.metadata_port_base` select. Each channel shows that stream's video with a box and a class label on each detected object. When it stops, the application prints `[stream <i>] processed=<count>` for each stream.
