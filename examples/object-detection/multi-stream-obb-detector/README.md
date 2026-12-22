# Multi-Stream OBB Detector

## Metadata

| Field | Value |
| --- | --- |
| Category | object-detection |
| Difficulty | Advanced |
| Tags | object-detection, oriented-boxes, aerial, rtsp, multistream, insight, yolo26, yolov8, yolo11 |
| Languages | C++, Python |
| Status | stable |
| Binary Name | multi-stream-obb-detector |
| Model | yolo26n_obb (w8a8) |

## Concept

Runs one YOLO26, YOLOv8, or YOLO11 oriented-box detector on several RTSP streams of top-down aerial video. Each stream's video and rotated boxes go to Insight on their own channel.

![multi-stream-obb-detector graph topology](../../../portal/assets/examples/object-detection/multi-stream-obb-detector/topology.svg)

An oriented bounding box (OBB) turns with the object. It fits ships, planes, and vehicles seen from above, which an upright box would cover with mostly background. The model detects the 15 DOTA classes in `support/labels/dota15.txt`, such as plane, ship, storage tank, and small vehicle. The application pulls every result from the `detections` output and turns its rotated box tensor into rotated boxes. The result's stream ID picks the stream's `MetadataSender`, which sends the boxes to that stream's Insight channel.

For each stream, the application connects one `RtspEncodedInput` to both `SimaDecode` and `VideoSender` with `Graph::connect()`, and sets `VideoSenderOptions::Passthrough`. Each stream then needs one RTSP connection, and the DevKit encodes no video for Insight. The link from each `SimaDecode` to the shared `Model` uses `GraphLinkPolicy::RealtimeLatestByStream`, which keeps only the newest frames of each stream. A busy model then does not hold back any stream's source or video.

## Preview

![Multi-stream OBB detector preview](../../../portal/assets/examples/object-detection/multi-stream-obb-detector/image.png)

## Prerequisites

- `sima-cli` ([documentation](https://developer.sima.ai/software/tools/sima-cli/)) on the Modalix DevKit, or in a Neat SDK container paired with it.
- [Insight](https://developer.sima.ai/software/tools/insight/) running on a host the DevKit can reach, in a version that draws `oriented_bbox`. It streams the input videos and shows the output. `Configure` names its host and ports.
- If Insight shows upright boxes, the installed Insight does not draw `oriented_bbox`. Update Insight.
- For MJPEG streams, view the video with an Insight version that shows JPEG channels.
- For H.265, the computer that shows Insight needs hardware HEVC decoding.

## Install Apps

Install on the Modalix DevKit, or under `/workspace` in a Neat SDK container paired with it. Only the example itself must run on the DevKit. `sima-cli neat install apps` also offers to install the compatible Neat Library and Insight, and skips them when they are up to date. To keep the Neat Library and Insight you have without being asked, run the install as `NEAT_APPS_SKIP_DEPENDENCIES=1 sima-cli neat install apps`. Use it only when the installed Neat Library already matches the bundle. See [Install Apps](https://github.com/sima-neat/apps/blob/main/README.md#install-apps).

Install the latest Neat Apps runtime and enter the installed bundle:

```bash
sima-cli neat install apps
cd prebuilt-apps
APP_DIR=examples/object-detection/multi-stream-obb-detector
```

Run the remaining commands from `prebuilt-apps/`.

## Prepare the Model

The [model browser](https://developer.sima.ai/models/) has the YOLO26, YOLOv8, and YOLO11 oriented-box models in five sizes each, from n (nano) to x (extra large). The default model is `yolo26n_obb` with the `w8a8` variant. Download it and unpack it with `sima-cli` 2.1.20 or newer:

```bash
sima-cli models download --id yolo26n_obb --variant w8a8
unzip -o models/yolo26n_obb/w8a8/yolo26n_obb_w8a8_default.zip -d models/yolo26n_obb/w8a8
```

The download is a ZIP file with the model package and its license. `unzip` puts the model package, `models/yolo26n_obb/w8a8/yolo26n_obb_w8a8_mpk.tar.gz`, next to the ZIP file. The shipped `model.path` already points to that file, `../../../../../models/yolo26n_obb/w8a8/yolo26n_obb_w8a8_mpk.tar.gz`, because a relative `model.path` starts at the config file.

| ID | Variants | `model.id` | Role |
| --- | --- | --- | --- |
| `yolo26n_obb` | `w8a8`, `w16a16` | `yolo26` | Default (`w8a8`) |
| `yolo26s_obb` | `w8a8`, `w8a16`, `w16a16` | `yolo26` | Supported |
| `yolo26m_obb` | `w8a8`, `w16a16` | `yolo26` | Supported |
| `yolo26l_obb` | `w8a8`, `w8a16`, `w16a16` | `yolo26` | Supported |
| `yolo26x_obb` | `w8a8`, `w16a16` | `yolo26` | Supported |
| `yolov8n_obb` | `w8a8`, `w16a16` | `yolov8` | Supported |
| `yolov8s_obb` | `w8a8`, `w16a16` | `yolov8` | Supported |
| `yolov8m_obb` | `w8a8`, `w16a16` | `yolov8` | Supported |
| `yolov8l_obb` | `w8a8`, `w16a16` | `yolov8` | Supported |
| `yolov8x_obb` | `w8a8`, `w16a16` | `yolov8` | Supported |
| `yolo11n_obb` | `w8a8`, `w16a16` | `yolo11` | Supported |
| `yolo11s_obb` | `w8a8`, `w16a16` | `yolo11` | Supported |
| `yolo11m_obb` | `w8a8`, `w16a16` | `yolo11` | Supported |
| `yolo11l_obb` | `w8a8`, `w16a16` | `yolo11` | Supported |
| `yolo11x_obb` | `w8a8`, `w16a16` | `yolo11` | Supported |

A variant names the number format the model was compiled with. `w8a8` stores the weights and the activations as 8-bit integers. `w8a16` stores the weights as 8-bit integers and the activations in BF16, a 16-bit floating-point format. `w16a16` stores both in BF16. The model browser lists the accuracy and speed of each size and variant.

To use another model, download it in the `w8a8` variant. The loop downloads every model it lists, so delete from the list each ID that you do not use:

```bash
for id in yolo26s_obb yolo26m_obb yolo26l_obb yolo26x_obb yolov8n_obb yolov8s_obb yolov8m_obb yolov8l_obb yolov8x_obb yolo11n_obb yolo11s_obb yolo11m_obb yolo11l_obb yolo11x_obb; do
  sima-cli models download --id ${id} --variant w8a8
  unzip -o models/${id}/w8a8/${id}_w8a8_default.zip -d models/${id}/w8a8
done
```

Then set `model.path` in `${APP_DIR}/src/common/config.yaml` to the package of the model you use, the `.tar.gz` file and not the ZIP file:

- `yolo26s_obb`: `../../../../../models/yolo26s_obb/w8a8/yolo26s_obb_w8a8_mpk.tar.gz`
- `yolo26m_obb`: `../../../../../models/yolo26m_obb/w8a8/yolo26m_obb_w8a8_mpk.tar.gz`
- `yolo26l_obb`: `../../../../../models/yolo26l_obb/w8a8/yolo26l_obb_w8a8_mpk.tar.gz`
- `yolo26x_obb`: `../../../../../models/yolo26x_obb/w8a8/yolo26x_obb_w8a8_mpk.tar.gz`
- `yolov8n_obb`: `../../../../../models/yolov8n_obb/w8a8/yolov8n_obb_w8a8_mpk.tar.gz`
- `yolov8s_obb`: `../../../../../models/yolov8s_obb/w8a8/yolov8s_obb_w8a8_mpk.tar.gz`
- `yolov8m_obb`: `../../../../../models/yolov8m_obb/w8a8/yolov8m_obb_w8a8_mpk.tar.gz`
- `yolov8l_obb`: `../../../../../models/yolov8l_obb/w8a8/yolov8l_obb_w8a8_mpk.tar.gz`
- `yolov8x_obb`: `../../../../../models/yolov8x_obb/w8a8/yolov8x_obb_w8a8_mpk.tar.gz`
- `yolo11n_obb`: `../../../../../models/yolo11n_obb/w8a8/yolo11n_obb_w8a8_mpk.tar.gz`
- `yolo11s_obb`: `../../../../../models/yolo11s_obb/w8a8/yolo11s_obb_w8a8_mpk.tar.gz`
- `yolo11m_obb`: `../../../../../models/yolo11m_obb/w8a8/yolo11m_obb_w8a8_mpk.tar.gz`
- `yolo11l_obb`: `../../../../../models/yolo11l_obb/w8a8/yolo11l_obb_w8a8_mpk.tar.gz`
- `yolo11x_obb`: `../../../../../models/yolo11x_obb/w8a8/yolo11x_obb_w8a8_mpk.tar.gz`

Also set `model.id` to the model's family from the table, because the model package does not name its decoder. For YOLOv8 and YOLO11, the application removes overlapping boxes with rotated non-maximum suppression. YOLO26 needs no overlap removal.

All streams share one model, so a slower model gives each stream fewer results per second. For a box on every frame with a larger model, use fewer streams.

## Prepare the Input

[Insight](https://developer.sima.ai/software/tools/insight/) hosts the input streams and shows the video and metadata. No catalog video fits, because the catalog videos are filmed at street level and the model was trained on overhead images, so it finds little in them. Use a top-down aerial video, such as drone or satellite footage, in H.264, H.265, or MJPEG. In the Insight Web UI, upload the video, start it in one source slot per stream, and copy each slot's RTSP URL into `input.source`. Every stream can play the same video. Use a host and port that the DevKit can reach, not `localhost`.

Every stream needs the same frame size, because the streams share one model. Use a 16:9 size, such as 1280x720 or 1920x1080, because oriented boxes need a frame that scales to the model input with whole-pixel sides.

The C++ and the Python application print each error with the prefix `[ERR] `, which the messages below leave out.

- If the run prints `every input.source stream needs the same frame size, because the streams share one model: <url> is <width>x<height>, <url> is <width>x<height>`, use streams of one size.
- If the run fails with `oriented boxes require equal authoritative affine scales`, the frame size does not scale to the model input by one factor on both axes, as with a 640x512 stream. Re-encode the stream to a size such as 1280x720.
- If the run prints `failed to probe RTSP frame size: <url>; set input.width and input.height` or `failed to probe RTSP frame rate: <url>; set input.fps`, check the URL from the DevKit. If the stream plays but does not report that value, set the keys that the message names.
- If the run stops with `detections output closed unexpectedly`, a stream ended or dropped. The message names the cause after it when the run reports one. Check that each source slot still plays and that the DevKit reaches its URL, then run again.
- If Insight shows few or no boxes, check that the video looks straight down at the ground.

## Configure

Open `${APP_DIR}/src/common/config.yaml` and set:

- `input.source` holds two placeholders, `<rtsp-url-1>` and `<rtsp-url-2>`. Set each entry to an RTSP URL from `Prepare the Input`. Add or remove entries to change the number of streams.
- `input.codec` holds `h264`. Set it to `h265` or `mjpeg` for streams in that codec. Every stream uses this codec.
- `input.width`, `input.height`, and `input.fps` hold 0, which reads each value from the stream. Set a value only for a stream that does not report it.
- For a stream at a fractional rate, such as 30000/1001, keep `input.fps` at 0, because a whole-number rate fails the build.
- `output.insight.host` holds `<insight-host-ip>`. Set it to the address of the Insight host as the DevKit reaches it.
- `output.insight.video_port_base` holds `9000`, and `output.insight.metadata_port_base` holds `9100`. Set them to the video and metadata ports of Insight channel 0, from the `videoUDP` and `metadataUDP` ranges that `neat --json` reports. Stream `i`, counted from 0, sends to each port plus `i`, so it shows on channel `i`. To start at another channel, add the channel's number to both ports.
- If the Insight tile stays empty while the run reports no error, check that `output.insight.host` and both ports match what Insight listens on.
- If the run ends with `[stream <i>] <count> metadata messages dropped`, the socket buffer was full and those boxes did not reach Insight. The run went on without them.
- If objects are missed, lower `inference.min_score`. If boxes appear on the background, raise it.
- If boxes are missing in a dense scene, raise `inference.max_detections`. Keep it at or below about 400 boxes, the number that fits in one metadata message, as its config comment says. If the run stops with an error that contains `MetadataSender payload exceeds 65507 bytes`, lower it.
- `inference.frames` holds `0`, so the run goes on until you stop it with Ctrl-C. Set a positive number of frames for a run that ends once each stream sent that many.

## Run

### C++

```bash
./${APP_DIR}/src/cpp/pre-built/multi-stream-obb-detector \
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

Insight shows one channel per `input.source` entry, from the channel that `output.insight.video_port_base` and `output.insight.metadata_port_base` select, with that stream's video and a rotated box and a class label on each detected object. When it stops, the application prints `[stream <i>] processed=<count>` for each stream, with the number of frames whose boxes it sent.
