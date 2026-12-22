# Single Stream Instance Segmenter

## Metadata

| Field | Value |
| --- | --- |
| Category | segmentation |
| Difficulty | Intermediate |
| Tags | segmentation, yolo26, instance-segmentation, rtsp, insight |
| Languages | C++, Python |
| Status | stable |
| Binary Name | single-stream-instance-segmenter |
| Model | yolo26m_seg (w16a16) |

## Concept

Segments the objects in one H.264, H.265, or MJPEG RTSP stream with a YOLO26 segmentation model, and sends the video and each instance's outline to Insight.

![single-stream-instance-segmenter graph topology](../../../portal/assets/examples/segmentation/single-stream-instance-segmenter/topology.svg)

The application connects one `RtspEncodedInput` to both `SimaDecode` and `VideoSender` with `Graph::connect()`, and sets `VideoSenderOptions::Passthrough`. One RTSP connection then feeds both the model and Insight, and the DevKit encodes no video for Insight.

The `Model` sets `BoxDecodeType::YoloV26Seg`, and the application reads each instance's box and mask from the `segments` output with `decode_segmentation`. The application traces each mask as an outline in frame pixels. `MetadataSender` sends the outlines with the frame's timestamp, so Insight draws them on the frame they came from.

## Preview

![Single stream instance segmenter preview](../../../portal/assets/examples/segmentation/single-stream-instance-segmenter/image.png)

## Prerequisites

- `sima-cli` ([documentation](https://developer.sima.ai/software/tools/sima-cli/)) on the Modalix DevKit, or in a Neat SDK container paired with it.
- An RTSP stream in H.264, H.265, or MJPEG.
- [Insight](https://developer.sima.ai/software/tools/insight/) running on a host the DevKit can reach. `Configure` names its host and ports.

## Install Apps

Install on the Modalix DevKit, or under `/workspace` in a Neat SDK container paired with it. Only the example itself must run on the DevKit. `sima-cli neat install apps` also offers to install the compatible Neat Library and Insight, and skips them when they are up to date. To keep the Neat Library and Insight you have without being asked, run the install as `NEAT_APPS_SKIP_DEPENDENCIES=1 sima-cli neat install apps`. Use it only when the installed Neat Library already matches the bundle. See [Install Apps](https://github.com/sima-neat/apps/blob/main/README.md#install-apps).

Install the latest Neat Apps runtime and enter the installed bundle:

```bash
sima-cli neat install apps
cd prebuilt-apps
APP_DIR=examples/segmentation/single-stream-instance-segmenter
```

Run the remaining commands from `prebuilt-apps/`.

## Prepare the Model

The [model browser](https://developer.sima.ai/models/) has the YOLO26 segmentation models in five sizes, from `yolo26n_seg` (nano) to `yolo26x_seg` (extra large). The default model is `yolo26m_seg` with the `w16a16` variant. Download it and unpack it with `sima-cli` 2.1.20 or newer:

```bash
sima-cli models download --id yolo26m_seg --variant w16a16
unzip -o models/yolo26m_seg/w16a16/yolo26m_seg_w16a16_default.zip -d models/yolo26m_seg/w16a16
```

The download is a ZIP file with the model package and its license. `unzip` puts the model package, `models/yolo26m_seg/w16a16/yolo26m_seg_w16a16_mpk.tar.gz`, next to the ZIP file. The shipped `model.path` already names that file.

| ID | Variants | Role |
| --- | --- | --- |
| `yolo26m_seg` | `w8a8`, `w8a16`, `w16a16` | Default (`w16a16`) |
| `yolo26n_seg` | `w8a8`, `w8a16`, `w16a16` | Supported |
| `yolo26s_seg` | `w8a8`, `w8a16`, `w16a16` | Supported |
| `yolo26l_seg` | `w8a16`, `w16a16` | Supported |
| `yolo26x_seg` | `w8a8`, `w8a16`, `w16a16` | Supported |

A variant names the number format the model was compiled with. `w8a8` stores the weights and the activations as 8-bit integers. `w8a16` stores the weights as 8-bit integers and the activations in BF16, a 16-bit floating-point format. `w16a16` stores both in BF16. The model browser lists the accuracy and speed of each size and variant.

To use another model, download it in the `w16a16` variant. The loop downloads every model it lists, so delete from the list each ID that you do not use:

```bash
for id in yolo26n_seg yolo26s_seg yolo26l_seg yolo26x_seg; do
  sima-cli models download --id ${id} --variant w16a16
  unzip -o models/${id}/w16a16/${id}_w16a16_default.zip -d models/${id}/w16a16
done
```

Then set `model.path` in `${APP_DIR}/src/common/config.yaml` to the package of the model you use:

- `yolo26n_seg`: `../../../../../models/yolo26n_seg/w16a16/yolo26n_seg_w16a16_mpk.tar.gz`
- `yolo26s_seg`: `../../../../../models/yolo26s_seg/w16a16/yolo26s_seg_w16a16_mpk.tar.gz`
- `yolo26l_seg`: `../../../../../models/yolo26l_seg/w16a16/yolo26l_seg_w16a16_mpk.tar.gz`
- `yolo26x_seg`: `../../../../../models/yolo26x_seg/w16a16/yolo26x_seg_w16a16_mpk.tar.gz`

If the model fails to load, check that `model.path` names the `_mpk.tar.gz` file that `unzip` made, not the ZIP file. `model.path` starts at the config file.

## Prepare the Input

[Insight](https://developer.sima.ai/software/tools/insight/) hosts the input stream and shows the video and outlines. In the Insight Web UI, install `catalog/sj_intersection/sj_intersection_1080p30_30fps_h264.mp4` from the catalog, start it at 30 FPS, and copy its RTSP URL into `input.source`. Use a host and port that the DevKit can reach, not `localhost`.

The C++ and the Python application print each error with the prefix `[ERR] `, which the messages below leave out. If the run prints `failed to probe RTSP frame size: <url>; set input.width and input.height` or `failed to probe RTSP frame rate: <url>; set input.fps`, check the URL from the DevKit. If the stream plays but does not report its size or rate, set the keys that the message names, as `Configure` says.

## Configure

Open `${APP_DIR}/src/common/config.yaml` and set:

- `input.source` holds `rtsp://<rtsp-source-ip>:<port>/<stream-name>`. Set it to the RTSP URL from `Prepare the Input`.
- `input.codec` holds `h264`. Set it to the codec of the stream: `h264`, `h265`, or `mjpeg`.
- `input.width`, `input.height`, and `input.fps` hold `0`, so the application reads each value from the RTSP stream. Set a value only for a stream that does not report it. The application uses a value set here as it is, so it must match the stream.
- `output.insight.host` holds `<insight-host-ip>`. Set it to the address of the Insight host as the DevKit reaches it.
- `output.insight.video_port_base` holds `9000`, and `output.insight.metadata_port_base` holds `9100`. Set them to the video and metadata ports of Insight channel 0, from the `videoUDP` and `metadataUDP` ranges that `neat --json` reports. To show the stream on another channel, add the channel's number to both ports.
- If Insight shows the video but no outlines, check `output.insight.metadata_port_base` against the metadata port of the Insight channel.
- If the run ends with `<count> metadata messages dropped`, the socket buffer was full and the outlines of that many frames did not reach Insight. The run went on with the next frame.
- If Insight shows the video without outlines on the objects in view, lower `inference.min_score`. A smaller model finds fewer objects at the shipped value.
- If duplicate outlines remain on one object, lower `inference.nms_iou`.
- If a crowded frame shows fewer outlines than objects, raise `inference.max_detections`, the number of instances the application keeps per frame.
- If the closing line counts segments over the metadata budget, a frame held more outlines than fit in 32 KB of metadata. The application left out the outlines with the lowest scores, and the run went on.
- `inference.frames` holds `0`, so the run goes on until you stop it with Ctrl-C. Set a positive number of results for a run that ends by itself.

## Run

### C++

```bash
./${APP_DIR}/src/cpp/pre-built/single-stream-instance-segmenter \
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

The Insight channel that `output.insight.video_port_base` and `output.insight.metadata_port_base` select shows the video of the stream with an outline and a class label on each detected instance. When the run stops, it prints `sent <results> results to Insight, <left-out> segments over the metadata budget`, where `<results>` is above 0 and `<left-out>` stays at or near 0.
