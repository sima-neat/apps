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

```text
How does a frame move through multi-stream-object-detector?

╭┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄╮
┆ RUN                                                             ┆
┆  ┌──────────────────────┐  encoded frames  ┌──────────────────┐ ┆
┆  │ RtspEncodedInput × N │─────────────────►│ VideoSender × N  │──────┐
┆  └──────────────────────┘  every frame     └──────────────────┘ ┆    │
┆             │ encoded frames                                    ┆    │ video
┆             ▼                                                   ┆    │
┆  ┌──────────────────────┐                                       ┆    │
┆  │ SimaDecode × N       │                                       ┆    │
┆  └──────────────────────┘                                       ┆    │
┆             │ NV12, latest/stream                               ┆    │
┆             ▼                                                   ┆    │
┆  ┌──────────────────────┐                                       ┆    │
┆  │ YOLO26 Model         │  one model for every stream           ┆    │
┆  └──────────────────────┘                                       ┆    │
┆             │ BBOX tensor                                       ┆    │
┆             ▼                                                   ┆    │
┆  ┌──────────────────────┐                                       ┆    │
┆  │ Output "detections"  │                                       ┆    │
┆  └──────────────────────┘                                       ┆    │
╰┄┄┄┄┄┄┄┄┄┄┄┄┄│┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄╯    │
              ▼ pull                                                   ▼
   ┌──────────────────────┐   boxes as JSON                     ┌──────────────┐
   │ MetadataSender × N   │────────────────────────────────────►│ Insight      │
   └──────────────────────┘                                     └──────────────┘
```

Each stream is read once. Its encoded frames go to Insight unchanged, and only the branch to the model is decoded. With `output.video_enabled: false`, the `VideoSender` is left out and Insight receives only the boxes. Every stream's decoder feeds the same model. The link into the model keeps each stream's newest frames and tags them with the stream's ID. One pull loop on `detections` sends each result to its stream's channel.

## Preview

![Four live RTSP streams with detection boxes in Insight](../../../portal/assets/examples/object-detection/multi-stream-object-detector/image.png)

## Prerequisites

- `sima-cli` 2.1.20 or newer ([documentation](https://developer.sima.ai/software/tools/sima-cli/)) on the Modalix DevKit, or in a Neat SDK container paired with it.
- H.264 or H.265 RTSP streams, all with the same frame size and frame rate.
- An [Insight](https://developer.sima.ai/software/tools/insight/) instance reachable from the DevKit.
- For H.265, the computer running the Insight viewer must support hardware HEVC decoding. Chromium has no software decoder for WebRTC H.265.

## Install Apps

Install on the Modalix DevKit, or under `/workspace` in a Neat SDK container paired with it. Only the example itself must run on the DevKit. `sima-cli neat install apps` also offers to install the compatible Neat Library and Insight, and skips them when they are up to date. To keep the Neat Library and Insight you have without being asked, run the install as `NEAT_APPS_SKIP_DEPENDENCIES=1 sima-cli neat install apps`. See [Install Apps](https://github.com/sima-neat/apps/blob/main/README.md#install-apps).

Install the latest Neat Apps runtime and enter the installed bundle:

```bash
sima-cli neat install apps
cd prebuilt-apps
APP_DIR=examples/object-detection/multi-stream-object-detector
```

Run the remaining commands from `prebuilt-apps/`.

## Prepare the Model

The default model is `yolo26m` with the `w8a8` variant. Download it and unpack it:

```bash
sima-cli models download --id yolo26m --variant w8a8
unzip -o models/yolo26m/w8a8/yolo26m_w8a8_default.zip -d models/yolo26m/w8a8
```

The download is a ZIP file with the model package and its license. `unzip` puts the model package, `models/yolo26m/w8a8/yolo26m_w8a8_mpk.tar.gz`, next to the ZIP file. The packaged `model.path` already points to that file. A relative `model.path` starts at the config file, and `../../../../../models/` from `${APP_DIR}/src/common/` is `prebuilt-apps/models/`.

The [model browser](https://developer.sima.ai/models/) has the YOLO26 detection models in five sizes, from n (nano) to x (extra large):

| ID | Variants |
| --- | --- |
| `yolo26n` | `w8a8`, `w8a16`, `w16a16` |
| `yolo26s` | `w8a8`, `w8a16`, `w16a16` |
| `yolo26m` | `w8a8`, `w8a16`, `w16a16` |
| `yolo26l` | `w8a16`, `w16a16` |
| `yolo26x` | `w8a8`, `w8a16`, `w16a16` |

To use another model, replace `yolo26m` and `w8a8` in both commands and in `model.path`. The variant is the number format the model was compiled with. `w8a8` stores weights and activations as 8-bit integers. `w8a16` keeps 8-bit integer weights and stores activations in BF16, a 16-bit float format. `w16a16` uses BF16 for both. The model browser lists the measured accuracy and speed of each size and variant.

All streams share one model, so its rate is split among them. On a Modalix DevKit at an MLA clock of 1 GHz, the C++ application with `yolo26m` w8a8 kept up with eight streams. All eight opened the same 720p H.264 URL at 30000/1001 fps. Larger sizes and 16-bit variants find more objects but run slower. A slower model also lowers the rate of boxes in Insight: `yolo26m` w16a16 gave each of four streams about 20 results/s. For a box on every frame with a larger model, use fewer streams.

## Prepare Insight

In the Insight Web UI, install or pick videos and start one stream per video. Copy their RTSP URLs into `input.source`. Use the host and UDP port ranges that `neat` reports for the output settings. Use a host and port the DevKit can reach, not `localhost`.

## Configure

Open `${APP_DIR}/src/common/config.yaml` and set:

- `input.source`: one RTSP URL per stream. Stream i goes to Insight channel i.
- `input.codec`: `h264` or `h265`, the same for every stream.
- `input.width`, `input.height`, and `input.fps`: leave each at 0 to read it from the stream. Set a value only for a stream that does not report it. Every stream needs the same frame size and frame rate, because the streams share one model.
- `output.insight.host`. Stream i sends video to `video_port_base` + i and boxes to `metadata_port_base` + i.
- `output.video_enabled`: `true` sends each stream's video to Insight. `false` sends only the boxes, and the start line shows `video=disabled`.

Keep `inference.frames` at `0` to run until you stop the application.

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

Stop the application with `Ctrl-C`.

## Expected Result

The application prints one line per stream with its source, frame size, and Insight ports, for example:

```text
[stream 0] rtsp=rtsp://<insight-host>:8554/src15 stream=1280x720@30 insight=<insight-host> video=9000 metadata=9100
[stream 1] rtsp=rtsp://<insight-host>:8554/src16 stream=1280x720@30 insight=<insight-host> video=9001 metadata=9101
[stream 2] rtsp=rtsp://<insight-host>:8554/src17 stream=1280x720@30 insight=<insight-host> video=9002 metadata=9102
[stream 3] rtsp=rtsp://<insight-host>:8554/src18 stream=1280x720@30 insight=<insight-host> video=9003 metadata=9103
```

The probe rounds the frame rate to a whole number, so a stream at 30000/1001 shows `@30` when `input.fps` is 0.

Insight shows each stream on its own channel, with a box, a label, and a score around each detected object.

When it stops, the application prints how many frames each stream processed. A positive `inference.frames` stops it after that many frames per stream. With `inference.frames: 300`, for example:

```text
[stream 0] processed=300
[stream 1] processed=300
[stream 2] processed=300
[stream 3] processed=300
```

The metadata sender does not wait for a full network buffer. It drops the message instead, and the application then prints the count, such as `[stream 0] 3 metadata messages dropped`.

## Troubleshooting

- `<config> is missing <key>` or `<key> must be <type>` names a key the config lacks or sets to the wrong type. Compare it with the packaged config.
- `input.codec: unknown value '<codec>'` lists the codecs the example reads. Use `h264` or `h265`.
- `failed to probe RTSP frame size: <url>` or `failed to probe RTSP frame rate: <url>`: a value left at 0 could not be read. Check that the URL is reachable from the DevKit itself. For a reachable stream, set the value the message names.
- `every input.source stream needs the same frame size` names two streams whose sizes differ. Use streams of one size, because they share one model.
- `branch output caps differ for framerate` (Neat Core 0.6.2) means two streams have different frame rates. Use streams of one frame rate, because they share one model.
- Few or no boxes: lower `inference.min_score` if objects are missed, and raise it if boxes appear on background.
- One object gets two boxes: lower `inference.nms_iou`. Raise it when boxes of objects that overlap, such as people in a crowd, disappear.
- No video or boxes in Insight: check the Insight host and the UDP ports.

## Source Files

- C++ reference source: `src/cpp/main.cpp`
- Python source: `src/python/main.py`
- Shared config: `src/common/config.yaml`
- Class labels: `support/labels/coco80.txt` at the root of the installed bundle
- Helpers the examples share: `support/python/sima_examples/` at the root of the installed bundle. `main.py` finds it in a folder above itself. Their C++ reference source is in `support/cpp/sima_examples/`.

The packaged C++ source is an implementation reference. Run the executable under `src/cpp/pre-built/`. The installed bundle does not include CMake files.

## Development From Source

To modify, compile, or test this example, use the [Apps contributor workflow](https://github.com/sima-neat/apps/blob/main/CONTRIBUTING.md).
