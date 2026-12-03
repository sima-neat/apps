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

```text
How does a frame move through multi-stream-pose-estimator?

╭┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄╮
┆ RUN                                                                       ┆
┆  ┌──────────────────────────┐  every frame        ┌──────────────────┐    ┆
┆  │ RtspEncodedInput × N     │────────────────────►│ VideoSender × N  │────┼─────┐
┆  └──────────────────────────┘                     └──────────────────┘    ┆     │
┆             │ encoded frames                                              ┆     │
┆             ▼                                                             ┆     │ video
┆  ┌──────────────────────────┐                                             ┆     │
┆  │ SimaDecode × N           │                                             ┆     │
┆  └──────────────────────────┘                                             ┆     │
┆             │ NV12, latest/stream                                         ┆     │
┆             ▼                                                             ┆     │
┆  ┌──────────────────────────┐                                             ┆     │
┆  │ YOLO26 Pose Model        │                                             ┆     │
┆  │ (shared)                 │                                             ┆     │
┆  └──────────────────────────┘                                             ┆     │
┆             │ pose tensor                                                 ┆     │
┆             ▼                                                             ┆     │
┆  ┌──────────────────────────┐                                             ┆     │
┆  │ Output "poses"           │                                             ┆     │
┆  └──────────────────────────┘                                             ┆     │
╰┄┄┄┄┄┄┄┄┄┄┄┄┄│┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄╯     │
              ▼ pull, decode_pose, route by stream_id                             │
   ┌──────────────────────────┐                                                   ▼
   │ MetadataSender × N       │   poses as JSON                             ┌───────────┐
   │                          │────────────────────────────────────────────►│ Insight   │
   └──────────────────────────┘                                             └───────────┘
```

Each stream's encoded video goes to Insight as received, on its own channel, while its decoder feeds the shared model.
The link to the model keeps the latest frames of each stream, so a stream the model falls behind on drops frames instead of slowing the others.
The link to the video sender sends every encoded frame, so each pose message has its frame in Insight.
A video sender that falls behind can hold back its stream's decoder and slow that stream's results.
`inference.max_inflight_per_stream` and `inference.max_inflight_total` bound the frames the model holds at once.
The application pulls each frame's poses, and each pose message carries the frame's timestamp, so Insight draws the skeletons on the frame they came from.

## Preview

![Multi-stream pose estimator preview](../../../portal/assets/examples/pose-estimation/multi-stream-pose-estimator/image.png)

## Prerequisites

- `sima-cli` ([documentation](https://developer.sima.ai/software/tools/sima-cli/)) on the Modalix DevKit, or in a Neat SDK container paired with it.
- H.264 or H.265 RTSP sources matching `input.codec`, and an [Insight](https://developer.sima.ai/software/tools/insight/) URL reachable from the target.
- For H.265, the computer running the Insight viewer must support hardware HEVC decoding; Chromium does not provide a software decoder fallback for WebRTC H.265.

## Install Apps

Install on the Modalix DevKit, or under `/workspace` in a Neat SDK container paired with it. Only the example itself must run on the DevKit. `sima-cli neat install apps` also offers to install the compatible Neat Library and Insight, and skips them when they are up to date. To keep the Neat Library and Insight you have without being asked, run the install as `NEAT_APPS_SKIP_DEPENDENCIES=1 sima-cli neat install apps`. See [Install Apps](https://github.com/sima-neat/apps/blob/main/README.md#install-apps).

Install the latest Neat Apps runtime and enter the installed bundle:

```bash
sima-cli neat install apps
cd prebuilt-apps
APP_DIR=examples/pose-estimation/multi-stream-pose-estimator
```

Run the remaining commands from `prebuilt-apps/`.

## Prepare the Model

The [model browser](https://developer.sima.ai/models/) has the YOLO26 pose models in five sizes, from n (nano) to x (extra large). The default is `yolo26m_pose` with the `w8a8` variant. Download it and unpack it with `sima-cli` 2.1.20 or newer:

```bash
sima-cli models download --id yolo26m_pose --variant w8a8
unzip -o models/yolo26m_pose/w8a8/yolo26m_pose_w8a8_default.zip -d models/yolo26m_pose/w8a8
```

The download is a ZIP file with the model package and its license. `unzip` puts the model package, `models/yolo26m_pose/w8a8/yolo26m_pose_w8a8_mpk.tar.gz`, next to the ZIP file. The packaged config's `model.path` already names that `.tar.gz` file.

| ID | Variants | Role |
| --- | --- | --- |
| `yolo26m_pose` | `w8a8`, `w8a16`, `w16a16` | Default (`w8a8`) |
| `yolo26n_pose` | `w8a16`, `w16a16` | Supported |
| `yolo26s_pose` | `w8a8`, `w8a16`, `w16a16` | Supported |
| `yolo26l_pose` | `w8a8`, `w8a16`, `w16a16` | Supported |
| `yolo26x_pose` | `w8a8`, `w8a16`, `w16a16` | Supported |

To use another model, replace `yolo26m_pose` and `w8a8` in both commands and in `model.path`, which names the `.tar.gz` file, not the ZIP file. The variant is the number format the model was compiled with: `w8a8` stores weights and activations as 8-bit integers, `w8a16` keeps 8-bit integer weights and stores activations in BF16, a 16-bit float format, and `w16a16` uses BF16 for both. The model browser lists the measured accuracy and speed of each size and variant.

## Prepare Insight

[Insight](https://developer.sima.ai/software/tools/insight/) can host the input streams and render the poses. In the Insight Web UI, add videos from the Insight catalog or through its YouTube support, start one stream per camera, and copy their RTSP URLs into `input.source`.
Use a host and port that the target can reach, not `localhost`.

Insight draws each skeleton and hides a joint at or below `0.3` confidence. Every pose message carries all 17 keypoints.

## Configure

Open `${APP_DIR}/src/common/config.yaml` and set:

- `input.source`: one to four RTSP URLs, one per line. Stream `i` goes to Insight channel `i`.
- `input.codec`: `h264` or `h265`, for every stream.
- `output.insight.host`, and the Insight ports of stream 0, `output.insight.video_port_base` and `output.insight.metadata_port_base`. Stream `i` uses each port plus `i`.

Leave `input.width`, `input.height`, and `input.fps` at 0 to read them from each stream.
Every stream needs the same frame size, because the streams share one model.
Keep `inference.frames` at `0` to run until you stop the application.
Lower `inference.min_score` only if people you expect are missing.
Keep `inference.max_detections` at 50 or below, because 50 poses fill one metadata message.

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

## Output Metadata

Each stream publishes `pose-estimation` metadata. Every pose carries the person box as `[x, y, width, height]`, the person score, and the 17 COCO keypoints by name:

```json
{
  "poses": [
    {
      "id": "pose_1",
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

Keypoint coordinates are in source-frame pixels, like the box. The `id` numbers the poses within one frame, `pose_1` first; the application does not follow a person across frames, so the same person can get another `id` in the next frame.

## Expected Result

The application prints the streams on startup, and each stream's frames and poses when it stops:

```text
streams=4 insight=<insight-host-ip> video_ports=9000+ metadata_ports=9100+
stream 0: frames=<frames> poses=<poses>
stream 1: frames=<frames> poses=<poses>
stream 2: frames=<frames> poses=<poses>
stream 3: frames=<frames> poses=<poses>
```

The packaged config runs until Ctrl-C, and the `frames=` lines print when you stop it.
For a run that ends by itself, set `inference.frames` to a positive number, such as `200`.
`poses=` counts the poses of all the stream's frames, and stays low on footage with few or distant people.
A full network buffer drops pose messages, and a stream's line then counts them, such as `stream 0: 3 metadata messages dropped`.

Insight shows each stream on its own channel, with a box and a skeleton on every person.

## Troubleshooting

- `[ERR] failed to probe RTSP frame size: <url>; set input.width and input.height` or `[ERR] failed to probe RTSP frame rate: <url>; set input.fps`: the board cannot read that value.
  The stream is unreachable from the board, or it does not report the value.
  Verify the URL from the board. For a reachable stream, set the keys the message names.
- `[ERR] every input.source stream needs the same frame size, because the streams share one model: ...`: the streams differ in size.
  Use streams of one size, or run one application per size.
- `[ERR] poses output closed unexpectedly: <reason>`: the run stopped, for example because a stream ended or dropped.
  The reason names the cause. Verify the streams from the board and run again.
- `[ERR] <config> is missing <key>` or `[ERR] <key> must be <type>`: the config lacks a key or has a value of the wrong type. Compare it with the packaged config.
- Skeletons miss joints: occluded joints come with low confidence, and Insight hides those at or below `0.3`.
- No video or poses on a channel: verify `output.insight.host` and the ports of that stream.

## Source Files

- C++ reference source: `src/cpp/main.cpp`
- Python source: `src/python/main.py`
- Shared config: `src/common/config.yaml`

The packaged C++ source is an implementation reference. Run the executable under `src/cpp/pre-built/`; the installed bundle does not include CMake files.

## Development From Source

To modify, compile, or test this example, use the [Apps contributor workflow](https://github.com/sima-neat/apps/blob/main/CONTRIBUTING.md).
