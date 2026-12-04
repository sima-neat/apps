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

Tracks up to five object classes in up to four RTSP streams with one shared YOLO26 model and a ByteTrack tracker per class, and sends each stream's video and tracks to Insight.

![multi-stream-tracker graph topology](../../../portal/assets/examples/tracking/multi-stream-tracker/topology.svg)

```text
How does a frame move through multi-stream-tracker?

╭┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄╮
┆ RUN                                                                       ┆
┆  ┌──────────────────────────┐  encoded frames     ┌──────────────────┐    ┆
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
┆  │ YOLO26 Model (shared)    │                                             ┆     │
┆  └──────────────────────────┘                                             ┆     │
┆             │ BBOX tensor                                                 ┆     │
┆             ▼                                                             ┆     │
┆  ┌──────────────────────────┐                                             ┆     │
┆  │ Output "detections"      │                                             ┆     │
┆  └──────────────────────────┘                                             ┆     │
╰┄┄┄┄┄┄┄┄┄┄┄┄┄│┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄╯     │
              ▼ pull, decode_bbox_tensor, route by stream_id                      │
   ┌──────────────────────────┐                                                   │
   │ MultiClassTracker × N    │                                                   │
   │ (ByteTracker per class)  │                                                   │
   └──────────────────────────┘                                                   │
              │ boxes with track IDs                                              │
              ▼                                                                   ▼
   ┌──────────────────────────┐   tracks as JSON                            ┌───────────┐
   │ MetadataSender × N       │────────────────────────────────────────────►│ Insight   │
   └──────────────────────────┘                                             └───────────┘
```

Each stream's encoded video goes to Insight as received, on its own channel, while its decoder feeds the shared model.
The link to the model keeps the latest frames of each stream, so a stream the model falls behind on drops frames instead of slowing the others.
The link to the video sender sends every encoded frame, so each tracking message has its frame in Insight.
A video sender that falls behind can hold back its stream's decoder and slow that stream's results.
`inference.max_inflight_per_stream` and `inference.max_inflight_total` bound the frames the model holds at once.
The application pulls each frame's boxes, and the stream's tracker gives every object of a configured class an ID that lasts across frames.
Each tracking message carries the frame's timestamp, so Insight draws the tracks on the frame they came from, colors each track by its ID, and draws its trail.

Each stream runs one ByteTrack tracker per class under `tracking`, so a detection matches only a track of its own class, and a track never changes class.
Track IDs count from 1 in each stream, across its classes.
For each frame, a class's tracker:

1. Predicts each track's box with a constant-velocity Kalman filter, using the class's `position_noise` and `velocity_noise`.
2. Matches detections at or above `high_score_threshold` to tracks by optimal (Hungarian) assignment on the overlap with the predicted box, at least `match_iou_threshold`. Lost tracks take part, so a track survives a short occlusion.
3. Lets detections between `low_score_threshold` and `high_score_threshold` continue only tracks that are still active, at an overlap of at least `low_match_iou_threshold`.
4. Starts a track from an unmatched detection at or above `new_track_threshold`, and publishes it once `min_confirmed_hits` detections matched it.
5. Ends a track that missed more than `max_missing_frames` frames.

The tracker counts the frames it receives, so frames the model's link dropped do not age a track.
There is no appearance model: an object hidden longer than `max_missing_frames`, one that crosses another object of its class while both are hidden, or a scene cut gets a new ID.

## Preview

![Multi-stream tracker preview](../../../portal/assets/examples/tracking/multi-stream-tracker/image.png)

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
APP_DIR=examples/tracking/multi-stream-tracker
```

Run the remaining commands from `prebuilt-apps/`.

## Prepare the Model

The [model browser](https://developer.sima.ai/models/) has the YOLO26 detection models in five sizes, from n (nano) to x (extra large). The default is `yolo26m` with the `w8a8` variant. Download it and unpack it with `sima-cli` 2.1.20 or newer:

```bash
sima-cli models download --id yolo26m --variant w8a8
unzip -o models/yolo26m/w8a8/yolo26m_w8a8_default.zip -d models/yolo26m/w8a8
```

The download is a ZIP file with the model package and its license. `unzip` puts the model package, `models/yolo26m/w8a8/yolo26m_w8a8_mpk.tar.gz`, next to the ZIP file. The packaged config's `model.path` already names that `.tar.gz` file.

| ID | Variants | Role |
| --- | --- | --- |
| `yolo26m` | `w8a8`, `w8a16`, `w16a16` | Default (`w8a8`) |
| `yolo26n` | `w8a8`, `w8a16`, `w16a16` | Supported |
| `yolo26s` | `w8a8`, `w8a16`, `w16a16` | Supported |
| `yolo26l` | `w8a16`, `w16a16` | Supported |
| `yolo26x` | `w8a8`, `w8a16`, `w16a16` | Supported |

To use another model, replace `yolo26m` and `w8a8` in both commands and in `model.path`, which names the `.tar.gz` file, not the ZIP file. The variant is the number format the model was compiled with: `w8a8` stores weights and activations as 8-bit integers, `w8a16` keeps 8-bit integer weights and stores activations in BF16, a 16-bit float format, and `w16a16` uses BF16 for both. The model browser lists the measured accuracy and speed of each size and variant.

## Prepare Insight

[Insight](https://developer.sima.ai/software/tools/insight/) can host the input streams and render the tracks. In the Insight Web UI, add videos from the Insight catalog or through its YouTube support, start one stream per camera, and copy their RTSP URLs into `input.source`.
Use a host and port that the target can reach, not `localhost`.

## Configure

Open `${APP_DIR}/src/common/config.yaml` and set:

- `input.source`: one to four RTSP URLs, one per line. Stream `i` goes to Insight channel `i`.
- `input.codec`: `h264` or `h265`, for every stream.
- `output.insight.host`, and the Insight ports of stream 0, `output.insight.video_port_base` and `output.insight.metadata_port_base`. Stream `i` uses each port plus `i`.
- `tracking`: one to five classes, each a label from `model.labels`, with its tracker settings.

Leave `input.width`, `input.height`, and `input.fps` at 0 to read them from each stream.
Every stream needs the same frame size, because the streams share one model.
Keep `inference.frames` at `0` to run until you stop the application.
Keep `inference.min_score` at or below every class's `low_score_threshold`, or the model drops the weak detections that keep tracks alive.

The packaged config tracks people and cars with settings suited to the default `yolo26m` `w8a8` model.
Cars score lower than people on it, so their score thresholds are lower.
A car at road speed overlaps its previous box too little for a `low_match_iou_threshold` of 0.50, so cars use 0.25, and they wait 20 frames instead of 30 before a lost track ends.
To track another class, copy an entry and change `class` to its label.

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

The application prints the streams and classes on startup, and each stream's tracked frames when it stops:

```text
streams=4 classes=person,car insight=<insight-host-ip> video_ports=9000+ metadata_ports=9100+
stream 0: frames=<frames>
stream 1: frames=<frames>
stream 2: frames=<frames>
stream 3: frames=<frames>
```

The packaged config runs until Ctrl-C, and the `frames=` lines print when you stop it.
For a run that ends by itself, set `inference.frames` to a positive number, such as `200`.
A full network buffer drops tracking messages, and a stream's line then counts them, such as `stream 0: 3 metadata messages dropped`.

Insight shows each stream on its own channel, with a box, a label, an ID, and a trail on every confirmed track.

## Troubleshooting

- `[ERR] failed to probe RTSP frame size: <url>; set input.width and input.height` or `[ERR] failed to probe RTSP frame rate: <url>; set input.fps`: the board cannot read that value.
  The stream is unreachable from the board, or it does not report the value.
  Verify the URL from the board. For a reachable stream, set the keys the message names.
- `[ERR] every input.source stream needs the same frame size, because the streams share one model: ...`: the streams differ in size.
  Use streams of one size, or run one application per size.
- `[ERR] tracking[<i>].class: unknown value '<value>' (expected ...)`: the class is not a label of `model.labels`. Use a label from the list.
- `[ERR] detections output closed unexpectedly: <reason>`: the run stopped, for example because a stream ended or dropped.
  The reason names the cause. Verify the streams from the board and run again.
- `[ERR] <config> is missing <key>` or `[ERR] <key> must be <type>`: the config lacks a key or has a value of the wrong type. Every class entry needs all its keys. Compare it with the packaged config.
- Tracks change IDs often: lower the class's `match_iou_threshold` for fast objects, or raise its `max_missing_frames` for objects hidden longer.
- No video or tracks on a channel: verify `output.insight.host` and the ports of that stream.

## Source Files

- C++ reference source: `src/cpp/main.cpp`
- C++ tracker: `src/cpp/utils/tracker.h` and `src/cpp/utils/tracker.cpp`
- Python source: `src/python/main.py`
- Python tracker: `src/python/utils/tracker.py`
- Shared config: `src/common/config.yaml`

The packaged C++ source is an implementation reference. Run the executable under `src/cpp/pre-built/`; the installed bundle does not include CMake files.

## Development From Source

To modify, compile, or test this example, use the [Apps contributor workflow](https://github.com/sima-neat/apps/blob/main/CONTRIBUTING.md).
