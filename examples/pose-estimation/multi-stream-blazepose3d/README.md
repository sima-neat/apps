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

```text
How does a frame move through multi-stream-blazepose3d?

╭┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄╮
┆ RUN × N, one per camera                                         ┆
┆  ┌──────────────────────┐  encoded, as received ┌─────────────┐ ┆
┆  │ RtspEncodedInput     │──────────────────────►│ VideoSender │─────┐
┆  └──────────────────────┘                       └─────────────┘ ┆   │
┆             │ encoded frames                                    ┆   │
┆             ▼                                                   ┆   │ video
┆  ┌──────────────────────┐                                       ┆   │
┆  │ SimaDecode           │                                       ┆   │
┆  └──────────────────────┘                                       ┆   │
┆             │ NV12 frames                                       ┆   │
┆             ▼                                                   ┆   │
┆  ┌──────────────────────┐                                       ┆   │
┆  │ Output "frames"      │                                       ┆   │
┆  └──────────────────────┘                                       ┆   │
╰┄┄┄┄┄┄┄┄┄┄┄┄┄│┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄╯   │
              ▼ pull, newest frame                                    │
   ┌────────────────────────────┐  NV12 frame  ┌──────────────────┐   │
   │ ROI tracker (utils/)       │─────────────►│ YOLO26 Runner    │   │
   │                            │◄─────────────│                  │   │
   └────────────────────────────┘ person boxes └──────────────────┘   │
              │ RGB crop per person                                   │
              ▼                                                       │
   ┌────────────────────────────┐                                     │
   │ BlazePose Runner           │                                     │
   └────────────────────────────┘                                     │
              │ landmarks, presence, world landmarks                  │
              ▼                                                       │
   ┌────────────────────────────┐                                     │
   │ poses (utils/)             │                                     │
   └────────────────────────────┘                                     │
              │ 2D and 3D landmarks                                   │
              ▼                                                       ▼
   ┌────────────────────────────┐  JSON                        ┌──────────────┐
   │ MetadataSender × N         │─────────────────────────────►│ Insight      │
   └────────────────────────────┘                              └──────────────┘
```

- Each camera is its own run, so a camera that drops or never answers stops only itself: the application reports it and goes on with the others.
- In each run, `RtspEncodedInput` feeds both `VideoSender`, which passes the video to Insight as received, and `SimaDecode`. `Output "frames"` keeps only the newest frame, so a stream the host is behind on skips frames instead of delaying its video.
- The application pulls from each camera's run in turn. The ROI tracker runs the YOLO26 runner on it when the stream tracks nobody, and every 0.2 s to find people who enter. Otherwise each person's box comes from the landmarks of the stream's previous frame.
- The host crops a square around each person, resized to 256x256 and converted to RGB, and the BlazePose runner returns its 33 body landmarks in the frame and in 3D world coordinates. Landmarks of the same person are smoothed between frames.
- Each frame sends two messages on its stream's `MetadataSender`: the 2D overlay and the 3D Pose panel.

## Preview

![Multi-stream BlazePose 3D preview](../../../portal/assets/examples/pose-estimation/multi-stream-blazepose3d/image.png)

## Prerequisites

- `sima-cli` ([documentation](https://developer.sima.ai/software/tools/sima-cli/)) on a supported Modalix or DevKit target.
- H.264 or H.265 RTSP sources and an [Insight](https://developer.sima.ai/software/tools/insight/) host reachable from the target.

## Install Apps

Install the latest Neat Apps runtime and enter the installed bundle:

```bash
sima-cli neat install apps
cd prebuilt-apps
export APP_DIR=examples/pose-estimation/multi-stream-blazepose3d
```

Run the remaining commands from `prebuilt-apps/`.

## Prepare the Model

| Model | Source | Role |
| --- | --- | --- |
| `yolo26m`, variant `w8a8` | [Model browser](https://developer.sima.ai/models/) | Person detector (`model` entry `detector`) |
| `blazepose_ghum_heavy_w16a16_mpk.tar.gz` | Model Zoo | 2D and 3D landmarks (`model` entry `pose`) |

Download the person detector with `sima-cli` 2.1.20 or newer and unpack it. The download is a ZIP file with the model package and its license:

```bash
sima-cli models download --id yolo26m --variant w8a8
unzip -o models/yolo26m/w8a8/yolo26m_w8a8_default.zip -d models/yolo26m/w8a8
```

BlazePose is not in the model browser yet. Download it from the Model Zoo release below, which can differ from the installed platform version:

```bash
export MODELZOO_VERSION="3.0.0"
mkdir -p models
cd models
sima-cli download "https://docs.sima.ai/pkg_downloads/SDK${MODELZOO_VERSION}/models/modalix/blazepose_ghum_heavy_w16a16_mpk.tar.gz"
cd ..
```

## Prepare Insight

In the Insight Web UI, install videos from the Insight catalog or through its YouTube support, start one stream per camera, and copy their RTSP URLs. Insight must include the `blazepose-3d` renderer for the 3D Pose panel.

## Configure

Open `$APP_DIR/src/common/config.yaml` and set:

- `model`: one entry per stage. The `detector` entry's `path` is the person detector, shipped as `../../../../../models/yolo26m/w8a8/yolo26m_w8a8_mpk.tar.gz`, which is `models/yolo26m/w8a8/yolo26m_w8a8_mpk.tar.gz` under `prebuilt-apps/`. The `pose` entry's `path` is BlazePose, shipped as `models/blazepose_ghum_heavy_w16a16_mpk.tar.gz` under `prebuilt-apps/` in the same way.
- `input.source`: one RTSP URL per stream, one to four streams, from Insight or your cameras. `input.codec` is `h264` or `h265` for every stream.
- `output.insight.host`: the machine running Insight.

Leave `input.width`, `input.height`, and `input.fps` at 0 to read each stream's frame size and rate from the stream. Keep `inference.frames: 0` to run until Ctrl-C, or set a frame count per stream. Two settings you may want to change:

- `inference.max_detections` (default 1, at most 10): the people tracked per stream. Each costs one BlazePose run a frame.
- `app.presence_threshold` (default 0.5): the lowest BlazePose presence a pose needs to be sent.

Stream `i` sends video to `output.insight.video_port_base + i` and metadata to `output.insight.metadata_port_base + i`.

## Run

### C++

```bash
"${APP_DIR}/src/cpp/pre-built/multi-stream-blazepose3d" \
  --config "${APP_DIR}/src/common/config.yaml"
```

### Python

```bash
source ~/pyneat/bin/activate
pip install -r "${APP_DIR}/src/python/requirements.txt"
python3 "${APP_DIR}/src/python/main.py" \
  --config "${APP_DIR}/src/common/config.yaml"
```

## Expected Result

Insight shows each stream's video with a 2D skeleton over each person, and a 3D Pose panel with the world landmarks. The application prints a startup line, and when it stops, at Ctrl-C or after `inference.frames` frames, one line per stream with the frames it sent:

```text
streams=4 insight=<insight-host-ip> video_ports=9000+ metadata_ports=9100+
stream 0: frames=<frames>
...
stream 3: frames=<frames>
```

A camera that stops prints `[warn] stream <i> stopped: <reason>`, and the others go on. When the nonblocking metadata sender dropped messages because the socket buffer was full, a further line counts them for that stream.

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

## Troubleshooting

- Replace all placeholders in the config and check both model paths.
- `failed to probe RTSP frame size: <url>` appears when a source is unreachable from the board or does not report its size. Verify the URL from the board itself, or set `input.width`, `input.height`, and `input.fps`.
- `<config> is missing <key>` or `<key> must be <type>` names a key the config lacks or sets to the wrong type. Compare it with the packaged config.
- Throughput drops as `inference.max_detections` rises, because every person adds a BlazePose run a frame.
- Insight shows `Metadata late` and no skeleton: the landmarks arrive after their video frame was shown. Open the badge and raise the channel's video sync buffer to the value it suggests.
- H.265 streams need an Insight viewer that can decode HEVC.

## Source Files

- C++ reference source: `src/cpp/main.cpp`, with the ROI tracker, crops, pose decode, smoothing, and messages in `src/cpp/utils/pose.h` and `.cpp`
- Python implementation: `src/python/main.py`, with the same in `src/python/utils/pose.py`
- Shared configuration: `src/common/config.yaml`

The packaged C++ source is an implementation reference. Run the executable under `src/cpp/pre-built/`; the installed bundle does not include CMake files.

## Development From Source

To modify, compile, or test this example, use the [Apps contributor workflow](https://github.com/sima-neat/apps/blob/main/CONTRIBUTING.md).
