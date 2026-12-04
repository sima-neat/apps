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

Segment the objects in one H.264, H.265, or MJPEG RTSP stream with a YOLO26 segmentation model and view each instance's outline in Insight.

![single-stream-instance-segmenter graph topology](../../../portal/assets/examples/segmentation/single-stream-instance-segmenter/topology.svg)

```text
How does a frame move through single-stream-instance-segmenter?

╭┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄╮
┆ RUN                                                             ┆
┆  ┌──────────────────────┐  encoded, as received ┌─────────────┐ ┆
┆  │ RtspEncodedInput     │──────────────────────►│ VideoSender │─────┐
┆  └──────────────────────┘                       └─────────────┘ ┆   │
┆             │ encoded frames                                    ┆   │ video
┆             ▼                                                   ┆   │
┆  ┌──────────────────────┐                                       ┆   │
┆  │ SimaDecode           │                                       ┆   │
┆  └──────────────────────┘                                       ┆   │
┆             │ NV12, newest 4                                    ┆   │
┆             ▼                                                   ┆   │
┆  ┌──────────────────────┐                                       ┆   │
┆  │ YOLO26 Seg Model     │                                       ┆   │
┆  └──────────────────────┘                                       ┆   │
┆             │ boxes and masks                                   ┆   │
┆             ▼                                                   ┆   │
┆  ┌──────────────────────┐                                       ┆   │
┆  │ Output "segments"    │                                       ┆   │
┆  └──────────────────────┘                                       ┆   │
╰┄┄┄┄┄┄┄┄┄┄┄┄┄│┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄╯   │
              ▼ pull, decode_segmentation                             │
   ┌────────────────────────────┐                                     │
   │ segmentation_egress        │                                     │
   └────────────────────────────┘                                     │
              │ polygons, within 32 KB                                │
              ▼                                                       ▼
   ┌────────────────────────────┐  JSON                        ┌──────────────┐
   │ MetadataSender             │─────────────────────────────►│ Insight      │
   └────────────────────────────┘                              └──────────────┘
```

- `RtspEncodedInput` feeds both `VideoSender`, which sends the encoded stream to Insight as received, and `SimaDecode`. The plain link sends every frame, so each result has its frame in Insight.
- A 4-frame queue keeps the newest decoded frames and drops the oldest when the model falls behind. The model letterboxes each NV12 frame onto its 640x640 input and decodes the instances on the device: boxes in frame pixels and a 160x160 mask grid each.
- The application pulls `segments`, maps each mask back through the letterbox to its box, and traces the outline as a polygon in frame pixels. A frame's segments stay within 32 KB of metadata; over it, the lowest-confidence segments are left out and counted at the end.

## Preview

![Single stream instance segmenter preview](../../../portal/assets/examples/segmentation/single-stream-instance-segmenter/image.png)

## Prerequisites

- [`sima-cli` 2.1.20 or newer](https://developer.sima.ai/software/tools/sima-cli/), the first release that downloads from the model browser by default, on the Modalix DevKit, or in a Neat SDK container paired with it.
- An H.264, H.265, or MJPEG RTSP source and an [Insight](https://developer.sima.ai/software/tools/insight/) endpoint reachable from the target.

## Install Apps

Install on the Modalix DevKit, or under `/workspace` in a Neat SDK container paired with it. Only the example itself must run on the DevKit. `sima-cli neat install apps` also offers to install the compatible Neat Library and Insight, and skips them when they are up to date. To keep the Neat Library and Insight you have without being asked, run the install as `NEAT_APPS_SKIP_DEPENDENCIES=1 sima-cli neat install apps`. See [Install Apps](https://github.com/sima-neat/apps/blob/main/README.md#install-apps).

Install the latest Neat Apps runtime and enter the installed bundle:

```bash
sima-cli neat install apps
cd prebuilt-apps
APP_DIR=examples/segmentation/single-stream-instance-segmenter
```

Run the remaining commands from `prebuilt-apps/`.

## Prepare the Model

The [model browser](https://developer.sima.ai/models/) has the YOLO26 segmentation models in five sizes, from n (nano) to x (extra large). The default is `yolo26m_seg` with the `w16a16` variant. Download it and unpack it with `sima-cli` 2.1.20 or newer:

```bash
sima-cli models download --id yolo26m_seg --variant w16a16
unzip -o models/yolo26m_seg/w16a16/yolo26m_seg_w16a16_default.zip -d models/yolo26m_seg/w16a16
```

The download is a ZIP file with the model package and its license. `unzip` puts the model package, `models/yolo26m_seg/w16a16/yolo26m_seg_w16a16_mpk.tar.gz`, next to the ZIP file. The packaged config already names that file, so with the default model no config change is needed. For another model, set `model.path` to its `.tar.gz` file, not to the ZIP file.

| ID | Variants | Role |
| --- | --- | --- |
| `yolo26m_seg` | `w8a8`, `w8a16`, `w16a16` | Default (`w16a16`) |
| `yolo26n_seg` | `w8a8`, `w8a16`, `w16a16` | Supported |
| `yolo26s_seg` | `w8a8`, `w8a16`, `w16a16` | Supported |
| `yolo26l_seg` | `w8a16`, `w16a16` | Supported |
| `yolo26x_seg` | `w8a8`, `w8a16`, `w16a16` | Supported |

To use another model, replace `yolo26m_seg` and `w16a16` in both commands and in `model.path`, which starts at the config file: `../../../../../models/<id>/<variant>/<id>_<variant>_mpk.tar.gz`. The variant is the number format the model was compiled with: `w8a8` stores weights and activations as 8-bit integers, `w8a16` keeps 8-bit integer weights and stores activations in BF16, a 16-bit float format, and `w16a16` uses BF16 for both. The model browser lists the measured accuracy and speed of each size and variant.

## Prepare an RTSP Source

1. In Insight, open **Media Sources** and import a video from the catalog or your own file.
2. Assign the video under **Streaming Sources** and start the source.
3. Copy its RTSP URL into `input.source` and set `input.codec` to match the video. Use a host and published port reachable from the target, not `localhost`.

## Configure

Edit `${APP_DIR}/src/common/config.yaml`:

- Set `input.source` to the RTSP URL, and `input.codec` to `h264`, `h265`, or `mjpeg`.
- Leave `input.width`, `input.height`, and `input.fps` at 0 to read the frame size and rate from the stream, so a stream of another size needs no config change.
- Set `output.insight.host`, `video_port_base`, and `metadata_port_base` to the values Insight reports.
- Lower `inference.min_score` for a smaller model that finds few objects.
- Keep `inference.frames: 0` to run until Ctrl-C, or set a result count.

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

Insight shows the live stream with one outline and label per detected instance. This application writes nothing to disk; it prints a startup line and a closing line, the same from C++ and Python:

```text
YOLO26 segmentation h264: rtsp://<host>:<port>/<stream> (1280x720@30) -> Insight <insight-host-ip> video=9000 metadata=9100
sent 200 results to Insight, 0 segments over the metadata budget
```

The startup line names the codec, frame size, and frame rate the application runs with. The closing line counts the results sent to Insight and the segments the 32 KB budget left out, which should stay at or near 0, and prints after Ctrl-C too. When the nonblocking metadata sender dropped messages because the socket buffer was full, a further line counts them.

## Troubleshooting

- `ModelPack: invalid_archive: archive path does not exist` means `model.path` resolved from the config file to a missing file. Download the model as above, or point `model.path` at the `.tar.gz` file.
- `input.codec: unknown value '<codec>' (expected h264, h265, mjpeg)` means `input.codec` names a codec this example does not decode.
- `<config> is missing <key>` or `<key> must be <type>` names a key the config lacks or sets to the wrong type. Compare it with the packaged config.
- `failed to probe RTSP frame size: <url>` or `failed to probe RTSP frame rate: <url>` appears when a value left at 0 cannot be read: the source is unreachable from the board, or it does not report that value. Verify the URL from the board itself. For a reachable source, set the value the message names.
- No outlines in Insight while the video plays: check `output.insight.metadata_port_base`, and lower `inference.min_score` if the closing line shows results but Insight draws none.

## Source Files

- C++ reference source: `src/cpp/main.cpp`
- Python implementation: `src/python/main.py`
- Shared configuration: `src/common/config.yaml`
- Class labels: `support/labels/coco80.txt` in `prebuilt-apps/`, shared with the other examples that score the same classes
- Helpers shared with other examples, with no Neat API calls, among them the segment outlines in `segmentation_egress`: `support/python/sima_examples/` in `prebuilt-apps/`, and their C++ reference source in `support/cpp/sima_examples/`

The packaged C++ source is an implementation reference. Run the executable under `src/cpp/pre-built/`; the installed bundle does not include CMake files.

## Development From Source

To modify, compile, or test this example, use the [Apps contributor workflow](https://github.com/sima-neat/apps/blob/main/CONTRIBUTING.md).
