# RF-DETR Detection and Segmentation

## Metadata

| Field | Value |
| --- | --- |
| Category | object-detection |
| Difficulty | Advanced |
| Tags | object-detection, instance-segmentation, rfdetr, rtsp, insight |
| Languages | C++, Python |
| Status | stable |
| Binary Name | rfdetr-detection-segmentation |
| Model | RF-DETR detection (Nano, Small, Medium, Large) or segmentation (Seg Nano, Small, Medium) |

## Concept

Detects or segments objects in one H.264, H.265, or MJPEG RTSP stream with RF-DETR, and sends the video and the results to Insight.

![rfdetr-detection-segmentation graph topology](../../../portal/assets/examples/object-detection/rfdetr-detection-segmentation/topology.svg)

`SimaDecode` decodes each frame of the stream for the RF-DETR backbone, the first `Model`. The application pulls the backbone's results from its `Output` and picks the best proposals. It pushes them with the backbone's features to the RF-DETR transformer, the second `Model`. From the transformer's results it makes boxes for a `det-*` model or polygons for a `seg-*` model, and `MetadataSender` sends them to Insight.

The application connects one `RtspEncodedInput` to both `SimaDecode` and `VideoSender` with `Graph::connect()`, and sets `VideoSenderOptions::Passthrough`. One RTSP connection then feeds both the model and Insight, and the DevKit encodes no video for Insight.

## Preview

![RF-DETR detection and segmentation preview](../../../portal/assets/examples/object-detection/rfdetr-detection-segmentation/image.jpg)

## Prerequisites

- `sima-cli` ([documentation](https://developer.sima.ai/software/tools/sima-cli/)) on the Modalix DevKit, or in a Neat SDK container paired with it.
- [Insight](https://developer.sima.ai/software/tools/insight/) running on a host the DevKit can reach. It streams the input video and shows the output. `Configure` names its host and ports.
- For H.265, the computer that shows Insight needs hardware HEVC decoding.

## Install Apps

Install on the Modalix DevKit, or under `/workspace` in a Neat SDK container paired with it. Only the example itself must run on the DevKit. `sima-cli neat install apps` also offers to install the compatible Neat Library and Insight, and skips them when they are up to date. To keep the Neat Library and Insight you have without being asked, run the install as `NEAT_APPS_SKIP_DEPENDENCIES=1 sima-cli neat install apps`. Use it only when the installed Neat Library already matches the bundle. See [Install Apps](https://github.com/sima-neat/apps/blob/main/README.md#install-apps).

Install the latest Neat Apps runtime and enter the installed bundle:

```bash
sima-cli neat install apps
cd prebuilt-apps
APP_DIR=examples/object-detection/rfdetr-detection-segmentation
```

Run the remaining commands from `prebuilt-apps/`.

## Prepare the Model

The model packages come from the [model browser](https://developer.sima.ai/models/). Each RF-DETR model comes as two packages, a backbone and a decoder, which the code calls the transformer. `model.id` in the config names the variant, and `model.path` names its backbone package. The application loads the decoder package from the same folder, with `_backbone_mpk` in the file name replaced by `_decoder_mpk`. The **Default build** column is the build each `model.id` was tested with. The application reads the input size, query count, and mask size from the loaded packages, so every variant runs with the same code.

| `model.id` | Model browser ID | Default build | Other builds |
| --- | --- | --- | --- |
| `det-nano` | `rf_detr_nano` | `w8a8_mixed_w16a16` | `w8a16_w16a16` |
| `det-small` | `rf_detr_small` | `w8a8_mixed_w16a16` | `w8a16_w16a16` |
| `det-medium` | `rf_detr_medium` | `w8a8_mixed_w16a16` | `w8a16_w16a16` |
| `det-large` | `rf_detr_large` | `w8a8_mixed_w16a16` | `w8a16_w16a16` |
| `seg-nano` | `rf_detr_seg_nano` | `w8a16_w8a8_mixed` | `w8a16_w16a16`, `w8a8_mixed_w16a16`, `w8a8_w16a16` |
| `seg-small` | `rf_detr_seg_small` | `w8a16_w8a8_mixed` | `w8a16_w16a16`, `w8a8_mixed_w16a16`, `w8a8_w16a16` |
| `seg-medium` | `rf_detr_seg_medium` | `w8a16_w8a8_mixed` | `w8a16_w16a16`, `w8a8_mixed_w16a16`, `w8a8_w16a16` |

The shipped `model.id` is `det-small`. Download it in its default build with `sima-cli` 2.1.20 or newer, and unpack it:

```bash
sima-cli models download --id rf_detr_small --variant w8a8_mixed_w16a16
unzip -o models/rf_detr_small/w8a8_mixed_w16a16/rf_detr_small_w8a8_mixed_w16a16_default.zip -d models/rf_detr_small/w8a8_mixed_w16a16
```

The download is a ZIP file with the two packages. `unzip` puts `rf_detr_small_w8a8_mixed_w16a16_backbone_mpk.tar.gz` and `rf_detr_small_w8a8_mixed_w16a16_decoder_mpk.tar.gz` next to the ZIP file. Keep both files there. The shipped `model.path` already names the backbone package.

To use another variant, download it in its default build. The first loop downloads the detection variants and the second the segmentation variants. Each loop downloads every model it lists, so delete from each list the IDs that you do not use, and skip a loop you do not need:

```bash
for id in rf_detr_nano rf_detr_medium rf_detr_large; do
  sima-cli models download --id ${id} --variant w8a8_mixed_w16a16
  unzip -o models/${id}/w8a8_mixed_w16a16/${id}_w8a8_mixed_w16a16_default.zip -d models/${id}/w8a8_mixed_w16a16
done
for id in rf_detr_seg_nano rf_detr_seg_small rf_detr_seg_medium; do
  sima-cli models download --id ${id} --variant w8a16_w8a8_mixed
  unzip -o models/${id}/w8a16_w8a8_mixed/${id}_w8a16_w8a8_mixed_default.zip -d models/${id}/w8a16_w8a8_mixed
done
```

Then set `model.id` in `${APP_DIR}/src/common/config.yaml` to the variant, and `model.path` to its backbone package:

- `det-nano`: `../../../../../models/rf_detr_nano/w8a8_mixed_w16a16/rf_detr_nano_w8a8_mixed_w16a16_backbone_mpk.tar.gz`
- `det-medium`: `../../../../../models/rf_detr_medium/w8a8_mixed_w16a16/rf_detr_medium_w8a8_mixed_w16a16_backbone_mpk.tar.gz`
- `det-large`: `../../../../../models/rf_detr_large/w8a8_mixed_w16a16/rf_detr_large_w8a8_mixed_w16a16_backbone_mpk.tar.gz`
- `seg-nano`: `../../../../../models/rf_detr_seg_nano/w8a16_w8a8_mixed/rf_detr_seg_nano_w8a16_w8a8_mixed_backbone_mpk.tar.gz`
- `seg-small`: `../../../../../models/rf_detr_seg_small/w8a16_w8a8_mixed/rf_detr_seg_small_w8a16_w8a8_mixed_backbone_mpk.tar.gz`
- `seg-medium`: `../../../../../models/rf_detr_seg_medium/w8a16_w8a8_mixed/rf_detr_seg_medium_w8a16_w8a8_mixed_backbone_mpk.tar.gz`

If the model fails to load, check that `model.path` names the `_backbone_mpk.tar.gz` file that `unzip` made, not the ZIP file, and that the `_decoder_mpk.tar.gz` file from the same download is next to it.

## Prepare the Input

[Insight](https://developer.sima.ai/software/tools/insight/) hosts the input stream and shows the video and results. In the Insight Web UI, install `catalog/parking_garage_cars/parking_garage_cars_1080p30_30fps_h264.mp4` from the catalog, start it at 30 FPS, and copy its RTSP URL into `input.source`. When Insight runs on another machine, use a host and port that the DevKit can reach, not `localhost`.

The C++ and the Python application print each error with the prefix `[ERR] `, which the messages below leave out. If the run prints `failed to probe RTSP frame size: <url>; set input.width and input.height` or `failed to probe RTSP frame rate: <url>; set input.fps`, the DevKit cannot read that value from the stream. Open the URL from the DevKit itself, because the URL Insight shows is not always reachable from it. If the stream plays but does not report the value, set the keys the message names.

## Configure

Open `${APP_DIR}/src/common/config.yaml` and set:

- `input.source` holds `rtsp://<rtsp-source-ip>:<port>/<stream-name>`. Set it to the RTSP URL from `Prepare the Input`.
- `input.codec` holds `h264`, the codec of the catalog video. For another stream, set it to `h264`, `h265`, or `mjpeg`.
- `input.width`, `input.height`, and `input.fps` hold `0`, so the application reads each value from the RTSP stream. Set a value only for a stream that does not report it.
- `output.insight.host` holds `<insight-host-ip>`. Set it to the address of the Insight host as the DevKit reaches it.
- `output.insight.video_port_base` holds `9000`, and `output.insight.metadata_port_base` holds `9100`. Set them to the video and metadata ports of Insight channel 0, from the `videoUDP` and `metadataUDP` ranges that `neat --json` reports. To show the stream on another channel, add the channel's number to both ports.
- If Insight shows no video and no results while the run reports no error, check `output.insight.host` and both ports.
- If the run ends with `<count> metadata messages dropped`, the socket buffer was full and the results of that many frames did not reach Insight. The run went on with the next frame.
- For a `seg-*` variant, set `inference.min_score` to 0.3 and `inference.max_detections` to 24.
- `inference.frames` holds `0`, so the run goes on until you stop it with Ctrl-C. Set a positive number of results for a run that ends by itself.

## Run

### C++

```bash
./${APP_DIR}/src/cpp/pre-built/rfdetr-detection-segmentation \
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

The Insight channel that `output.insight.video_port_base` and `output.insight.metadata_port_base` select shows the stream. With a `det-*` variant, each object has a box and a class label. With a `seg-*` variant, each object has an outline. A frame with no object shows no box, and the application writes no file. When the run stops, it prints `RF-DETR <model.id>: sent <count> results to Insight`.

## Performance

These figures are the end-to-end throughput on a Modalix DevKit, with the Python application and no other workload on the board. Each figure is the average rate of inference results, in FPS, over at least 20 seconds of continuous processing. The input is one 720p stream at 300 FPS. Every variant runs its default build. Segmentation sets `app.mask_grid_size` to the model's mask size: 78 for `seg-nano`, 96 for `seg-small`, and 108 for `seg-medium`.

| Input resolution | Codec | Nano detector | Small detector | Medium detector | Large detector | Nano segmenter | Small segmenter | Medium segmenter |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 720p | H.264 | 189 | 94 | 72 | 35 | 87 | 74 | 32 |
| 720p | H.265 | 192 | 98 | 72 | 35 | 87 | 73 | 31 |
| 720p | MJPEG | 195 | 98 | 72 | 35 | 87 | 74 | 32 |

The nano detector's MJPEG figure was measured with the video sent to Insight as received. The other MJPEG figures were measured with an earlier version of the application, which set `input.fps: 120` and encoded the video again as H.264 for Insight.
