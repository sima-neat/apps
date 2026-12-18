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

Run RF-DETR detection or instance segmentation on one H.264, H.265, or MJPEG RTSP stream and view the result in Insight.

![rfdetr-detection-segmentation graph topology](../../../portal/assets/examples/object-detection/rfdetr-detection-segmentation/topology.svg)

`SimaDecode` decodes each frame of the stream for the RF-DETR backbone, the first `Model`. The application pulls the backbone's results from its `Output`, picks the best proposals, and pushes them with the backbone's features to the RF-DETR transformer, the second `Model`. From the transformer's results it makes boxes for a `det-*` model or polygons for a `seg-*` model, and `MetadataSender` sends them to Insight.

One `RtspEncodedInput` feeds both the model and Insight: a plain `connect` links it to `SimaDecode` and to a `VideoSender` in `Passthrough` mode. The graph opens one RTSP connection, and the video reaches Insight as received, with no decode or encode work for it.

## Preview

![RF-DETR detection and segmentation preview](../../../portal/assets/examples/object-detection/rfdetr-detection-segmentation/image.jpg)

## Prerequisites

- `sima-cli` ([documentation](https://developer.sima.ai/software/tools/sima-cli/)) on the Modalix DevKit, or in a Neat SDK container paired with it.
- [Insight](https://developer.sima.ai/software/tools/insight/) running on a host the DevKit can reach. It streams the input and shows the result.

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

The model packages come from the [model browser](https://developer.sima.ai/models/). Each RF-DETR model comes as two packages, a backbone and a decoder, which the code calls the transformer. `model.id` in the config names the variant, and `model.path` names its backbone package. The application loads the decoder package from the same folder, with `_backbone_mpk` in the file name replaced by `_decoder_mpk`. The **Default build** column is the build each `model.id` was tested with.

| `model.id` | Model browser ID | Default build | Other builds |
| --- | --- | --- | --- |
| `det-nano` | `rf_detr_nano` | `w8a8_mixed_w16a16` | `w8a16_w16a16` |
| `det-small` | `rf_detr_small` | `w8a8_mixed_w16a16` | `w8a16_w16a16` |
| `det-medium` | `rf_detr_medium` | `w8a8_mixed_w16a16` | `w8a16_w16a16` |
| `det-large` | `rf_detr_large` | `w8a8_mixed_w16a16` | `w8a16_w16a16` |
| `seg-nano` | `rf_detr_seg_nano` | `w8a16_w8a8_mixed` | `w8a16_w16a16`, `w8a8_mixed_w16a16`, `w8a8_w16a16` |
| `seg-small` | `rf_detr_seg_small` | `w8a16_w8a8_mixed` | `w8a16_w16a16`, `w8a8_mixed_w16a16`, `w8a8_w16a16` |
| `seg-medium` | `rf_detr_seg_medium` | `w8a16_w8a8_mixed` | `w8a16_w16a16`, `w8a8_mixed_w16a16`, `w8a8_w16a16` |

The application reads the input size, query count, and mask size from the loaded packages, so every variant runs with the same code.

The packaged config selects `det-small`. Download it with `sima-cli` 2.1.20 or newer, and unpack it:

```bash
MODEL=rf_detr_small
BUILD=w8a8_mixed_w16a16
sima-cli models download --id ${MODEL} --variant ${BUILD}
unzip -o models/${MODEL}/${BUILD}/${MODEL}_${BUILD}_default.zip -d models/${MODEL}/${BUILD}
```

For segmentation, `seg-medium` for example:

```bash
MODEL=rf_detr_seg_medium
BUILD=w8a16_w8a8_mixed
sima-cli models download --id ${MODEL} --variant ${BUILD}
unzip -o models/${MODEL}/${BUILD}/${MODEL}_${BUILD}_default.zip -d models/${MODEL}/${BUILD}
```

`sima-cli models download` saves `<model>_<build>_default.zip`. Unpacking it gives `<model>_<build>_backbone_mpk.tar.gz` and `<model>_<build>_decoder_mpk.tar.gz` in the same folder. Keep both files there.

## Prepare the Input

Insight hosts the input stream. In the Insight Web UI, install `catalog/parking_garage_cars/parking_garage_cars_1080p30_30fps_h264.mp4` from the catalog, start it at 30 FPS, and copy its RTSP URL into `input.source`. Use a host and port that the DevKit can reach, not `localhost`.

If the run prints `failed to probe RTSP frame size: <url>; set input.width and input.height` or `failed to probe RTSP frame rate: <url>; set input.fps`, the DevKit cannot read that value from the stream. Open the URL from the DevKit itself, because the URL Insight shows is not always reachable from it. If the stream plays but does not report the value, set the keys the message names.

## Configure

Open `${APP_DIR}/src/common/config.yaml`:

- `input.source` holds a placeholder. Set it to the RTSP URL from `Prepare the Input`.
- `input.codec` holds `h264`, the codec of the catalog video. For another stream, set it to `h264`, `h265`, or `mjpeg`. Any other value stops the run with `input.codec: unknown value '<codec>' (expected h264, h265, mjpeg)`.
- `input.width`, `input.height`, and `input.fps` hold 0, so the run reads the frame size and rate from the stream.
- `output.insight.host` holds a placeholder. Set it to the Insight host as the DevKit reaches it. `output.insight.video_port_base` holds 9000 and `output.insight.metadata_port_base` holds 9100. Set them to the ports Insight shows.
- For another variant, set `model.id` to it and `model.path` to its backbone package. A relative `model.path` starts at the config file, so for `seg-medium` it is `../../../../../models/rf_detr_seg_medium/w8a16_w8a8_mixed/rf_detr_seg_medium_w8a16_w8a8_mixed_backbone_mpk.tar.gz`. If the run cannot open the model, check that `model.path` leads to the backbone package and that the `*_decoder_mpk.tar.gz` from the same download is next to it.
- For a `seg-*` variant, set `inference.min_score` to 0.3 and `inference.max_detections` to 24.

Both languages print an error with the prefix `[ERR] `. `<config> is missing <key>` or `<key> must be <kind>, got '<value>'` names a key that the config lacks or sets to the wrong type. Compare it with the packaged config.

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

The run goes on until you press Ctrl-C.

## Expected Result

Insight channel 0 shows the stream with a box and a class label on each object for a `det-*` variant, or with an outline on each object for a `seg-*` variant. A frame with no object shows no box, and the application writes no file.

## Performance

These figures are the end-to-end throughput on a Modalix DevKit, with the Python application and no other workload on the board. Each figure is the average rate of inference results, in FPS, over at least 20 seconds of continuous processing. The input is one 720p stream at 300 FPS. Every variant runs its default build. Segmentation sets `app.mask_grid_size` to the model's mask size.

| Input resolution | Codec | Nano detector | Small detector | Medium detector | Large detector | Nano segmenter | Small segmenter | Medium segmenter |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 720p | H.264 | 189 | 94 | 72 | 35 | 87 | 74 | 32 |
| 720p | H.265 | 192 | 98 | 72 | 35 | 87 | 73 | 31 |
| 720p | MJPEG | 195 | 98 | 72 | 35 | 87 | 74 | 32 |

The nano detector's MJPEG figure was measured with the video sent to Insight as received. The other MJPEG figures were measured with an earlier version of the application, which set `input.fps: 120` and encoded the video again as H.264 for Insight.
