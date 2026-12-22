# PatchCore Anomaly Detector

## Metadata

| Field | Value |
| --- | --- |
| Category | anomaly-detection |
| Difficulty | Advanced |
| Tags | anomaly-detection, patchcore, wide-resnet50-2, memory-bank, calibration, rtsp, insight |
| Languages | C++, Python |
| Status | stable |
| Binary Name | patchcore-anomaly-detector |
| Model | patchcore_wide_resnet50_2 |

## Concept

Flags surface defects on parts in an H.264, H.265, or MJPEG RTSP stream or a folder of images by comparing each patch with a memory bank of known-good images, and outlines each defect.

![patchcore-anomaly-detector graph topology (RTSP)](../../../portal/assets/examples/anomaly-detection/patchcore-anomaly-detector/topology.svg)

![patchcore-anomaly-detector graph topology (Image folder)](../../../portal/assets/examples/anomaly-detection/patchcore-anomaly-detector/topology-image-dir.svg)

In both input modes, the PatchCore `Model` turns each frame or image into patch features, and the application scores them against the memory bank files that `--calibrate` builds. A frame whose score is above the calibrated threshold is anomalous, and each of its regions above the calibrated patch threshold is a defect. With `input.type: rtsp`, `MetadataSender` sends each frame's defects to Insight as `segmentation` polygons labelled `anomaly`, at most `inference.max_detections` per frame, and a normal frame sends none. Insight shows each region's confidence as a percentage, which is 50% at the patch threshold and 100% at twice it or more. With `input.type: image_dir`, the application resizes each image to the model input and converts it to RGB, scores it the same way, and writes it to `output.dir` with its defects outlined in red.

In the RTSP graph, `Graph::connect()` links `RtspEncodedInput` to both `SimaDecode` and `VideoSender`. `VideoSenderOptions::Passthrough` sends the encoded stream to Insight without re-encoding it, so one RTSP connection feeds both the model and the video in Insight. The model's preprocessing, `preprocess.kind = Image` with `ResizeMode::Stretch` and `NormalizePreset::ImageNet`, scales each decoded frame to the model input and normalizes it, so the application has no per-frame preprocessing code. The `features` output uses `OutputOptions::Latest()`, which keeps only the newest result, so scoring that is slower than the stream skips frames instead of holding up the stream and the video in Insight.

## Preview

![Demo screenshot](../../../portal/assets/examples/anomaly-detection/patchcore-anomaly-detector/image.png)

## Prerequisites

- `sima-cli` ([documentation](https://developer.sima.ai/software/tools/sima-cli/)) on the Modalix DevKit, or in a Neat SDK container paired with it.
- For the shipped `input.type: rtsp`, [Insight](https://developer.sima.ai/software/tools/insight/) running on a host the DevKit can reach, a video of your part, and known-good images of the same part from the same camera. `Configure` names the Insight host and ports.
- For `input.type: image_dir`, the bundled images under `assets/datasets/patchcore/` build the memory bank and serve as the input, so this mode needs nothing more.

## Install Apps

Install on the Modalix DevKit, or under `/workspace` in a Neat SDK container paired with it. Only the example itself must run on the DevKit. `sima-cli neat install apps` also offers to install the compatible Neat Library and Insight, and skips them when they are up to date. To keep the Neat Library and Insight you have without being asked, run the install as `NEAT_APPS_SKIP_DEPENDENCIES=1 sima-cli neat install apps`. Use it only when the installed Neat Library already matches the bundle. See [Install Apps](https://github.com/sima-neat/apps/blob/main/README.md#install-apps).

Install the latest Neat Apps runtime and enter the installed bundle:

```bash
sima-cli neat install apps
cd prebuilt-apps
APP_DIR=examples/anomaly-detection/patchcore-anomaly-detector
```

Run the remaining commands from `prebuilt-apps/`.

## Prepare the Model

The model is not in the model browser. The model package comes from the Model Zoo release below, which can differ from the installed platform version. Model Zoo downloads need your SiMa Developer Portal login, as [Models and Datasets](https://github.com/sima-neat/apps/blob/main/README.md#models-and-datasets) says.

| Model file | Role |
| --- | --- |
| `patchcore_wide_resnet50_2_bf16_mla.tar.gz` | Default |

```bash
export MODELZOO_VERSION="3.0.0"
mkdir -p models
cd models
sima-cli download "https://docs.sima.ai/pkg_downloads/SDK${MODELZOO_VERSION}/models/modalix/patchcore_wide_resnet50_2_bf16_mla.tar.gz"
cd ..
```

The shipped `model.path` is `../../../../../models/patchcore_wide_resnet50_2_bf16_mla.tar.gz`, which points at this file. A relative `model.path` starts at the folder of the config file.

## Prepare the Memory Bank

PatchCore learns only what a good part looks like. `--calibrate` runs the model on the known-good images in `app.nominal_images_dir`, keeps a small, diverse set of their patch features as the memory bank, and measures both thresholds on every 5th image, which it keeps out of the bank. It writes `memory_bank.npy` and `bank_meta.json` to `app.memory_bank_dir`, and every run reads them from there.

The bundled `assets/datasets/patchcore/` set makes the demo reproducible:

- `nominal/`: 16 known-good images. `app.nominal_images_dir` points here, so `--calibrate` builds the bank from 13 of them and measures the thresholds on the other 3.
- `held_out_normal/`: 4 more known-good images that calibration never sees.
- `images/`: one plain image, `plain_0.png`, and four with synthetic scratches, `scratch_0.png` to `scratch_3.png`.

For your own part, set `app.nominal_images_dir` to a folder of at least 5 known-good images of it, taken with the camera, framing, and lighting you run with. Then build the bank with C++:

```bash
./${APP_DIR}/src/cpp/pre-built/patchcore-anomaly-detector \
  --calibrate --config ${APP_DIR}/src/common/config.yaml
```

Or build it with Python. A bank built by one language loads in the other:

```bash
source ~/pyneat/bin/activate
pip install -r ${APP_DIR}/src/python/requirements.txt
python3 ${APP_DIR}/src/python/main.py \
  --calibrate --config ${APP_DIR}/src/common/config.yaml
```

Both print one line with the bank size and both thresholds. With the bundled set, the bank holds 4 patches from 13 images, with 3 held-out images:

```text
bank=<patches> patches from <images> images threshold=<threshold> patch_threshold=<patch-threshold> (<held-out> held-out images) saved=<app.memory_bank_dir>
```

Build the bank again whenever `model.path`, the part, the camera, or an `app.` setting other than `app.memory_bank_dir` changes.

- If every frame of the stream is flagged, build the bank from known-good images taken with that camera, at the framing you run with. PatchCore expects a fixed camera and a steady scene, and camera motion and lighting changes raise every score.
- If known-good parts in a busy or varied scene are flagged, raise `app.coreset_ratio` and build the bank again. Scoring time per frame grows with the bank.

## Prepare the Input

The shipped `input.type: rtsp` reads an RTSP stream that [Insight](https://developer.sima.ai/software/tools/insight/) hosts. No catalog video fits, because the stream must show the part that the memory bank was built from. Use a video of that part, taken with the same camera, framing, and lighting as the bank's images, in H.264, H.265, or MJPEG. In the Insight Web UI, upload the video, start it as a streaming source, and copy its RTSP URL into `input.source`. Use a host and port that the DevKit can reach, not `localhost`.

The run prints each error on stderr with the prefix `[ERR] `, in C++ and in Python. The quotes below leave the prefix out.

- If the run prints `failed to probe RTSP frame size: <url>; set input.width and input.height`, check the URL from the DevKit. If the stream plays but does not report its size, set `input.width` and `input.height`.

`input.type: image_dir` reads the bundled images and needs no step here.

## Configure

Open `${APP_DIR}/src/common/config.yaml`.

- `input.source` holds `rtsp://<rtsp-source-ip>:<port>/<stream-name>`. Set it to the RTSP URL from `Prepare the Input`.
- `input.codec` holds `h264`. Set it to the codec of the video: `h264`, `h265`, or `mjpeg`.
- `input.width`, `input.height`, and `input.fps` hold `0`, which makes the run read the frame size and rate from the stream.
- `output.insight.host` holds `<insight-host-ip>`. Set it to the address of the Insight host as the DevKit reaches it.
- `output.insight.video_port_base` holds `9000`, and `output.insight.metadata_port_base` holds `9100`. Set them to the video and metadata ports of Insight channel 0, from the `videoUDP` and `metadataUDP` ranges that `neat --json` reports. To show the stream on another channel, add the channel's number to both ports.
- If Insight shows `Metadata late` and no outlines, open the badge and raise the channel's video sync buffer to the value it offers.
- If the run ends with `<n> metadata messages dropped`, the metadata sender dropped that many messages because its socket buffer was full. The run still sent the video and the other frames' defects.
- `inference.frames` holds `0`, so an RTSP run goes on until you stop it with Ctrl-C. Set a positive number of frames for a run that ends by itself.
- To score a folder of images instead, set `input.type` to `image_dir` and `input.source` to `assets/datasets/patchcore/images`.

## Run

### C++

```bash
./${APP_DIR}/src/cpp/pre-built/patchcore-anomaly-detector \
  --config ${APP_DIR}/src/common/config.yaml
```

### Python

If you built the memory bank with C++, run `pip install -r ${APP_DIR}/src/python/requirements.txt` once after `source ~/pyneat/bin/activate`.

```bash
source ~/pyneat/bin/activate
python3 ${APP_DIR}/src/python/main.py \
  --config ${APP_DIR}/src/common/config.yaml
```

## Expected Result

With `input.type: rtsp`, the Insight channel that `output.insight.video_port_base` and `output.insight.metadata_port_base` select shows the stream with each defect outlined and labelled `anomaly` with its confidence, and a normal frame shows no outline. With `input.type: image_dir`, `output.dir` holds one image per input image, under the same file name, and only an anomalous image has red outlines. With the bundled `images/`, the run prints `scratch_<n>.png: ANOMALOUS score=<score> threshold=<threshold> regions=<regions>` for each scratched image and `plain_0.png: normal score=<score> threshold=<threshold> regions=0` for the plain one.
