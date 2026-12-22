# FastFlow Anomaly Detector

## Metadata

| Field | Value |
| --- | --- |
| Category | anomaly-detection |
| Difficulty | Intermediate |
| Tags | anomaly-detection, fastflow, segmentation, rtsp, insight |
| Languages | C++, Python |
| Status | stable |
| Binary Name | fastflow-anomaly-detector |
| Model | fastflow_demo |

## Concept

Flags surface defects on parts in one H.264, H.265, or MJPEG RTSP stream with an anomaly model trained on good parts only, and outlines each defect in Insight.

![fastflow-anomaly-detector graph topology](../../../portal/assets/examples/anomaly-detection/fastflow-anomaly-detector/topology.svg)

The FastFlow `Model` turns each frame into an anomaly map, which holds for each pixel the probability that it does not show a good part. The application keeps each connected region of the map at or above `app.anomaly_threshold` that covers at least `app.min_region_px` map pixels as a defect. `MetadataSender` sends up to `inference.max_detections` defects per frame to Insight as polygons labelled `anomaly` with the region's highest probability, and a frame without a defect clears the last outline. A FastFlow model knows one product. The packaged `fastflow_demo` model knows blue discs, and [Use Your Own Model](#use-your-own-model) makes one for your part.

The application connects one `RtspEncodedInput` to both `SimaDecode` and `VideoSender` with `Graph::connect()`, and sets `VideoSenderOptions::Passthrough`. One RTSP connection then feeds both the model and Insight, and the DevKit encodes no video for Insight. The `Model` resizes each frame with `ResizeMode::Stretch`, so the map covers the whole frame and each defect lands where it is in the video.

## Preview

![FastFlow anomaly detector preview](../../../portal/assets/examples/anomaly-detection/fastflow-anomaly-detector/image.png)

## Prerequisites

- `sima-cli` ([documentation](https://developer.sima.ai/software/tools/sima-cli/)) on the Modalix DevKit, or in a Neat SDK container paired with it.
- [Insight](https://developer.sima.ai/software/tools/insight/) running on a host the DevKit can reach. It streams the input video and shows the output. `Configure` names its host and ports.
- A video of the parts that the model was trained on, with square frames, in H.264, H.265, or MJPEG. `Prepare the Input` says what the video needs.

## Install Apps

Install on the Modalix DevKit, or under `/workspace` in a Neat SDK container paired with it. Only the example itself must run on the DevKit. `sima-cli neat install apps` also offers to install the compatible Neat Library and Insight, and skips them when they are up to date. To keep the Neat Library and Insight you have without being asked, run the install as `NEAT_APPS_SKIP_DEPENDENCIES=1 sima-cli neat install apps`. Use it only when the installed Neat Library already matches the bundle. See [Install Apps](https://github.com/sima-neat/apps/blob/main/README.md#install-apps).

Install the latest Neat Apps runtime and enter the installed bundle:

```bash
sima-cli neat install apps
cd prebuilt-apps
APP_DIR=examples/anomaly-detection/fastflow-anomaly-detector
```

Run the remaining commands from `prebuilt-apps/`.

## Prepare the Model

The model package comes from the Model Zoo release below, which can differ from the installed platform version. Model Zoo downloads need your SiMa Developer Portal login. Run `sima-cli login` once, or follow the device-login prompt that the first download prints.

| Model file | Role |
| --- | --- |
| `fastflow_demo_mpk.tar.gz` | Default |

```bash
export MODELZOO_VERSION="3.0.0"
mkdir -p models
cd models
sima-cli download "https://docs.sima.ai/pkg_downloads/SDK${MODELZOO_VERSION}/models/modalix/fastflow_demo_mpk.tar.gz"
cd ..
```

The shipped `model.path` is `../../../../../models/fastflow_demo_mpk.tar.gz`, which points at this file. A relative `model.path` starts at the folder of the config file.

`model.id` names the kind of package that `model.path` holds. It holds `fastflow_demo` for this package. For a package that [Use Your Own Model](#use-your-own-model) compiles from an anomalib export, set it to `anomalib`, because such a package normalizes the frames inside its graph.

## Prepare the Input

The shipped config reads an RTSP stream that [Insight](https://developer.sima.ai/software/tools/insight/) hosts. No catalog video fits, because the stream must show the parts that the model was trained on. The packaged `fastflow_demo` model knows only the blue discs it was trained on, and it flags most frames of other parts. For your own parts, use a model from [Use Your Own Model](#use-your-own-model).

Use a video of those parts in H.264, H.265, or MJPEG, with square frames. FastFlow was trained on square images, and the application stretches each frame to the model input, so a frame that is not square is distorted and scores worse. In the Insight Web UI, upload the video, start it as a streaming source, and copy its RTSP URL into `input.source`. Use a host and port that the DevKit can reach, not `localhost`.

The C++ and the Python application print each error on stderr with the prefix `[ERR] `, which the messages below leave out.

- If the run prints `failed to probe RTSP frame size: <url>; set input.width and input.height` or `failed to probe RTSP frame rate: <url>; set input.fps`, check the URL from the DevKit. If the stream plays but does not report its size or rate, set the keys that the message names, as `Configure` says.
- If the run stops with `anomaly_map output closed unexpectedly` in C++ or `anomaly_map output closed: <error>` in Python, the stream ended or dropped. Check that the streaming source still plays and that the DevKit reaches its URL, then run again.

## Configure

Open `${APP_DIR}/src/common/config.yaml`.

- `input.source` holds `rtsp://<rtsp-source-ip>:<port>/<stream-name>`. Set it to the RTSP URL from `Prepare the Input`.
- `input.codec` holds `h264`. Set it to the codec of the video: `h264`, `h265`, or `mjpeg`.
- `input.width`, `input.height`, and `input.fps` hold `0`, so the application reads each value from the RTSP stream. Set a value only for a stream that does not report it. The application uses a value set here as it is, so it must match the stream.
- `output.insight.host` holds `<insight-host-ip>`. Set it to the address of the Insight host as the DevKit reaches it.
- `output.insight.video_port_base` holds `9000`, and `output.insight.metadata_port_base` holds `9100`. Set them to the video and metadata ports of Insight channel 0, from the `videoUDP` and `metadataUDP` ranges that `neat --json` reports. To show the stream on another channel, add the channel's number to both ports.
- If Insight shows `Metadata late` and no outlines, open the badge and raise the channel's video sync buffer to the value it offers.
- If the run ends with `<count> metadata messages dropped`, the metadata sender dropped that many messages because its socket buffer was full. The run still sent the video and the other frames' defects.
- `inference.frames` holds `0`, so the run goes on until you stop it with Ctrl-C. Set a positive number of frames for a run that ends by itself.
- If good parts are flagged, raise `app.min_region_px`. The shipped value was measured on the blue discs, so measure it again for each part, as [Use Your Own Model](#use-your-own-model) says.
- If defective parts show no outline, check that `model.id` matches the package that `model.path` names, and that the frames are square.

## Run

### C++

```bash
./${APP_DIR}/src/cpp/pre-built/fastflow-anomaly-detector \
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

The Insight channel that `output.insight.video_port_base` and `output.insight.metadata_port_base` select shows the stream with each defect outlined and labelled `anomaly` with its highest probability, and a frame of a good part shows no outline. When the run stops, also after Ctrl-C, it prints `processed=<frames> flagged=<flagged> video_sender=<host>:<port>`, where `<flagged>` counts the frames with a defect.

## Use Your Own Model

**1. Train and export with anomalib 2.6.** Install anomalib 2.6.2 in a Python environment of its own:

```bash
pip install anomalib==2.6.2
anomalib install
```

From 2.7.0 on, anomalib exports ONNX only through `torch.export`, which writes a different graph at opset 18 that `compile_model.py` does not handle. A model already trained with 2.7.0 needs no retraining: export its checkpoint with 2.6.2.

Train FastFlow on square photos of good parts with [anomalib](https://github.com/open-edge-platform/anomalib), using its `Fastflow` model and `Folder` dataset. Set `flow_steps: 4` and `conv3x3_only: true` in the model config: anomalib's default of 8 steps loses pixel accuracy in bfloat16 on the MLA, 4 steps keep it. Export at 256x256:

```bash
anomalib export --model Fastflow --ckpt_path model.ckpt --export_type onnx --input_size "[256, 256]"
```

**2. Compile.** On the development host, in the Model Compiler environment, from a clone of this repository (the compile helper is not part of the installed bundle):

```bash
activate-model-compiler
python3 examples/anomaly-detection/fastflow-anomaly-detector/scripts/compile_model.py \
  --model model.onnx --calib-images /data/my_product/train/good
```

The script converts the network to bfloat16 and writes `build/model/model_mpk.tar.gz`. It patches two constructs in anomalib's export that the Model Compiler mishandles, the per-image LayerNorm and the 5-D map average; without the patches the package produces noise or does not load. There is no INT8: FastFlow's coupling blocks amplify 8-bit error until the map saturates on every image.

`--calib-images` needs photographs of real good parts even though bfloat16 fits no quantisation scales. Compiled from a synthetic input instead, the same export scores image AUROC 0.50 with the map saturated on every image, against 0.99 with the photographs.

**3. Plug in.** Copy the package to `models/` and change three keys in `config.yaml` together:

```yaml
model:
  id: anomalib               # anomalib packages normalize inside their graph
  path: ../../../../../models/model_mpk.tar.gz
app:
  min_region_px: 1000        # smallest region that counts as a defect; per product
```

For `app.min_region_px`, run the application on good parts and raise the value until the summary reports `flagged=0`, then check that defective parts are still flagged. Measured on MVTec AD bottle on a Modalix, the 4-step model keeps image AUROC 0.99 and pixel AUROC 0.97, and a package runs at about 7 ms per inference.
