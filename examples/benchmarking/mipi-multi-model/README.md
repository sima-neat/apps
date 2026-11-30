# MIPI Multi-Model

## Metadata

| Field | Value |
| --- | --- |
| Category | benchmarking |
| Difficulty | Intermediate |
| Tags | camera, mipi, zero-copy, yolo26, pose, segmentation, classification, depth |
| Languages | Python |
| Status | stable |
| Binary Name | mipi-multi-model |
| Model | YOLO26, SSD-MobileNet V2, ResNet-50, MiDaS |

## Concept

Runs a selected detection, pose, segmentation, classification, or depth model on a strict zero-copy MIPI camera. Detection and segmentation can also stream video and metadata to Insight.

The application loads one profile per process, keeping MLA memory use predictable while making each task independently testable.

## Preview

![MIPI multi-model preview](../../../portal/assets/examples/benchmarking/mipi-multi-model/image.png)

## Prerequisites

- `sima-cli` ([documentation](https://developer.sima.ai/software/tools/sima-cli/)) on a supported Modalix or DevKit target.
- A MIPI camera supported by the installed kernel, libcamera pipeline, and IPA configuration.
- A Neat Library release whose camera bridge forwards the camera's own DMA-BUFs (Platform 3.0).

Confirm that libcamera sees the camera:

```bash
cam -l
```

## Install Apps

Install the latest Neat Apps runtime and enter the installed bundle:

```bash
sima-cli neat install apps
cd prebuilt-apps
APP_DIR=examples/benchmarking/mipi-multi-model
```

Run the remaining commands from `prebuilt-apps/`.

## Prepare the Model

The default profile uses YOLO26n detection. Every profile consumes a compiled `.tar.gz` package directly.

| Profile | Task | Model | Source |
| --- | --- | --- | --- |
| `detect` | YOLO26n detection | `yolo26n`, variant `w8a8` | Model browser |
| `pose` | YOLO26n pose | `yolo26n_pose`, variant `w16a16` | Model browser |
| `segment` | YOLO26n instance segmentation | `yolo26n_seg`, variant `w16a16` | Model browser |
| `ssd` | SSD-MobileNet V2 detection | `ssd_mobilenet_v2_modalix_int8_tess_mla_mpk.tar.gz` | Model Zoo |
| `classify` | ResNet-50 classification | `resnet_50`, variant `w8a8` | Model browser |
| `depth` | MiDaS v2.1 Small depth | `midas_v21_small_256_mpk.tar.gz` | Model Zoo |

Download the packages for the profiles you plan to run into `models/`. The [model browser](https://developer.sima.ai/models/) models download with `sima-cli` 2.1.20 or newer as a ZIP file with the model package and its license; unpack each one:

```bash
sima-cli models download --id yolo26n --variant w8a8
unzip -o models/yolo26n/w8a8/yolo26n_w8a8_default.zip -d models/yolo26n/w8a8
sima-cli models download --id yolo26n_pose --variant w16a16
unzip -o models/yolo26n_pose/w16a16/yolo26n_pose_w16a16_default.zip -d models/yolo26n_pose/w16a16
sima-cli models download --id yolo26n_seg --variant w16a16
unzip -o models/yolo26n_seg/w16a16/yolo26n_seg_w16a16_default.zip -d models/yolo26n_seg/w16a16
sima-cli models download --id resnet_50 --variant w8a8
unzip -o models/resnet_50/w8a8/resnet_50_w8a8_default.zip -d models/resnet_50/w8a8
```

SSD-MobileNet V2 and MiDaS are not in the model browser yet. Download them from the Model Zoo release below, which can differ from the installed platform version:

```bash
export MODELZOO_VERSION="3.0.0"
mkdir -p models
cd models
sima-cli download "https://docs.sima.ai/pkg_downloads/SDK${MODELZOO_VERSION}/models/modalix/midas_v21_small_256_mpk.tar.gz"
sima-cli download \
  "https://docs.sima.ai/pkg_downloads/SDK${MODELZOO_VERSION}/models/modalix/ssd_mobilenet_v2_modalix_int8_tess_mla_mpk.tar.gz"
cd ..
```

Each profile reads its package from `models/` by default: `models/<id>/<variant>/<id>_<variant>_mpk.tar.gz` for the model browser models, and `models/<file>` for the Model Zoo ones.

## Configure

Open `${APP_DIR}/src/common/config.yaml`. Change only `model.profile`; set `model.path` only when using a package outside `models/`. `runtime.frames` controls how many results are pulled. Set `insight.host` to stream detection or segmentation to Insight; `insight.video_port`, `insight.metadata_port`, `insight.channel`, and `insight.bitrate_kbps` select the destination. Each setting has a command-line override, such as `--insight-host`.

The camera path captures 1920x1080 NV12 at 30 FPS. Neat owns MPK parsing, model compatibility, decoding, and the EV74 preprocessing/postprocessing stages.

The graph ends with a manually added, named output so the composition is explicit:

```python
camera_graph.add(pyneat.nodes.camera_input(camera_options))
model_graph = model.graph(route)
model_graph.add(pyneat.nodes.output("results"))
```

## Run

List the available profiles:

```bash
source ~/pyneat/bin/activate
pip install -r ${APP_DIR}/src/python/requirements.txt
python3 ${APP_DIR}/src/python/main.py --list-profiles
```

Run the configured profile, or select one on the command line:

```bash
python3 ${APP_DIR}/src/python/main.py \
  --config ${APP_DIR}/src/common/config.yaml \
  --describe

python3 ${APP_DIR}/src/python/main.py \
  --config ${APP_DIR}/src/common/config.yaml \
  --profile pose
```

Stream YOLO26 detection or segmentation to Insight, using the `insight` settings from the configuration or these overrides:

```bash
python3 ${APP_DIR}/src/python/main.py \
  --profile segment \
  --model models/yolo26n_seg/w16a16/yolo26n_seg_w16a16_mpk.tar.gz \
  --continuous \
  --insight-host 192.168.1.127 \
  --insight-video-port 9000 \
  --insight-metadata-port 9100 \
  --insight-channel 0
```

The Insight graph links the camera to the model with `RealtimeLatestByStream`, so the model never works on a stale camera frame. It links the camera to the `VideoSender` with a plain link. Core drops no frame between the split and the sender, so each metadata message has its frame in Insight unless the network loses the RTP packets. The `FromRaw` sender runs in its own segment. When the encoder or the network is slow, Core waits until the sender takes the frame or the Run stops, and reports no error. The fan-out is serial, so the model waits too, and camera frames are dropped before the split. The exact effect is not verified, because no MIPI camera was available. Segmentation metadata includes per-instance polygons, class labels, confidence, and bounding boxes.

The application rejects the graph before execution, with or without Insight, unless Neat's camera
bridge refuses CPU copies. At run time the bridge forwards each camera frame's DMA-BUF to the
model without copying and stops the pipeline on any frame that would need a copy.

## Expected Result

Each frame prints the selected profile and a task-specific summary, followed by a `PASS` line. For example:

```text
frame=0 profile=detect detections=6
PASS strict-zero-copy MIPI -> YOLO26n object detection -> results
```

## Troubleshooting

- If camera discovery fails, confirm that `cam -l` reports a camera and that the correct overlay is installed.
- If model loading fails, confirm the file is a compiled `.tar.gz` model package compatible with the installed Neat runtime. Neat owns package parsing and compatibility validation.
- If the pipeline stops with `Camera buffer is not one forwardable DMA-BUF and copying is disabled`, the camera delivered a frame that is not one DMA-BUF. Use the platform `libcamera` package, which delivers each frame as one DMA-BUF.
- Run with `--validate-model-only` to inspect the package without loading Neat or opening the camera.

## Source Files

- Python source: `src/python/main.py`
- Model profile and package handling: `src/python/model_profiles.py`
- Shared runtime configuration: `src/common/config.yaml`

## Development From Source

To modify or test this example, use the [Apps contributor workflow](https://github.com/sima-neat/apps/blob/main/CONTRIBUTING.md).
