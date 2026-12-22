# SSD-MobileNet Object Detector

## Metadata

| Field | Value |
| --- | --- |
| Category | object-detection |
| Difficulty | Intermediate |
| Tags | ssd, mobilenet, object-detection, folder-input, coco |
| Languages | C++, Python |
| Status | stable |
| Binary Name | ssd-mobilenet-object-detector |
| Model | SSD-MobileNet V1/V2 |

## Concept

Detects objects in a folder of images with SSD-MobileNet and saves annotated PNGs.

![ssd-mobilenet-object-detector graph topology](../../../portal/assets/examples/object-detection/ssd-mobilenet-object-detector/topology.svg)

The application reads the image files one at a time and sends each image to the SSD-MobileNet `Model`. `model.build()` builds the run once, from the first image, and every image goes through that run. The application takes the boxes from the tensor that the run returns, draws each box with its label from `model.labels` and its score, and saves the image as a PNG file in `output.dir`.

The application sets `preprocess.kind = Image` with `PreprocessColorFormat::BGR`, `ResizeMode::Stretch`, and the mean and stddev that TensorFlow's 300 x 300 SSD-MobileNet V1 and V2 were trained with. It therefore sends each image as OpenCV reads it, at its own size, and does no resizing or normalization of its own. It also sets `BoxDecodeType::Ssd`, which needs the `Stretch` resize, so the `Model` returns the boxes in the image's pixels, and the application only draws them.

## Preview

![SSD-MobileNetV2 object detector preview](../../../portal/assets/examples/object-detection/ssd-mobilenet-object-detector/image.png)

## Prerequisites

- `sima-cli` ([documentation](https://developer.sima.ai/software/tools/sima-cli/)) on the Modalix DevKit, or in a Neat SDK container paired with it.

## Install Apps

Install on the Modalix DevKit, or under `/workspace` in a Neat SDK container paired with it. Only the example itself must run on the DevKit. `sima-cli neat install apps` also offers to install the compatible Neat Library and Insight, and skips them when they are up to date. To keep the Neat Library and Insight you have without being asked, run the install as `NEAT_APPS_SKIP_DEPENDENCIES=1 sima-cli neat install apps`. Use it only when the installed Neat Library already matches the bundle. See [Install Apps](https://github.com/sima-neat/apps/blob/main/README.md#install-apps).

Install the latest Neat Apps runtime and enter the installed bundle:

```bash
sima-cli neat install apps
cd prebuilt-apps
APP_DIR=examples/object-detection/ssd-mobilenet-object-detector
```

Run the remaining commands from `prebuilt-apps/`.

## Prepare the Model

The model package comes from the Model Zoo release below, which can differ from the installed platform version. Model Zoo downloads need your SiMa Developer Portal login. Run `sima-cli login` once, or follow the device-login prompt that the first download prints.

| Model file | Role |
| --- | --- |
| `ssd_mobilenet_v2_modalix_int8_tess_mla_mpk.tar.gz` | Default |

The default package is SSD-MobileNet V2, compiled for INT8 and with tessellation inside the MLA. Download it:

```bash
export MODELZOO_VERSION="3.0.0"
mkdir -p models
cd models
sima-cli download "https://docs.sima.ai/pkg_downloads/SDK${MODELZOO_VERSION}/models/modalix/ssd_mobilenet_v2_modalix_int8_tess_mla_mpk.tar.gz"
cd ..
```

The shipped `model.path` is `../../../../../models/ssd_mobilenet_v2_modalix_int8_tess_mla_mpk.tar.gz`, which points at this file. A relative `model.path` starts at the folder of the config file.

If the model fails to load, check that `model.path` names the downloaded `_mpk.tar.gz` file.

## Configure

Open `${APP_DIR}/src/common/config.yaml`. Both languages print each error with the prefix `[ERR] `, which the messages below leave out. Set:

- `input.source` holds `assets/datasets/coco`, a folder of 21 images. Set it to your own folder to use your own images. The application reads every `.jpg`, `.jpeg`, `.png`, and `.bmp` file directly inside the folder, in any letter case, in file-name order, and skips subfolders. A relative `input.source` starts at the working directory, `prebuilt-apps/`, not at the config file.
- If the run prints `no .jpg, .jpeg, .png, or .bmp files in <folder>`, move the images directly into the folder that `input.source` names, not into its subfolders.
- If an image is wider than 1920 pixels or taller than 1080 pixels, the run fails on that image with Neat's input-size error. Resize the image to fit within 1920x1080 first. Each side is checked on its own, so a portrait image 1920 pixels tall fails too.
- `output.dir` holds `sandbox/ssd-mobilenet-object-detector`, the folder for the annotated PNG files. A relative `output.dir` starts at the working directory. Keep it apart from `input.source`, because the next run would read the annotated PNG files as input.
- If objects you expect have no box, lower `inference.min_score`.
- If one object gets two boxes of the same class, lower `inference.nms_iou`.
- If an image's detection count equals `inference.max_detections` and objects remain without a box, raise `inference.max_detections`.

## Run

### C++

```bash
./${APP_DIR}/src/cpp/pre-built/ssd-mobilenet-object-detector \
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

`output.dir` holds one `<image>_<extension>.png` per image in `input.source`, such as `000000081061_jpg.png` for `000000081061.jpg`, 21 files for `assets/datasets/coco`, each with its boxes, labels, and scores drawn. The run prints `[<index>/<total>] <image file> -> <image>_<extension>.png (<count> detections)` for each image and ends with `Done: <total> images processed`. An image with `0 detections` is normal when it shows none of the 80 COCO classes in `model.labels`.
