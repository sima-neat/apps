# DETR Object Detector

## Metadata

| Field | Value |
| --- | --- |
| Category | object-detection |
| Difficulty | Intermediate |
| Tags | detr, object-detection, folder-input, coco |
| Languages | C++, Python |
| Status | stable |
| Binary Name | detr-object-detector |
| Model | detr_resnet_50 (w16a16) |

## Concept

Detects objects in a folder of images with DETR and saves annotated images with class labels and confidence scores.

![detr-object-detector graph topology](../../../portal/assets/examples/object-detection/detr-object-detector/topology.svg)

The application reads the image files one at a time and sends each image to the DETR `Model`. `model.build()` builds the run once, from the first image, and every image goes through that run. The application takes the boxes from the tensor that the run returns, draws each box with its label from `model.labels` and its score, and saves the image as a PNG file in `output.dir`.

The application sets `preprocess.kind = Image` with `input_max_width` and `input_max_height` set to the largest width and height in the folder, so the images can have different sizes, and a photo larger than 1920x1080 works too. It sets `ResizeMode::Stretch`, which `BoxDecodeType::Detr` needs, with `ResizeInterpolation::BilinearAntialiased` and `NormalizePreset::ImageNet`, so the application does no resizing or normalization of its own. With `BoxDecodeType::Detr`, the `Model` returns the boxes in the image's pixels, and the application only draws them.

## Preview

![DETR object detector preview](../../../portal/assets/examples/object-detection/detr-object-detector/image.png)

## Prerequisites

- `sima-cli` ([documentation](https://developer.sima.ai/software/tools/sima-cli/)) on the Modalix DevKit, or in a Neat SDK container paired with it.

## Install Apps

Install on the Modalix DevKit, or under `/workspace` in a Neat SDK container paired with it. Only the example itself must run on the DevKit. `sima-cli neat install apps` also offers to install the compatible Neat Library and Insight, and skips them when they are up to date. To keep the Neat Library and Insight you have without being asked, run the install as `NEAT_APPS_SKIP_DEPENDENCIES=1 sima-cli neat install apps`. Use it only when the installed Neat Library already matches the bundle. See [Install Apps](https://github.com/sima-neat/apps/blob/main/README.md#install-apps).

Install the latest Neat Apps runtime and enter the installed bundle:

```bash
sima-cli neat install apps
cd prebuilt-apps
APP_DIR=examples/object-detection/detr-object-detector
```

Run the remaining commands from `prebuilt-apps/`.

## Prepare the Model

The models come from the [model browser](https://developer.sima.ai/models/). The default model is `detr_resnet_50` with the `w16a16` variant. Download it and unpack it with `sima-cli` 2.1.20 or newer:

```bash
sima-cli models download --id detr_resnet_50 --variant w16a16
unzip -o models/detr_resnet_50/w16a16/detr_resnet_50_w16a16_default.zip -d models/detr_resnet_50/w16a16
```

The download is a ZIP file with the model package. `unzip` puts the model package, `models/detr_resnet_50/w16a16/detr_resnet_50_w16a16_mpk.tar.gz`, next to the ZIP file. The shipped `model.path` already names that file.

| ID | Variants | Role |
| --- | --- | --- |
| `detr_resnet_50` | `w16a16`, `w8a8_mixed` | Default (`w16a16`) |
| `detr_resnet_101` | `w16a16`, `w8a8_mixed` | Supported |

A variant names the number format the model was compiled with. `w16a16` stores the weights and the activations in BF16, a 16-bit floating-point format. The model reads its input size from the package, so both models run with the same config. `BoxDecodeType::Detr` reads box logits and class logits with a background class, so use a package from this table.

To use `detr_resnet_101`, download it in the `w16a16` variant:

```bash
sima-cli models download --id detr_resnet_101 --variant w16a16
unzip -o models/detr_resnet_101/w16a16/detr_resnet_101_w16a16_default.zip -d models/detr_resnet_101/w16a16
```

Then set `model.path` in `${APP_DIR}/src/common/config.yaml` to `../../../../../models/detr_resnet_101/w16a16/detr_resnet_101_w16a16_mpk.tar.gz`. A relative `model.path` starts at the config file.

To use the `w8a8_mixed` variant, download it in the same way. The loop downloads it for both models, so delete from the list the ID that you do not use:

```bash
for id in detr_resnet_50 detr_resnet_101; do
  sima-cli models download --id ${id} --variant w8a8_mixed
  unzip -o models/${id}/w8a8_mixed/${id}_w8a8_mixed_default.zip -d models/${id}/w8a8_mixed
done
```

Then set `model.path` to the package of the model you use:

- `detr_resnet_50`: `../../../../../models/detr_resnet_50/w8a8_mixed/detr_resnet_50_w8a8_mixed_mpk.tar.gz`
- `detr_resnet_101`: `../../../../../models/detr_resnet_101/w8a8_mixed/detr_resnet_101_w8a8_mixed_mpk.tar.gz`

If the model fails to load, check that `model.path` names the `_mpk.tar.gz` file that `unzip` made, not the ZIP file.

## Configure

Open `${APP_DIR}/src/common/config.yaml`. Set:

- `input.source` holds `assets/datasets/coco`, a folder of 21 images. Set it to your own folder to use your own images. The application reads every `.jpg`, `.jpeg`, `.png`, and `.bmp` file directly inside the folder, in any letter case, in file-name order, and skips subfolders. A relative `input.source` starts at the working directory, `prebuilt-apps/`, not at the config file.
- The C++ and the Python application print each error with the prefix `[ERR] `, which the message below leaves out. If the run prints `no .jpg, .jpeg, .png, or .bmp files in <folder>`, move the images directly into the folder that `input.source` names, not into its subfolders.
- `output.dir` holds `sandbox/detr-object-detector`, the folder for the annotated PNG files. A relative `output.dir` starts at the working directory. Keep it apart from `input.source`, because the next run would read the annotated PNG files as input.
- If objects you expect have no box, lower `inference.min_score`.
- If an image's detection count equals `inference.max_detections` and objects remain without a box, raise `inference.max_detections`.

## Run

### C++

```bash
./${APP_DIR}/src/cpp/pre-built/detr-object-detector \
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

`output.dir` holds one `<image>_detr.png` per image in `input.source`, 21 files for `assets/datasets/coco`, each with its boxes, labels, and scores drawn. The run prints `[<index>/<total>] <image file>: <count> detections -> <image>_detr.png` for each image and ends with `Done: <total> images processed`.
