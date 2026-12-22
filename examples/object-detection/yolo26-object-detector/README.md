# YOLO26 Object Detector

## Metadata

| Field | Value |
| --- | --- |
| Category | object-detection |
| Difficulty | Beginner |
| Tags | object-detection, yolo26, folder-inference |
| Languages | C++, Python |
| Status | stable |
| Binary Name | yolo26-object-detector |
| Model | yolo26m (w16a16) |

## Concept

Detects objects in a folder of images with YOLO26 and saves copies annotated with boxes, labels, and confidence scores.

![yolo26-object-detector graph topology](../../../portal/assets/examples/object-detection/yolo26-object-detector/topology.svg)

The application reads the image files one at a time and sends each image to the YOLO26 `Model`. `model.build()` builds the run once, from the first image, and every image goes through that run. The application takes the boxes from the tensor that the run returns, draws each box with its label from `model.labels` and its score, and saves the image as a PNG file in `output.dir`.

The application sets `preprocess.kind = Image` with `PreprocessColorFormat::BGR` and `NormalizePreset::COCO_YOLO`, so it sends each image as OpenCV reads it, at its own size, and does no resizing or normalization of its own. It also sets `BoxDecodeType::YoloV26`, so the `Model` returns the boxes in the image's pixels, and the application only draws them.

## Preview

![YOLO26 object detector preview](../../../portal/assets/examples/object-detection/yolo26-object-detector/image.png)

## Prerequisites

- `sima-cli` ([documentation](https://developer.sima.ai/software/tools/sima-cli/)) on the Modalix DevKit, or in a Neat SDK container paired with it.

## Install Apps

Install on the Modalix DevKit, or under `/workspace` in a Neat SDK container paired with it. Only the example itself must run on the DevKit. `sima-cli neat install apps` also offers to install the compatible Neat Library and Insight, and skips them when they are up to date. To keep the Neat Library and Insight you have without being asked, run the install as `NEAT_APPS_SKIP_DEPENDENCIES=1 sima-cli neat install apps`. Use it only when the installed Neat Library already matches the bundle. See [Install Apps](https://github.com/sima-neat/apps/blob/main/README.md#install-apps).

Install the latest Neat Apps runtime and enter the installed bundle:

```bash
sima-cli neat install apps
cd prebuilt-apps
APP_DIR=examples/object-detection/yolo26-object-detector
```

Run the remaining commands from `prebuilt-apps/`.

## Prepare the Model

The models come from the [model browser](https://developer.sima.ai/models/). The default model is `yolo26m` with the `w16a16` variant. Download it and unpack it with `sima-cli` 2.1.20 or newer:

```bash
sima-cli models download --id yolo26m --variant w16a16
unzip -o models/yolo26m/w16a16/yolo26m_w16a16_default.zip -d models/yolo26m/w16a16
```

The download is a ZIP file with the model package and its license. `unzip` puts the model package, `models/yolo26m/w16a16/yolo26m_w16a16_mpk.tar.gz`, next to the ZIP file. The packaged `model.path` reads that `.tar.gz` file, so the default model needs no edit.

| ID | Variants | Role |
| --- | --- | --- |
| `yolo26m` | `w8a8`, `w8a16`, `w16a16` | Default (`w16a16`) |
| `yolo26n` | `w8a8`, `w8a16`, `w16a16` | Supported |
| `yolo26s` | `w8a8`, `w8a16`, `w16a16` | Supported |
| `yolo26l` | `w8a16`, `w16a16` | Supported |
| `yolo26x` | `w8a8`, `w8a16`, `w16a16` | Supported |

To use another model, download it in the `w16a16` variant. The loop downloads every model it lists, so delete from the list each ID that you do not use:

```bash
for id in yolo26n yolo26s yolo26l yolo26x; do
  sima-cli models download --id ${id} --variant w16a16
  unzip -o models/${id}/w16a16/${id}_w16a16_default.zip -d models/${id}/w16a16
done
```

Then set `model.path` in `${APP_DIR}/src/common/config.yaml` to the package of the model you use. A relative `model.path` starts at the config file:

- `yolo26n`: `../../../../../models/yolo26n/w16a16/yolo26n_w16a16_mpk.tar.gz`
- `yolo26s`: `../../../../../models/yolo26s/w16a16/yolo26s_w16a16_mpk.tar.gz`
- `yolo26l`: `../../../../../models/yolo26l/w16a16/yolo26l_w16a16_mpk.tar.gz`
- `yolo26x`: `../../../../../models/yolo26x/w16a16/yolo26x_w16a16_mpk.tar.gz`

Both languages print each error with the prefix `[ERR] `. If the model fails to load with `model archive must use .tar.gz`, `model.path` points to the downloaded ZIP file. Set it to the `_mpk.tar.gz` file that `unzip` puts next to the ZIP file.

## Configure

Open `${APP_DIR}/src/common/config.yaml`. Set:

- `input.source` holds `assets/datasets/coco`, a folder of 21 images. Set it to your own folder to use your own images. The application reads every `.jpg`, `.jpeg`, `.png`, and `.bmp` file directly inside the folder, in any letter case, in file-name order, and skips subfolders. A relative `input.source` starts at the working directory, `prebuilt-apps/`, not at the config file.
- If the run prints `image folder does not exist: <folder>`, set `input.source` to an existing folder, relative to `prebuilt-apps/` or as an absolute path.
- If the run prints `no .jpg, .jpeg, .png, or .bmp files in <folder>`, move the images directly into the folder that `input.source` names, not into its subfolders.
- If the run prints `cannot read image: <path>`, replace or remove that file, because OpenCV cannot read it.
- If an image is wider than 1920 pixels or taller than 1080 pixels, the run fails on that image with Neat's input-size error. Resize the image to fit within 1920x1080 first. Each side is checked on its own, so a portrait image 1920 pixels tall fails too.
- `output.dir` is the folder for the annotated PNG files. A relative `output.dir` starts at the working directory. Keep it apart from `input.source`, because the next run would read the annotated PNG files as input.
- If objects you expect have no box, lower `inference.min_score`. Keep it below 1, because the build fails at 1.0.
- If one object gets two boxes of the same class, lower `inference.nms_iou`.
- If an image's detection count equals `inference.max_detections` and objects remain without a box, raise `inference.max_detections`.

## Run

### C++

```bash
./${APP_DIR}/src/cpp/pre-built/yolo26-object-detector \
  --config ${APP_DIR}/src/common/config.yaml
```

### Python

```bash
source ~/pyneat/bin/activate
pip install -r ${APP_DIR}/src/python/requirements.txt
python3 ${APP_DIR}/src/python/main.py \
  --config ${APP_DIR}/src/common/config.yaml
```

If the run prints `labels file does not exist: support/labels/coco80.txt`, run the command from `prebuilt-apps/`, because `model.labels` starts at the working directory.

## Expected Result

`output.dir` holds one `<image>_yolo26.png` per image in `input.source`, 21 files for `assets/datasets/coco`, each with its boxes, labels, and scores drawn. The run prints `[<index>/<total>] <image file>: <count> detections -> <image>_yolo26.png` for each image and ends with `Done: <total> images processed`. An image with `0 detections` is normal when it shows none of the 80 COCO classes.
