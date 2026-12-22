# Image Classification Explorer

## Metadata

| Field | Value |
| --- | --- |
| Category | classification |
| Difficulty | Beginner |
| Tags | classification, imagenet, folder-input, model-comparison |
| Languages | C++, Python |
| Status | stable |
| Binary Name | image-classification-explorer |
| Model | resnet_50, resnet_18, densenet_121, resnext_101_64x4d (w16a16) |

## Concept

Classifies a folder of images with several ImageNet models and shows, for each image, every model's top class and whether the models agree.

![image-classification-explorer graph topology](../../../portal/assets/examples/classification/image-classification-explorer/topology.svg)

The application runs the models one after another, in the order of the `model` entries, and loads only one at a time. Each `Model` classifies every image with `model.run()`, which sends one image and waits for its class scores. The application takes the top class, its softmax probability, and its label from the entry's `labels` file. The models agree on an image when they all choose the same class ID.

The application sets `preprocess.kind = Image` with `PreprocessColorFormat::BGR`, `ResizeMode::Crop` with `shorter_side = 256`, and `NormalizePreset::ImageNet`. It sends each image as OpenCV reads it, at its own size, and the `Model` prepares it with the ImageNet "resize 256, crop 224" recipe that these models were evaluated with. The application does no resizing or normalization of its own.

## Preview

![Image classification explorer: one image, four models, one verdict](../../../portal/assets/examples/classification/image-classification-explorer/image.png)

## Prerequisites

- `sima-cli` ([documentation](https://developer.sima.ai/software/tools/sima-cli/)) on the Modalix DevKit, or in a Neat SDK container paired with it.

## Install Apps

Install on the Modalix DevKit, or under `/workspace` in a Neat SDK container paired with it. Only the example itself must run on the DevKit. `sima-cli neat install apps` also offers to install the compatible Neat Library and Insight, and skips them when they are up to date. To keep the Neat Library and Insight you have without being asked, run the install as `NEAT_APPS_SKIP_DEPENDENCIES=1 sima-cli neat install apps`. Use it only when the installed Neat Library already matches the bundle. See [Install Apps](https://github.com/sima-neat/apps/blob/main/README.md#install-apps).

Install the latest Neat Apps runtime and enter the installed bundle:

```bash
sima-cli neat install apps
cd prebuilt-apps
APP_DIR=examples/classification/image-classification-explorer
```

Run the remaining commands from `prebuilt-apps/`.

## Prepare the Model

The models come from the [model browser](https://developer.sima.ai/models/). The shipped config compares all four models below, each in the `w16a16` variant, which stores the weights and the activations in BF16, a 16-bit floating-point format.

| ID | Variants | Role |
| --- | --- | --- |
| `resnet_50` | `w16a16` | Default |
| `resnet_18` | `w16a16` | Default |
| `densenet_121` | `w16a16` | Default |
| `resnext_101_64x4d` | `w16a16` | Default |

Download the models and unpack them with `sima-cli` 2.1.20 or newer. The loop downloads every model it lists. To compare fewer models, delete each ID that you do not use from the list, and delete its entry under `model`, as `Configure` says:

```bash
for id in resnet_50 resnet_18 densenet_121 resnext_101_64x4d; do
  sima-cli models download --id ${id} --variant w16a16
  unzip -o models/${id}/w16a16/${id}_w16a16_default.zip -d models/${id}/w16a16
done
```

Each download is a ZIP file with the model package and its license. `unzip` puts the model package, `models/<id>/w16a16/<id>_w16a16_mpk.tar.gz`, next to the ZIP file. The shipped `path` of each `model` entry already names that file. A relative `path` starts at the config file:

- `resnet_50`: `../../../../../models/resnet_50/w16a16/resnet_50_w16a16_mpk.tar.gz`
- `resnet_18`: `../../../../../models/resnet_18/w16a16/resnet_18_w16a16_mpk.tar.gz`
- `densenet_121`: `../../../../../models/densenet_121/w16a16/densenet_121_w16a16_mpk.tar.gz`
- `resnext_101_64x4d`: `../../../../../models/resnext_101_64x4d/w16a16/resnext_101_64x4d_w16a16_mpk.tar.gz`

Both languages print each error with the prefix `[ERR] `. If a model fails to load with `model archive must use .tar.gz`, its `path` points to the downloaded ZIP file. Set it to the `_mpk.tar.gz` file that `unzip` puts next to the ZIP file.

## Configure

Open `${APP_DIR}/src/common/config.yaml`. Set:

- `input.source` holds `assets/datasets/coco`, a folder of 21 images. Set it to your own folder to use your own images. The application classifies every `.jpg`, `.jpeg`, `.png`, and `.bmp` file directly inside the folder, in any letter case, in file-name order, and skips subfolders. A relative `input.source` starts at the working directory, `prebuilt-apps/`, not at the config file.
- If the run prints `no .jpg, .jpeg, .png, or .bmp files in <folder>`, move the images directly into the folder that `input.source` names, not into its subfolders.
- If an image is wider than 1920 pixels or taller than 1080 pixels, the run fails on that image with Neat's input-size error. Each side is checked on its own, so a portrait image 1920 pixels tall fails too. Resize the image to fit within 1920 x 1080 first. For the Python application, you can instead set `options.preprocess.input_max_width` and `options.preprocess.input_max_height` in `model_options()` of `main.py` to your largest image.
- `output.dir` holds `sandbox/image-classification-explorer`, the folder for `classifications.csv`. A relative `output.dir` starts at the working directory.
- `model` holds one entry per model to compare, in the order they run. Delete entries to compare fewer models, and keep at least two. Each entry's `id` is one of `resnet_50`, `resnet_18`, `densenet_121`, and `resnext_101_64x4d`, and names the model in the output. Its `path` is the model package from `Prepare the Model`. Its `labels` holds `support/labels/imagenet1k.txt`, the 1000 ImageNet classes, and a relative `labels` path starts at the working directory, `prebuilt-apps/`.
- To compare another 224 x 224 ImageNet classifier with the Python application, add its ID to `MODEL_IDS` in `${APP_DIR}/src/python/main.py`, then add its entry under `model`. The C++ application in the bundle is already built, so it compares only the four models above.
- If the run prints `the model scores <n> classes, but its labels file has <m>`, the package is not a 1000-class ImageNet model, or the entry's `labels` names another file.

## Run

### C++

```bash
./${APP_DIR}/src/cpp/pre-built/image-classification-explorer \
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

The run prints `[<index>/<total>] <image file>: <model> <label> (<probability>), ... -> agree` for each image, with one `<model> <label> (<probability>)` per `model` entry, and `disagree` in place of `agree` when the models choose different classes. It ends with `Done: <images> images, <models> models -> <output.dir>/classifications.csv`. `classifications.csv` in `output.dir` starts with the header `image,model,class_id,label,probability` and holds one row per image and model, in the same order.
