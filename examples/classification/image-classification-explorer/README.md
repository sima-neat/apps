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

```text
How does an image move through image-classification-explorer?

   ┌──────────────────────────────────────────────┐
   │ Image folder, input.source                   │
   └──────────────────────────────────────────────┘
╭┄┄┄┄┄┄┄│┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄╮
┆ RUN   ▼ one BGR image at a time, model.run            ┆
┆  ┌──────────────────────────────────────────────┐     ┆
┆  │ Model, one per model[i], in turn             │     ┆
┆  │ shorter side 256, center 224 x 224           │     ┆
┆  │ ImageNet normalize, MLA                      │     ┆
┆  └──────────────────────────────────────────────┘     ┆
╰┄┄┄┄┄┄┄│┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄╯
        ▼ class scores
   ┌──────────────────────────────────────────────┐
   │ top_prediction (utils/classify)              │
   │ softmax top-1, label from model[i].labels    │
   └──────────────────────────────────────────────┘
        │ every model's top-1 class per image
        ▼
   ┌──────────────────────────────────────────────┐
   │ A line per image: classes, agree or disagree │
   │ output.dir/classifications.csv               │
   └──────────────────────────────────────────────┘
```

- The models run one after another, in the order of the `model` entries, and only one is loaded at a time. Each classifies every image with `model.run`, which sends one image and waits for its scores.
- The application sends each image as read, at any size up to 1920 x 1080. Neat prepares it as the model was evaluated: its `Crop` resize scales the shorter side to 256 pixels with antialiased bilinear sampling and cuts out the center 224 x 224.
- Neat then normalizes the image with the ImageNet mean and standard deviation and runs the model on the MLA.
- The application takes each model's highest score, its softmax probability, and its label from `model[i].labels`. The models agree on an image when they all choose the same class ID.

## Preview

![Image classification explorer: one image, four models, one verdict](../../../portal/assets/examples/classification/image-classification-explorer/image.png)

## Prerequisites

- `sima-cli` ([documentation](https://developer.sima.ai/software/tools/sima-cli/)) on the Modalix DevKit, or in a Neat SDK container paired with it.

## Install Apps

Install on the Modalix DevKit, or under `/workspace` in a Neat SDK container paired with it. Only the example itself must run on the DevKit. `sima-cli neat install apps` also offers to install the compatible Neat Library and Insight, and skips them when they are up to date. To keep the Neat Library and Insight you have without being asked, run the install as `NEAT_APPS_SKIP_DEPENDENCIES=1 sima-cli neat install apps`. See [Install Apps](https://github.com/sima-neat/apps/blob/main/README.md#install-apps).

Install the latest Neat Apps runtime and enter the installed bundle:

```bash
sima-cli neat install apps
cd prebuilt-apps
APP_DIR=examples/classification/image-classification-explorer
```

Run the remaining commands from `prebuilt-apps/`.

## Prepare the Model

| Model | Variant | Source |
| --- | --- | --- |
| `resnet_50` | `w16a16` | Model browser |
| `resnet_18` | `w16a16` | Model browser |
| `densenet_121` | `w16a16` | Model browser |
| `resnext_101_64x4d` | `w16a16` | Model browser |

Download the packages from the model browser with `sima-cli` 2.1.20 or newer
and extract each one in place:

```bash
for id in resnet_50 resnet_18 densenet_121 resnext_101_64x4d; do
  sima-cli models download --id "$id" --variant w16a16
  unzip -o "models/$id/w16a16/${id}_w16a16_default.zip" -d "models/$id/w16a16"
done
```

Each package is then `models/<id>/w16a16/<id>_w16a16_mpk.tar.gz`, the path the
shipped config names. Neat cannot load the ZIP itself.

## Configure

Open `${APP_DIR}/src/common/config.yaml`. It reads the four downloaded models from `models/`. Set:

- `input.source`: the folder of images. The application classifies every `.jpg`, `.jpeg`, `.png`, and `.bmp` file directly inside it, in file-name order, and does not search subfolders. Each image may be up to 1920 x 1080 pixels. The packaged `assets/datasets/coco` folder holds 21 images.
- `output.dir`: the folder for `classifications.csv`. Keep it apart from `input.source`.
- `model`: delete entries to compare fewer models, keeping at least two. Each entry's `id` is one of `resnet_50`, `resnet_18`, `densenet_121`, and `resnext_101_64x4d`, and names the model in the output. Another 224 x 224 ImageNet classifier needs its ID added to `MODEL_IDS` in `main.py` and `kModelIds` in `main.cpp`. Each entry's `path` is its package, relative to the config file, and `labels` is the ImageNet label file, relative to the working directory.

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

The application names each model as it runs it, then prints one line per image
with every model's class and probability and whether the models agree:

```text
Classifying 21 images with resnet_50
Classifying 21 images with resnet_18
Classifying 21 images with densenet_121
Classifying 21 images with resnext_101_64x4d
[1/21] 000000081061.jpg: resnet_50 studio couch (0.99), resnet_18 rocking chair (0.54), densenet_121 studio couch (0.38), resnext_101_64x4d studio couch (0.23) -> disagree
[2/21] 000000116439.jpg: resnet_50 canoe (0.61), resnet_18 paddle (0.42), densenet_121 umbrella (0.13), resnext_101_64x4d paddle (0.06) -> disagree
...
Done: 21 images, 4 models -> sandbox/image-classification-explorer/classifications.csv
```

`classifications.csv` holds one row per image and model, in the same order:

```text
image,model,class_id,label,probability
assets/datasets/coco/000000081061.jpg,resnet_50,831,studio couch,0.9915
assets/datasets/coco/000000081061.jpg,resnet_18,765,rocking chair,0.5412
assets/datasets/coco/000000081061.jpg,densenet_121,831,studio couch,0.3819
assets/datasets/coco/000000081061.jpg,resnext_101_64x4d,831,studio couch,0.2307
...
```

Classes and probabilities depend on the image and the model. Both
implementations print the same lines and write the same file.

## Troubleshooting

- `no .jpg, .jpeg, .png, or .bmp files in <folder>`: point `input.source` at a folder that holds images directly, not in subfolders.
- `[misconfig.input_capacity] Run::push: input width <w> exceeds configured capacity 1920`, or the same for the height and 1080: the image is larger than Neat accepts by default. Shrink it, or set `options.preprocess.input_max_width` and `input_max_height` in `model_options()` to your largest image.
- `the model scores <n> classes, but its labels file has <m>`: the package is not a 1000-class ImageNet model, or `labels` names another file.
- If a model fails to load, check that its `path` points to the extracted `_mpk.tar.gz` file, not the ZIP; a relative path starts at the config file.
- `labels file does not exist: <path>`: run from `prebuilt-apps/`, where the shipped `labels` path starts.

## Source Files

- C++ reference source: `src/cpp/main.cpp`, with `src/cpp/utils/classify.h` for the top-1 class and `src/cpp/utils/report.h` for the printed lines and the CSV file
- Python source: `src/python/main.py`, with the same helpers in `src/python/utils/`
- Shared config: `src/common/config.yaml`
- Class labels: `support/labels/imagenet1k.txt` at the root of the installed bundle, the 1000 ImageNet classes
- Helpers the examples share: `support/python/sima_examples/` at the root of the installed bundle, which `main.py` finds in a folder above itself, and their C++ reference source in `support/cpp/sima_examples/`

The packaged C++ source is an implementation reference. Run the executable under `src/cpp/pre-built/`; the installed bundle does not include CMake files.

## Development From Source

To modify, compile, or test this example, use the [Apps contributor workflow](https://github.com/sima-neat/apps/blob/main/CONTRIBUTING.md).
