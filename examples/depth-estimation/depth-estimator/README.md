# Depth Estimator

## Metadata

| Field | Value |
| --- | --- |
| Category | depth-estimation |
| Difficulty | Intermediate |
| Tags | depth-estimation, depth-anything, folder-inference |
| Languages | C++, Python |
| Status | stable |
| Binary Name | depth-estimator |
| Model | depth_anything_3_small_1view_280x504, depth_anything_3_small_1view_378x504 (w8a16) |

## Concept

Estimates the depth of every image in a folder with Depth Anything 3 Small, and saves each image next to its depth map and the model's confidence in it.

![depth-estimator graph topology](../../../portal/assets/examples/depth-estimation/depth-estimator/topology.svg)

The application reads the image files one at a time and sends each image to the Depth Anything 3 Small `Model` with `model.run()`, which waits for the image's outputs. The `Model` returns two maps the size of its input: `depth`, and `depth_conf`, the model's confidence in each depth value. The application draws three panels side by side and saves them as one PNG file in `output.dir`: the part of the image the model saw, the depth in the Inferno colormap with nearer points brighter, and the confidence in gray with higher confidence brighter. It scales both maps within each image, so a brightness compares only within one image.

The application sets `preprocess.kind = Image` with `PreprocessColorFormat::BGR`, `ResizeMode::Crop`, and `NormalizePreset::ImageNet`, so it sends each image as OpenCV reads it, at its own size, and does no resizing or normalization of its own. `ResizeMode::Crop` scales each image until it covers the model input and cuts out the center, with no padding.

## Preview

![Depth estimator preview](../../../portal/assets/examples/depth-estimation/depth-estimator/image.png)

## Prerequisites

- `sima-cli` ([documentation](https://developer.sima.ai/software/tools/sima-cli/)) on the Modalix DevKit, or in a Neat SDK container paired with it.

## Install Apps

Install on the Modalix DevKit, or under `/workspace` in a Neat SDK container paired with it. Only the example itself must run on the DevKit. `sima-cli neat install apps` also offers to install the compatible Neat Library and Insight, and skips them when they are up to date. To keep the Neat Library and Insight you have without being asked, run the install as `NEAT_APPS_SKIP_DEPENDENCIES=1 sima-cli neat install apps`. Use it only when the installed Neat Library already matches the bundle. See [Install Apps](https://github.com/sima-neat/apps/blob/main/README.md#install-apps).

Install the latest Neat Apps runtime and enter the installed bundle:

```bash
sima-cli neat install apps
cd prebuilt-apps
APP_DIR=examples/depth-estimation/depth-estimator
```

Run the remaining commands from `prebuilt-apps/`.

## Prepare the Model

The models come from the [model browser](https://developer.sima.ai/models/). The default model is `depth_anything_3_small_1view_280x504` with the `w8a16` variant. The variant names the number format the model was compiled with: `w8a16` stores the weights as 8-bit integers and the activations in BF16, a 16-bit floating-point format.

| ID | Variants | Role |
| --- | --- | --- |
| `depth_anything_3_small_1view_280x504` | `w8a16` | Default (`w8a16`) |
| `depth_anything_3_small_1view_378x504` | `w8a16` | Supported |

The two models differ in their input size, height x width: 280 x 504 or 378 x 504. The application crops each image to that shape, so the 378 x 504 model keeps more of the height of a 4:3 image, and the 280 x 504 model suits 16:9 images.

Download the models and unpack them with `sima-cli` 2.1.20 or newer. The loop downloads every model it lists, so delete from the list each ID that you do not use:

```bash
for id in depth_anything_3_small_1view_280x504 depth_anything_3_small_1view_378x504; do
  sima-cli models download --id ${id} --variant w8a16
  unzip -o models/${id}/w8a16/${id}_w8a16_default.zip -d models/${id}/w8a16
done
```

`unzip` puts each model package next to its ZIP file, such as `models/depth_anything_3_small_1view_280x504/w8a16/depth_anything_3_small_1view_280x504_w8a16_mpk.tar.gz`. The packaged `model.path` reads that `.tar.gz` file, so the default model needs no edit.

To use the 378 x 504 model, set `model.path` in `${APP_DIR}/src/common/config.yaml` to `../../../../../models/depth_anything_3_small_1view_378x504/w8a16/depth_anything_3_small_1view_378x504_w8a16_mpk.tar.gz`. A relative `model.path` starts at the config file.

Both languages print each error with the prefix `[ERR] `, which the messages below leave out. If the model fails to load with `model archive must use .tar.gz`, `model.path` points to the downloaded ZIP file. Set it to the `_mpk.tar.gz` file that `unzip` puts next to the ZIP file. If the run prints `expected depth and depth_conf outputs, got <n> tensors`, `model.path` names a model other than Depth Anything 3 Small. Set it to one of the packages in the table.

## Configure

Open `${APP_DIR}/src/common/config.yaml`. Set:

- `input.source` holds `assets/datasets/coco`, a folder of 21 images. Set it to your own folder to use your own images. The application reads every `.jpg`, `.jpeg`, `.png`, and `.bmp` file directly inside the folder, in any letter case, in file-name order, and skips subfolders. A relative `input.source` starts at the working directory, `prebuilt-apps/`, not at the config file.
- If the run prints `no .jpg, .jpeg, .png, or .bmp files in <folder>`, move the images directly into the folder that `input.source` names, not into its subfolders.
- If an image is wider than 1920 pixels or taller than 1080 pixels, the run fails on that image with `input width <w> exceeds configured capacity 1920` or `input height <h> exceeds configured capacity 1080`. Each side is checked on its own, so a portrait image 1920 pixels tall fails too. Resize the image to fit within 1920 x 1080 first. For the Python application, you can instead set `options.preprocess.input_max_width` and `options.preprocess.input_max_height` in `model_options()` of `${APP_DIR}/src/python/main.py` to the size of your largest image.
- `output.dir` holds `sandbox/depth-estimator`, the folder for the depth PNG files. A relative `output.dir` starts at the working directory. Keep it apart from `input.source`, because the next run would read the depth PNG files as input.

## Run

### C++

```bash
./${APP_DIR}/src/cpp/pre-built/depth-estimator \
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

`output.dir` holds one `<image>.png` per image in `input.source`, 21 files for `assets/datasets/coco`, each 1512 x 280 pixels with the 280 x 504 model or 1512 x 378 pixels with the 378 x 504 model. The run prints `[<index>/<total>] <image file> -> <image>.png` for each image and ends with `Done: <total> images -> <output.dir>`. At startup, both languages print `[WARN] Model preprocess planner produced <N> advisory messages`, which is normal, because the `Model` takes the resize size from the model package.
