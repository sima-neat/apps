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

```text
How does an image move through depth-estimator?

   ┌──────────────────────────────────────────────┐
   │ Image folder, input.source                   │
   └──────────────────────────────────────────────┘
╭┄┄┄┄┄┄┄│┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄╮
┆ RUN   ▼ one BGR image at a time, model.run            ┆
┆  ┌──────────────────────────────────────────────┐     ┆
┆  │ Model, model.path                            │     ┆
┆  │ cover 280 x 504 or 378 x 504, center crop    │     ┆
┆  │ ImageNet normalize, MLA                      │     ┆
┆  └──────────────────────────────────────────────┘     ┆
╰┄┄┄┄┄┄┄│┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄╯
        ▼ depth, depth_conf
   ┌──────────────────────────────────────────────┐
   │ depth_view (utils/visualize)                 │
   │ image | depth, Inferno | confidence, gray    │
   └──────────────────────────────────────────────┘
        │ one PNG per image
        ▼
   ┌──────────────────────────────────────────────┐
   │ output.dir/<image name>.png                  │
   └──────────────────────────────────────────────┘
```

- The application sends each image as read, at any size up to 1920 x 1080, with `model.run`, which sends one image and waits for its outputs.
- Neat prepares the image as the model expects: its `Crop` resize scales the image with antialiased bilinear sampling until it covers the model input, 280 x 504 or 378 x 504 pixels (height x width), and cuts out the center. It then normalizes the image with the ImageNet mean and standard deviation and runs the model on the MLA.
- The model returns two maps the size of its input: `depth`, and `depth_conf`, its confidence in each depth value.
- The application saves three panels side by side: the part of the image the model saw, the depth in the Inferno colormap with nearer points brighter, and the confidence in gray with higher confidence brighter.

![depth-estimator graph topology](../../../portal/assets/examples/depth-estimation/depth-estimator/topology.svg)

## Preview

![Depth estimator preview](../../../portal/assets/examples/depth-estimation/depth-estimator/image.png)

## Prerequisites

- `sima-cli` ([documentation](https://developer.sima.ai/software/tools/sima-cli/)) on the Modalix DevKit, or in a Neat SDK container paired with it.

## Install Apps

Install on the Modalix DevKit, or under `/workspace` in a Neat SDK container paired with it. Only the example itself must run on the DevKit. `sima-cli neat install apps` also offers to install the compatible Neat Library and Insight, and skips them when they are up to date. To keep the Neat Library and Insight you have without being asked, run the install as `NEAT_APPS_SKIP_DEPENDENCIES=1 sima-cli neat install apps`. See [Install Apps](https://github.com/sima-neat/apps/blob/main/README.md#install-apps).

Install the latest Neat Apps runtime and enter the installed bundle:

```bash
sima-cli neat install apps
cd prebuilt-apps
APP_DIR=examples/depth-estimation/depth-estimator
```

Run the remaining commands from `prebuilt-apps/`.

## Prepare the Model

| Model | Variant | Input (height x width) | Role | Source |
| --- | --- | --- | --- | --- |
| `depth_anything_3_small_1view_280x504` | `w8a16` | 280 x 504 | Default | Model browser |
| `depth_anything_3_small_1view_378x504` | `w8a16` | 378 x 504 | Alternative | Model browser |

Download the packages from the model browser with `sima-cli` 2.1.20 or newer
and extract each one in place:

```bash
for id in depth_anything_3_small_1view_280x504 depth_anything_3_small_1view_378x504; do
  sima-cli models download --id "$id" --variant w8a16
  unzip -o "models/$id/w8a16/${id}_w8a16_default.zip" -d "models/$id/w8a16"
done
```

Each package is then `models/<id>/w8a16/<id>_w8a16_mpk.tar.gz`. The shipped
config names the 280 x 504 package. Neat cannot load the ZIP itself.

## Configure

Open `${APP_DIR}/src/common/config.yaml`. It reads the 280 x 504 package from `models/`. Set:

- `model.path`: the package, relative to the config file. For the 378 x 504 package, write `378x504` for `280x504` in both places of the path. The 378 x 504 input keeps more of the height of a 4:3 image, and the 280 x 504 input suits 16:9 images.
- `input.source`: the folder of images. The application processes every `.jpg`, `.jpeg`, `.png`, and `.bmp` file directly inside it, in file-name order, and does not search subfolders. Each image may be up to 1920 x 1080 pixels. The packaged `assets/datasets/coco` folder holds 21 images.
- `output.dir`: the folder for the depth PNGs. Keep it apart from `input.source`.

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

At startup, both languages print `[WARN] Model preprocess planner produced N
advisory messages`. Among them are Core's notes that it took the resize size
from the model, which is expected. The application then prints one line per
image and a final count:

```text
[1/21] 000000081061.jpg -> 000000081061.png
...
Done: 21 images -> sandbox/depth-estimator
```

`output.dir` then holds one PNG per input image, 21 for the packaged
`assets/datasets/coco` folder. Each is three panels side by side, each the size
of the model input: 1512 x 280 pixels with the 280 x 504 package, 1512 x 378 with
the 378 x 504 package. The panels are the center of the image that the model
saw, its depth with nearer points brighter, and the model's confidence with
higher confidence brighter. Both maps are scaled within each image, so a
brightness is comparable only within one image. Both implementations print the
same lines and write the same files.

## Troubleshooting

- `no .jpg, .jpeg, .png, or .bmp files in <folder>`: point `input.source` at a folder that holds images directly, not in subfolders.
- An error that contains `input width <w> exceeds configured capacity 1920`, or the same for the height and 1080: the image is larger than Neat accepts by default. Shrink it, or set `options.preprocess.input_max_width` and `input_max_height` in `model_options()` to your largest image.
- `expected depth and depth_conf outputs, got <n> tensors`: `model.path` names another model. Point it at a Depth Anything 3 Small package.
- If the model fails to load, check that `model.path` points to the extracted `_mpk.tar.gz` file, not the ZIP. A relative path starts at the config file.

## Source Files

- C++ reference source: `src/cpp/main.cpp`, with `src/cpp/utils/visualize.h` for the saved panels
- Python source: `src/python/main.py`, with the same helper in `src/python/utils/visualize.py`
- Shared config: `src/common/config.yaml`
- Helpers the examples share: `support/python/sima_examples/` at the root of the installed bundle, which `main.py` finds in a folder above itself, and their C++ reference source in `support/cpp/sima_examples/`

The packaged C++ source is an implementation reference. Run the executable under `src/cpp/pre-built/`; the installed bundle does not include CMake files.

## Development From Source

To modify, compile, or test this example, use the [Apps contributor workflow](https://github.com/sima-neat/apps/blob/main/CONTRIBUTING.md).
