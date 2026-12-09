# Face Detector

## Metadata

| Field | Value |
| --- | --- |
| Category | face-detection |
| Difficulty | Beginner |
| Tags | retinaface, face-detection |
| Languages | C++, Python |
| Status | stable |
| Binary Name | face-detector |
| Model | retinaface_mobilenet25 |

## Concept

Finds faces in a folder of images with RetinaFace, then saves annotated results with confidence scores and five facial landmarks.

- The application reads each image as BGR and sends it with `model.run`, which sends one image and waits for its outputs.
- Neat prepares the image on the DSP as RetinaFace expects. It keeps the channels in BGR order, scales the image to fit 640 x 640 pixels, keeping its aspect ratio, and centers it between gray bars (pixel value 114). It then subtracts RetinaFace's BGR mean (104, 117, 123) from the pixel values, with no scaling to 0–1, and runs the model on the MLA.
- Neat has no decoder for RetinaFace, so the application decodes the model's boxes, scores, and five landmarks per face, removes weak and duplicate faces, and maps the rest back through the letterbox to image pixels.
- The application then writes an annotated copy of each image.

## Preview

![Face detector preview](../../../portal/assets/examples/face-detection/face-detector/image.png)

## Prerequisites

- `sima-cli` ([documentation](https://developer.sima.ai/software/tools/sima-cli/)) on the Modalix DevKit, or in a Neat SDK container paired with it.

## Install Apps

Install on the Modalix DevKit, or under `/workspace` in a Neat SDK container paired with it. Only the example itself must run on the DevKit. `sima-cli neat install apps` also offers to install the compatible Neat Library and Insight, and skips them when they are up to date. To keep the Neat Library and Insight you have without being asked, run the install as `NEAT_APPS_SKIP_DEPENDENCIES=1 sima-cli neat install apps`. See [Install Apps](https://github.com/sima-neat/apps/blob/main/README.md#install-apps).

Install the latest Neat Apps runtime and enter the installed bundle:

```bash
sima-cli neat install apps
cd prebuilt-apps
APP_DIR=examples/face-detection/face-detector
```

Run the remaining commands from `prebuilt-apps/`.

## Prepare the Model

| Model | Role | Source |
| --- | --- | --- |
| `retinaface_mobilenet25_mod_0_mpk.tar.gz` | Default | Direct artifact |

Model packages come from the Model Zoo release below, which can differ from the installed platform version.

```bash
export MODELZOO_VERSION="3.0.0"
mkdir -p models
cd models
sima-cli download "https://docs.sima.ai/pkg_downloads/SDK${MODELZOO_VERSION}/models/modalix/retinaface_mobilenet25_mod_0_mpk.tar.gz"
cd ..
```

The shipped config reads this package from `models/`.

## Configure

Open `${APP_DIR}/src/common/config.yaml`. Set:

- `model.path`: the model package, `../../../../../models/retinaface_mobilenet25_mod_0_mpk.tar.gz` as shipped. A relative path starts at the config file.
- `input.source`: the folder of `.jpg`, `.jpeg`, `.png`, and `.bmp` images, `assets/datasets/coco` as shipped. Each image may be up to 1920 pixels wide and 1080 pixels high, which fits a landscape 1920 x 1080 photo. A portrait 1080 x 1920 photo exceeds the height; see Troubleshooting.
- `output.dir`: the folder for the annotated PNGs, `sandbox/face-detector` as shipped.
- `inference.min_score`: the lowest score a face needs, `0.40` as shipped.

A relative `input.source` or `output.dir` starts at the working directory.

## Run

### C++

```bash
./${APP_DIR}/src/cpp/pre-built/face-detector \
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

The application prints one line per image with the number of faces found and the
file it wrote:

```text
[1/21] 000000081061.jpg: 0 detections -> 000000081061_retinaface.png
[2/21] 000000116439.jpg: 1 detections -> 000000116439_retinaface.png
[3/21] 000000129492.jpg: 2 detections -> 000000129492_retinaface.png
```

`output.dir` (`sandbox/face-detector` as shipped) then holds one annotated PNG
per input image; with the packaged `assets/datasets/coco` folder that is 21
files. The C++ binary is much more verbose per image: alongside each of these it
prints `Model produced N tensor(s)`, a shape line per output tensor, a
`Detections: N` line, and a score and box line per detection. All of that is
normal; Python prints only the one line per image shown above.

Counts vary a lot between images. These are general COCO photographs rather than
a face dataset, and many contain no people, so `0 detections` on a given image is
normal. A run where every image reports `0 detections` is the case worth investigating;
`inference.min_score` is the usual cause. A wrong `model.path` does not
produce this — it stops the run outright, either reporting the missing file or
failing on the tensor count.

## Troubleshooting

- An error that contains `input height 1920 exceeds configured capacity 1080` (a portrait 1080 x 1920 photo) or `input width 4032 exceeds configured capacity 1920` (a 4032 x 3024 phone photo): the image is larger than Neat accepts by default, which is 1920 pixels wide and 1080 high, each checked on its own. Shrink the image, or raise the capacity in `model_options()` to your largest width and height: `options.preprocess.input_max_width` and `options.preprocess.input_max_height` in Python, the same fields of `Model::Options` in C++.
- `image folder does not exist: <folder>`: `input.source` names no folder. A relative path starts at the working directory, so run from `prebuilt-apps/`.
- `no .jpg, .jpeg, .png, or .bmp files in <folder>`: the folder holds no image in these formats. Add one, or set `input.source` to another folder.
- Verify `model.path` if model loading fails. A relative path starts at the config file.
- Lower `inference.min_score` if expected faces are missing.
- Lower `inference.nms_iou` if duplicate boxes remain.
- Confirm `output.dir` can be created.

## Source Files

- C++ reference source: `src/cpp/main.cpp`, with the RetinaFace decode in `src/cpp/utils/retinaface.h`
- Python source: `src/python/main.py`, with the RetinaFace decode in `src/python/utils/retinaface.py`
- Shared config: `src/common/config.yaml`
- Helpers the examples share: `support/python/sima_examples/` at the root of the installed bundle, which `main.py` finds in a folder above itself, and their C++ reference source in `support/cpp/sima_examples/`

The packaged C++ source is an implementation reference. Run the executable under `src/cpp/pre-built/`; the installed bundle does not include CMake files.

## Development From Source

To modify, compile, or test this example, use the [Apps contributor workflow](https://github.com/sima-neat/apps/blob/main/CONTRIBUTING.md).
