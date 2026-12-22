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

![face-detector graph topology](../../../portal/assets/examples/face-detection/face-detector/topology.svg)

The application reads the image files one at a time and sends each image to the RetinaFace `Model` with `model.run()`, which returns the model's 9 output tensors. The application turns the tensors into faces, each with a box, a score, and five landmarks, and drops weak and duplicate faces. It draws each face on a copy of the image and saves the copy as a PNG file in `output.dir`.

The application sets `preprocess.kind = Image` with `PreprocessColorFormat::BGR` as input and output and `ResizeMode::Letterbox`, so it sends each image as OpenCV reads it, at its own size, and does no resizing of its own. It also sets fixed source arithmetic with `rescale_factor = 1`, so the `Model` subtracts RetinaFace's BGR mean from the pixel values, as RetinaFace was trained, and the application does no normalization of its own.

## Preview

![Face detector preview](../../../portal/assets/examples/face-detection/face-detector/image.png)

## Prerequisites

- `sima-cli` ([documentation](https://developer.sima.ai/software/tools/sima-cli/)) on the Modalix DevKit, or in a Neat SDK container paired with it.

## Install Apps

Install on the Modalix DevKit, or under `/workspace` in a Neat SDK container paired with it. Only the example itself must run on the DevKit. `sima-cli neat install apps` also offers to install the compatible Neat Library and Insight, and skips them when they are up to date. To keep the Neat Library and Insight you have without being asked, run the install as `NEAT_APPS_SKIP_DEPENDENCIES=1 sima-cli neat install apps`. Use it only when the installed Neat Library already matches the bundle. See [Install Apps](https://github.com/sima-neat/apps/blob/main/README.md#install-apps).

Install the latest Neat Apps runtime and enter the installed bundle:

```bash
sima-cli neat install apps
cd prebuilt-apps
APP_DIR=examples/face-detection/face-detector
```

Run the remaining commands from `prebuilt-apps/`.

## Prepare the Model

The model package comes from the Model Zoo release below, which can differ from the installed platform version. Model Zoo downloads need your SiMa Developer Portal login. Run `sima-cli login` once, or follow the device-login prompt that the first download prints.

| Model file | Role |
| --- | --- |
| `retinaface_mobilenet25_mod_0_mpk.tar.gz` | Default |

```bash
export MODELZOO_VERSION="3.0.0"
mkdir -p models
cd models
sima-cli download "https://docs.sima.ai/pkg_downloads/SDK${MODELZOO_VERSION}/models/modalix/retinaface_mobilenet25_mod_0_mpk.tar.gz"
cd ..
```

The shipped `model.path`, `../../../../../models/retinaface_mobilenet25_mod_0_mpk.tar.gz`, names this file, so the default model needs no edit. A relative `model.path` starts at the folder of the config file.

- If the run prints `Model file does not exist: <path>` in Python or `Error: model does not exist: <path>` in C++, download the package as above, or set `model.path` to the package you downloaded.
- If the run stops with `Error during inference for <image>: Expected 9 output tensors, got <count>` in Python or `Error: expected exactly 9 tensors for RetinaFace (got <count>)` in C++, `model.path` names another model. Set it to the RetinaFace package.

## Configure

Open `${APP_DIR}/src/common/config.yaml`. Set:

- `input.source` holds `assets/datasets/coco`, a folder of 21 images. Set it to your own folder to use your own images. The application reads every `.jpg`, `.jpeg`, `.png`, and `.bmp` file directly inside the folder, in any letter case, in file-name order, and skips subfolders. A relative `input.source` starts at the working directory, `prebuilt-apps/`, not at the config file.
- If the run prints `no .jpg, .jpeg, .png, or .bmp files in <folder>`, move the images directly into the folder that `input.source` names, not into its subfolders.
- `inference.input_max_width` and `inference.input_max_height` hold `3840` and `2160`, the largest image the model accepts. Each side is checked on its own. Raise both for larger images.
- If the run prints `[ERR] <image>: <width>x<height> is larger than inference.input_max_width x inference.input_max_height (<max-width>x<max-height>)`, raise both keys to at least the image's size, such as 4032 x 4032 for 4032 x 3024 phone photos in either orientation. The run goes on with the next image, writes no PNG file for that image, and exits with code 1.
- `output.dir` holds `sandbox/face-detector`, the folder for the annotated PNG files. A relative `output.dir` starts at the working directory. Keep it apart from `input.source`, because the next run would read the annotated PNG files as input.
- If faces you expect have no box, lower `inference.min_score`.
- If duplicate boxes remain on one face, lower `inference.nms_iou`.
- If an image's detection count equals `inference.max_detections` and faces remain without a box, raise `inference.max_detections`.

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

`output.dir` holds one `<image>_retinaface.png` per image in `input.source`, 21 files for `assets/datasets/coco`, each with the box, the score, and the five landmarks of every face found. The run prints `[<index>/<total>] <image file>: <count> detections -> <image>_retinaface.png` for each image and ends with `Done: <count> images processed`. An image with `0 detections` is normal, because many images in `assets/datasets/coco` are general photographs with no face.
