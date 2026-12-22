# PCB Defect Detector

## Metadata

| Field | Value |
| --- | --- |
| Category | object-detection |
| Difficulty | Beginner |
| Tags | object-detection, yolo26, pcb, defect-detection, industrial-inspection |
| Languages | C++, Python |
| Status | stable |
| Binary Name | pcb-defect-detector |
| Model | yolo26n_plc |

## Concept

Finds defects on printed circuit boards in a folder of images with a custom-trained YOLO26n model, and saves copies annotated with the defect boxes and labels.

![pcb-defect-detector graph topology](../../../portal/assets/examples/object-detection/pcb-defect-detector/topology.svg)

The application reads the image files one at a time and sends each image to the YOLO26n `Model` with `runner.run`, which waits for its result. `model.build()` builds the run once, from a black image of `inference.input_max_width` by `inference.input_max_height` pixels, and every image goes through that run. The application draws each defect in its class's color with its label and score, and saves the copy in `output.dir`.

The application sets `preprocess.kind = Image` with `PreprocessColorFormat::BGR`, `NormalizePreset::COCO_YOLO`, and `input_max_width` and `input_max_height` from the config. Images of any size up to that size can then share one folder, and the application sends each image as OpenCV reads it, with no resizing of its own. It also sets `BoxDecodeType::YoloV26`, so the `Model` returns the boxes in each image's pixels, and the application only draws them.

## Preview

![PCB defect detection result](../../../portal/assets/examples/object-detection/pcb-defect-detector/image.jpg)

## Prerequisites

- `sima-cli` ([documentation](https://developer.sima.ai/software/tools/sima-cli/)) on the Modalix DevKit, or in a Neat SDK container paired with it.
- Network access to `docs.sima.ai` to download the model package.

## Install Apps

Install on the Modalix DevKit, or under `/workspace` in a Neat SDK container paired with it. Only the example itself must run on the DevKit. `sima-cli neat install apps` also offers to install the compatible Neat Library and Insight, and skips them when they are up to date. To keep the Neat Library and Insight you have without being asked, run the install as `NEAT_APPS_SKIP_DEPENDENCIES=1 sima-cli neat install apps`. Use it only when the installed Neat Library already matches the bundle. See [Install Apps](https://github.com/sima-neat/apps/blob/main/README.md#install-apps).

Install the latest Neat Apps runtime and enter the installed bundle:

```bash
sima-cli neat install apps
cd prebuilt-apps
APP_DIR=examples/object-detection/pcb-defect-detector
```

Run the remaining commands from `prebuilt-apps/`.

## Prepare the Model

The model package comes from the Model Zoo release below, which can differ from the installed platform version. Model Zoo downloads need your SiMa Developer Portal login. Run `sima-cli login` once, or follow the device-login prompt that the first download prints.

| Model file | Role |
| --- | --- |
| `yolo26n_plc_mpk.tar.gz` | Default |

```bash
export MODELZOO_VERSION="3.0.0"
mkdir -p models
cd models
sima-cli download "https://docs.sima.ai/pkg_downloads/SDK${MODELZOO_VERSION}/models/modalix/yolo26n_plc_mpk.tar.gz"
cd ..
```

The shipped `model.path` already names that file, `models/yolo26n_plc_mpk.tar.gz` under `prebuilt-apps/`. A relative `model.path` starts at the config file.

The package is a BF16 build of a YOLO26n model trained on a PCB defect dataset. BF16 is a 16-bit floating-point format. The [PCB defects detection](https://platform.ultralytics.com/muhammadrizwanmunawar/datasets/pcb-defects-detection) page on the Ultralytics platform describes the dataset and the source model.

The model finds six defect classes. `model.labels` holds `support/labels/pcb6.txt`, which names them in the model's class order: `missing_hole`, `mouse_bite`, `open_circuit`, `short`, `spur`, and `spurious_copper`. If `model.labels` names a file with a different number of classes than the model, the model fails to load.

## Configure

Open `${APP_DIR}/src/common/config.yaml`. The C++ and the Python application print each error with the prefix `[ERR] `, which the messages below leave out. Set:

- `input.source` holds `assets/datasets/pcb`, a folder of five sample boards, each named after the defect it shows. Set it to your own folder to inspect your own boards. The application reads every `.jpg`, `.jpeg`, `.png`, and `.bmp` file directly inside the folder, in any letter case, in file-name order, and skips subfolders. A relative `input.source` starts at the working directory, `prebuilt-apps/`, not at the config file.
- If the run prints `no .jpg, .jpeg, .png, or .bmp files in <folder>`, move the images directly into the folder that `input.source` names, not into its subfolders.
- If the run prints `<image>: not a readable image`, the file has an image extension but OpenCV cannot decode it. Replace or remove the file. The run goes on with the next image and exits with 1.
- `inference.input_max_width` and `inference.input_max_height` set the largest image the model accepts. Raise both for larger scans.
- If the run prints `<image>: <width>x<height> is larger than inference.input_max_width x inference.input_max_height (<max width>x<max height>)`, raise both keys to at least that image's size. The run goes on with the next image and exits with 1.
- `output.dir` holds `sandbox/pcb-defect-detector`, the folder for the annotated images. A relative `output.dir` starts at the working directory. Keep it apart from `input.source`, because the next run would read the annotated images as input.
- If the run prints `<output path>: could not be written`, check that `output.dir` is writable. The run goes on with the next image and exits with 1.
- If a board shows no box on a defect you expect, lower `inference.min_score`. Keep it below 1, because the build fails at 1.0.
- If a board shows boxes on defects that are not there, raise `inference.min_score`.
- If boxes overlap heavily on one defect, lower `inference.nms_iou`.

## Run

### C++

```bash
./${APP_DIR}/src/cpp/pre-built/pcb-defect-detector \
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

`output.dir` holds one `<image>_pcb.<extension>` per image in `input.source`, five files for `assets/datasets/pcb`, each with its defect boxes, labels, and scores drawn and with the extension of its source image. The run prints `[<index>/<total>] <image file> -> <output file> (<count> defects) {<class>: <count>, ...}` for each image. It ends with `Done: <saved>/<total> images in <seconds> s | images_with_defects=<count> total_defects=<count> failed=0` and `Per-class totals: {<class>: <count>, ...}`.
