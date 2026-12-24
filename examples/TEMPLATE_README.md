# <Example Name>

## Metadata

| Field | Value |
| --- | --- |
| Category | <classification / object-detection / tracking / face-detection / segmentation / pose-estimation / depth-estimation / feature-extraction / genai / speech-recognition / multi-model / throughput / docker> |
| Difficulty | <Beginner / Intermediate / Advanced> |
| Tags | <comma-separated tags> |
| Languages | C++, Python |
| Status | stable |
| Binary Name | <binary> |
| Model | <default-model> |

## Concept

<In one or two plain-English sentences, say what the application does and produces. Name the main model or model family when useful. Keep this paragraph under 200 characters because the portal uses it as the card summary.>

![<example> graph topology](../../../portal/assets/examples/<category>/<example>/topology.svg)

<The graph topology image, drawn with agents/skills/apps-draw-topology-image. Below it, explain in a few sentences a Neat API choice the reader can reuse and what it saves. For example: for each camera, `Graph::connect()` connects one RTSP source to two branches. One sends the encoded video directly to Insight through `VideoSender`. The other decodes the video and sends frames to a detector shared across streams. Both branches use one RTSP connection per camera, and an H.264 video is not re-encoded for Insight.>

## Preview

Add an application-specific image under `portal/assets/examples/<category>/<example>/`.

```md
![Demo screenshot](../../../portal/assets/examples/<category>/<example>/image.png)
```

## Prerequisites

- `sima-cli` ([documentation](https://developer.sima.ai/software/tools/sima-cli/)) on the Modalix DevKit, or in a Neat SDK container paired with it.
- <Example-specific input, service, or hardware requirements.>
- <When the example sends its output to Insight and takes its input elsewhere: [Insight](https://developer.sima.ai/software/tools/insight/) running on a host the DevKit can reach. `Configure` names its host and ports.>

## Install Apps

Install on the Modalix DevKit, or under `/workspace` in a Neat SDK container paired with it. Only the example itself must run on the DevKit. `sima-cli neat install apps` also offers to install the compatible Neat Library and Insight, and skips them when they are up to date. To keep the Neat Library and Insight you have without being asked, run the install as `NEAT_APPS_SKIP_DEPENDENCIES=1 sima-cli neat install apps`. Use it only when the installed Neat Library already matches the bundle. See [Install Apps](https://github.com/sima-neat/apps/blob/main/README.md#install-apps).

Install the latest Neat Apps runtime and enter the installed bundle:

```bash
sima-cli neat install apps
cd prebuilt-apps
APP_DIR=examples/<category>/<example>
```

Run the remaining commands from `prebuilt-apps/`.

## Prepare the Model

Use this form when the model is in the [model browser](https://developer.sima.ai/models/). List only the variants the browser offers for each model.

The default model is `<model-id>` with the `<variant>` variant. Download it and unpack it with `sima-cli` 2.1.20 or newer:

```bash
sima-cli models download --id <model-id> --variant <variant>
unzip -o models/<model-id>/<variant>/<model-id>_<variant>_default.zip -d models/<model-id>/<variant>
```

The download is a ZIP file with the model package and its license. `unzip` puts the model package, `models/<model-id>/<variant>/<model-id>_<variant>_mpk.tar.gz`, next to the ZIP file. Set `model.path` in the example config to that `.tar.gz` file, not to the ZIP file.

| ID | Variants | Role |
| --- | --- | --- |
| `<model-id>` | `<variant>`, `<other-variant>` | Default (`<variant>`) |
| `<supported-model-id>` | `<variant>` | Supported |

Use this form only when the model is not in the model browser. Model packages then come from the Model Zoo release below, which can differ from the installed platform version. Replace `<model-file>` with a file from the table.

| Model file | Role |
| --- | --- |
| `<default-model>` | Default |
| `<supported-model>` | Supported |

```bash
export MODELZOO_VERSION="3.0.0"
mkdir -p models
cd models
sima-cli download "https://docs.sima.ai/pkg_downloads/SDK${MODELZOO_VERSION}/models/modalix/<model-file>"
cd ..
```

Set `model.path` in the example config to the downloaded package.

## Prepare the Input

Keep this section only when the run reads an input that must be prepared first, such as an RTSP stream from the Insight catalog. For an RTSP stream, use this form.

[Insight](https://developer.sima.ai/software/tools/insight/) hosts the input stream and shows the video and metadata. In the Insight Web UI, install `catalog/<source_id>/<source_id>_<profile>_<fps>fps_<codec>.mp4` from the catalog, start it at `<fps>` FPS, and copy its RTSP URL into `input.source`. When Insight runs on another machine, use a host and port that the DevKit can reach, not `localhost`.

Name the catalog video by the file name that Insight saves it under, such as `catalog/parking_garage_cars/parking_garage_cars_1080p30_30fps_h264.mp4`. When the streams need different videos, list one file name per stream, in `input.source` order. When no catalog video fits, write "No catalog video fits", and say what video to use. When no catalog name is confirmed, write "No catalog video is confirmed", and say what the video needs, such as its codec, frame size, and rate.

## Configure

Open `${APP_DIR}/src/common/config.yaml`. Name only the values users must change, such as the input, output, or stream URLs. For an example that sends to Insight, also name its host and ports, even when the shipped value works. For an example that reads images, name the packaged folder under `assets/datasets/` that `input.source` holds.

Do not copy the packaged configuration into the README. Keep a focused snippet only when the workflow creates an override or generated configuration that the package does not already provide.

When a common mistake stops the run at a step, write the condition and its fix in that step, such as here for a key that is easy to set wrong. The README has no separate troubleshooting section.

## Run

Keep a subsection only for a language the example ships. For a Python-only example, delete the C++ subsection and write no compile step.

### C++

```bash
./${APP_DIR}/src/cpp/pre-built/<binary> \
  --config ${APP_DIR}/src/common/config.yaml
```

### Python

Keep `pip install` here only when no earlier section ran it. When a `Prepare` section runs a Python command that needs the example's dependencies, such as a calibration, run `pip install -r ${APP_DIR}/src/python/requirements.txt` once there, before that command, and keep only `source` and `python3` here.

```bash
source ~/pyneat/bin/activate
pip install -r ${APP_DIR}/src/python/requirements.txt
python3 ${APP_DIR}/src/python/main.py \
  --config ${APP_DIR}/src/common/config.yaml
```

## Expected Result

<In one to three sentences, say what success looks like. For Insight, say what appears on each channel, such as the video with detection boxes. For files, name the output folder and the file name pattern, such as one `<image>_<model>.png` in `output.dir` per input image. For an example that prints its result, such as a transcript, say what each result line holds. Show no startup log.>

## Performance

Keep this section only when measured figures help the customer choose, such as between model variants or stream counts. Delete it otherwise. Name the DevKit, the Core release, the language, the input and its rate, the run length, and each setting that differs from the packaged config. Then give one table of the figures from a DevKit run.
