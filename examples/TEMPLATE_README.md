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

<The graph topology image, drawn with agents/skills/apps-draw-topology-image. Then one line per part or link the reader should notice, such as a link that drops frames.>

## Preview

Add an application-specific image under `portal/assets/examples/<category>/<example>/`.

```md
![Demo screenshot](../../../portal/assets/examples/<category>/<example>/image.png)
```

## Prerequisites

- `sima-cli` ([documentation](https://developer.sima.ai/software/tools/sima-cli/)) on the Modalix DevKit, or in a Neat SDK container paired with it.
- <Example-specific input, service, or hardware requirements.>

## Install Apps

Install on the Modalix DevKit, or under `/workspace` in a Neat SDK container paired with it. Only the example itself must run on the DevKit. `sima-cli neat install apps` also offers to install the compatible Neat Library and Insight, and skips them when they are up to date. To keep the Neat Library and Insight you have without being asked, run the install as `NEAT_APPS_SKIP_DEPENDENCIES=1 sima-cli neat install apps`. See [Install Apps](https://github.com/sima-neat/apps/blob/main/README.md#install-apps).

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

## Prepare Insight

Keep this section only when the example reads a stream or sends its output to Insight.

[Insight](https://developer.sima.ai/software/tools/insight/) hosts the input stream and shows the video and metadata. In the Insight Web UI, install `<source_id>/<profile>/<profile>_<codec>.mp4` from the catalog, start it at `<fps>` FPS, and copy its RTSP URL into `input.source`. Use a host and port that the DevKit can reach, not `localhost`.

Name the catalog video by its `path` in Insight's `/api/media-catalog`, such as `parking_garage_cars/1080p30/1080p30_h264.mp4`. When no catalog video fits, say so, and say what video to use.

## Configure

Open `${APP_DIR}/src/common/config.yaml`. Name only the values users must change, such as the model path, input, output, stream URLs, or Insight host. For an example that reads images, name the packaged folder under `assets/datasets/` that `input.source` holds.

Do not copy the packaged configuration into the README. Keep a focused snippet only when the workflow creates an override or generated configuration that the package does not already provide.

## Run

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

Show the lines the run prints, copied from a real run:

```text
<startup line>
<result line>
<last line, such as the number of frames or images processed>
```

For files, name the output folder and the file name pattern, such as one `<image>_<model>.png` in `output.dir` per input image. For Insight, say what each channel shows.

## Output Metadata

Keep this section only when the example sends metadata that a reader parses. Write the schema in `OUTPUT_METADATA.md` next to this README. The bundle does not ship that file, so link it by its GitHub URL:

[Output Metadata](https://github.com/sima-neat/apps/blob/main/examples/<category>/<example>/OUTPUT_METADATA.md)

## API

Keep this section only when the example serves an API. Write the routes in `API.md` next to this README, and link it the same way:

[API](https://github.com/sima-neat/apps/blob/main/examples/<category>/<example>/API.md)

## Troubleshooting

- Confirm `model.path` points to a readable model package.
- Confirm input paths exist and output directories are writable.

## Source Files

- C++ reference source: `src/cpp/main.cpp`
- Python source: `src/python/main.py`
- Shared runtime files: `src/common/`

The packaged C++ source is an implementation reference. Run the executable under `src/cpp/pre-built/`; the installed bundle does not include CMake files.

## Development From Source

To modify, compile, or test this example, use the [Apps contributor workflow](https://github.com/sima-neat/apps/blob/main/CONTRIBUTING.md).
