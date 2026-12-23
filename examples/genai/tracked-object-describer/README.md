# Tracked Object Describer

## Metadata

| Field | Value |
| --- | --- |
| Category | genai |
| Difficulty | Advanced |
| Tags | object-detection, yolo26, mipi, usb, insight, multi-object-tracking, bytetrack, vlm |
| Languages | Python |
| Status | stable |
| Binary Name | tracked-object-describer |
| Model | yolo26m (w16a16) + Qwen3-VL-4B-Instruct-Autoround-a16w4 |

## Concept

Tracks objects from a MIPI or USB camera with YOLO26 and ByteTrack, and shows each track with a vision-language model's description in Insight.

![tracked-object-describer graph topology (MIPI)](../../../portal/assets/examples/genai/tracked-object-describer/topology.svg)

![tracked-object-describer graph topology (USB)](../../../portal/assets/examples/genai/tracked-object-describer/topology-usb.svg)

With a MIPI camera, `VideoSender` encodes the camera's NV12 frames for Insight. With a USB camera, `VideoSender` sends the camera's JPEG frames to Insight as they arrive, and `SimaDecode` decodes them for the model.

A `Branch` sends each frame to the YOLO26 `Model` and to a `Combine`. The `Combine` pairs the frame with the detections found in it by frame ID. The application therefore crops each track from the frame it was found in, without matching frames and results by hand.

One ByteTrack tracker runs per class under `tracking`, so a track never changes class, and track IDs count from 1 across the classes. A track appears in Insight once `min_confirmed_hits` detections matched it. An object gets a new ID when it stays hidden for more than `max_missing_frames` frames. It also gets one when it crosses another object of its class while both are hidden, and after a scene cut.

The application describes every confirmed track once. A worker thread sends the track's crop to the `VisionLanguageModel`, which this process loads beside the detector's `Model`. The application adds the answer to the track's label in every later message. Insight then draws a label such as `person: dark hoodie with faint logo`. After three failed requests, the track keeps its plain label. Detection and generation share the MLA, so `app.max_pending_descriptions` and `app.description_interval_seconds` bound how much generation runs beside detection.

## Preview

![Tracked object describer preview](../../../portal/assets/examples/genai/tracked-object-describer/image.png)

The preview shows this example on a Modalix DevKit with a USB camera pointed at a screen that shows a street. Insight draws a box on each tracked person and car. Its label holds the class, the VLM's description once it arrives, the track ID, and the score.

## Prerequisites

- `sima-cli` ([documentation](https://developer.sima.ai/software/tools/sima-cli/)) on the Modalix DevKit, or in a Neat SDK container paired with it.
- A MIPI camera module fitted to the DevKit, or a USB camera attached to it.
- [Insight](https://developer.sima.ai/software/tools/insight/) running on a host the DevKit can reach. `Configure` names its host and ports.
- Neat Core newer than 0.6.2 on the DevKit ([sima-neat/core#1564](https://github.com/sima-neat/core/issues/1564)).

## Install Apps

Install on the Modalix DevKit, or under `/workspace` in a Neat SDK container paired with it. Only the example itself must run on the DevKit. `sima-cli neat install apps` also offers to install the compatible Neat Library and Insight, and skips them when they are up to date. To keep the Neat Library and Insight you have without being asked, run the install as `NEAT_APPS_SKIP_DEPENDENCIES=1 sima-cli neat install apps`. Use it only when the installed Neat Library already matches the bundle. See [Install Apps](https://github.com/sima-neat/apps/blob/main/README.md#install-apps).

Install the latest Neat Apps runtime and enter the installed bundle:

```bash
sima-cli neat install apps
cd prebuilt-apps
APP_DIR=examples/genai/tracked-object-describer
```

Run the remaining commands from `prebuilt-apps/`.

## Prepare the Model

The [model browser](https://developer.sima.ai/models/) has the YOLO26 detection models in five sizes, from `yolo26n` (nano) to `yolo26x` (extra large). The default model is `yolo26m` with the `w16a16` variant. Download it and unpack it with `sima-cli` 2.1.20 or newer:

```bash
sima-cli models download --id yolo26m --variant w16a16
unzip -o models/yolo26m/w16a16/yolo26m_w16a16_default.zip -d models/yolo26m/w16a16
```

The download is a ZIP file with the model package and its license. `unzip` puts the model package, `models/yolo26m/w16a16/yolo26m_w16a16_mpk.tar.gz`, next to the ZIP file. The shipped `model.path` already names that file.

| ID | Variants | Role |
| --- | --- | --- |
| `yolo26m` | `w8a8`, `w8a16`, `w16a16` | Default (`w16a16`) |
| `yolo26n` | `w8a8`, `w8a16`, `w16a16` | Supported |
| `yolo26s` | `w8a8`, `w8a16`, `w16a16` | Supported |
| `yolo26l` | `w8a16`, `w16a16` | Supported |
| `yolo26x` | `w8a8`, `w8a16`, `w16a16` | Supported |

The variant is the number format the model was compiled with. `w8a8` stores weights and activations as 8-bit integers. `w8a16` keeps 8-bit integer weights and stores activations in BF16, a 16-bit float format. `w16a16` uses BF16 for both.

To use another model, download it in the `w16a16` variant:

```bash
for id in yolo26n yolo26s yolo26l yolo26x; do
  sima-cli models download --id ${id} --variant w16a16
  unzip -o models/${id}/w16a16/${id}_w16a16_default.zip -d models/${id}/w16a16
done
```

Then set `model.path` in `${APP_DIR}/src/common/config.yaml` to the package of the model you use:

- `yolo26n`: `../../../../../models/yolo26n/w16a16/yolo26n_w16a16_mpk.tar.gz`
- `yolo26s`: `../../../../../models/yolo26s/w16a16/yolo26s_w16a16_mpk.tar.gz`
- `yolo26l`: `../../../../../models/yolo26l/w16a16/yolo26l_w16a16_mpk.tar.gz`
- `yolo26x`: `../../../../../models/yolo26x/w16a16/yolo26x_w16a16_mpk.tar.gz`

If the model fails to load, check that `model.path` names the `_mpk.tar.gz` file that `unzip` made, not the ZIP file.

## Prepare the VLM

The descriptions come from a LLiMa vision-language model the application loads beside the detector. The default is `Qwen3-VL-4B-Instruct-Autoround-a16w4`, a vision-language model (VLM), which takes an image and text together.

The DevKit does not ship a Hugging Face client, so install one into the Neat Python environment first:

```bash
source ~/pyneat/bin/activate
pip install huggingface_hub
```

Then download the model onto the DevKit. It is several gigabytes, so choose a directory on a drive with room for it, such as an NVMe drive:

```bash
hf download simaai/Qwen3-VL-4B-Instruct-Autoround-a16w4 --local-dir <llima-model-dir>
```

On `huggingface_hub` older than 0.34, that command is `huggingface-cli download` with the same arguments.

To use another LLiMa model that accepts an image, download it the same way and set `genai.model_dir`. The example was validated with the default model.

With `app.describe` set to `false`, skip this section.

## Configure

Open `${APP_DIR}/src/common/config.yaml`.

The application starts each error message it prints with `[ERR] `. The quotes below leave that prefix out.

- `input.type` holds `mipi`, which reads the MIPI camera and does not read `input.source`. `input.width`, `input.height`, and `input.fps` hold `1920`, `1080`, and `30`. Set them to one of the camera's modes, because the application opens the camera in the mode the config names. `cam -l` on the DevKit lists the MIPI cameras.
- If `cam -l` lists no camera, enable the sensor's device-tree overlay in the DevKit's boot configuration, and check again with `cam -l`.
- If the run fails because the MIPI camera delivered a frame that is not one DMA-BUF, install the platform `libcamera` package. It delivers each frame as one DMA-BUF.
- For a USB camera, set `input.type` to `usb` and `input.source` to the camera's ID, which `python3 -c "import pyneat; print(pyneat.usb_camera_ids())"` prints after `source ~/pyneat/bin/activate`. Set `input.width`, `input.height`, and `input.fps` to one of the camera's MJPEG modes. Insight receives the camera's JPEG over RTP/JPEG, so each side must be 8 to 2040 pixels and a multiple of 8.
- If the USB camera is not connected, is in use, or lacks the mode, the run fails with a message that names the camera ID. Set `input.source` or the mode from the connected IDs or the camera's modes that the message lists.
- `output.insight.host` holds `<insight-host-ip>`. Set it to the address at which the DevKit reaches Insight, not `localhost`.
- `output.insight.video_port_base` holds `9000`, and `output.insight.metadata_port_base` holds `9100`. Set them to the video and metadata ports of Insight channel 0, from the `videoUDP` and `metadataUDP` ranges that `neat --json` reports. To show the stream on another channel, add the channel's number to both ports.
- If Insight shows the video but no boxes, check `output.insight.metadata_port_base` against the metadata port of the Insight channel.
- If the run prints `<count> metadata messages dropped` when it ends, Insight did not receive the boxes of that many frames. The run goes on, and the other frames keep their boxes.
- If the run prints `config.yaml has unset values:` with a list of keys, set each key in the list.
- `tracking` holds one entry per tracked class. Its `class` is a label from `model.labels`. The shipped config tracks `person` and `car`, and only the classes listed here reach Insight. Keep `inference.min_score` at or below every class's `low_score_threshold`, or the model drops the weak detections that keep tracks alive.
- If an object that Insight should draw never appears, add its class under `tracking`, or lower its class's `min_confirmed_hits`.
- If an object gets a new ID after it was hidden for a moment, raise its class's `max_missing_frames`.
- `genai.model_dir` holds `<llima-model-dir>`. Set it to the directory that `Prepare the VLM` downloaded the model to.
- If the run prints `genai.model_dir is not a directory: <path>`, set `genai.model_dir` to the directory the LLiMa model was downloaded to. If the directory lacks `devkit/`, `elf_files/`, or its model config, the VLM fails to load. Download the model again.
- If the run prints `<count> description requests failed; last: <message>` when it ends, the VLM failed on that many crops. `<message>` is the model's own error for the last one. The run goes on, and those tracks keep their plain labels.
- To run detection and tracking alone, set `app.describe` to `false`. The application then loads no VLM, and every track keeps its plain label.
- If the detection frame rate falls while descriptions appear, raise `app.description_interval_seconds`.
- `inference.frames` holds `0`, so the run goes on until you stop it with Ctrl-C or `SIGTERM`. Set a positive number of frames, such as `200`, for a run that ends by itself.

## Run

### Python

```bash
source ~/pyneat/bin/activate
pip install -r ${APP_DIR}/src/python/requirements.txt
python3 ${APP_DIR}/src/python/main.py \
  --config ${APP_DIR}/src/common/config.yaml
```

The application loads the detector and the VLM, which takes about fifteen seconds, before it prints its first line. When you stop it, the application finishes the description in progress and closes the run.

## Expected Result

The Insight channel that `output.insight.video_port_base` and `output.insight.metadata_port_base` select shows the camera's video with a box, a label, and an ID on every confirmed track. About a second after a track appears, its label reads `<class>: <description>`, unless its crop is smaller than 8 pixels a side. When the run ends, it prints `frames=<count>` and, with `app.describe` set to `true`, `described=<count>`.
