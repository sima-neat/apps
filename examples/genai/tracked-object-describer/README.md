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

Detects and tracks objects in one MIPI or USB camera stream with YOLO26 and ByteTrack, and sends the video and each track with a vision-language model's description to Insight.

```text
How does a frame move through tracked-object-describer?

╭┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄╮
┆ RUN, input.type mipi                                                              ┆
┆  ┌────────────────────────────────┐                                               ┆
┆  │ CameraInput                    │  NV12 frames,       ┌──────────────────────┐  ┆
┆  │                                │────────────────────►│ VideoSender          │──┼─────┐
┆  └────────────────────────────────┘  every frame        └──────────────────────┘  ┆     │
┆             │ NV12 frames, latest                                                 ┆     │ video
┆             ▼                                                                     ┆     │
┆  ┌────────────────────────────────┐                                               ┆     │
┆  │ Branch "decoded"               │───────────────┐                               ┆     │
┆  └────────────────────────────────┘               │ frames, "frame"               ┆     │
┆             │ frames, "detector"                  │                               ┆     │
┆             ▼                                     │                               ┆     │
┆  ┌────────────────────────────────┐               │                               ┆     │
┆  │ YOLO26 Model                   │               │                               ┆     │
┆  └────────────────────────────────┘               │                               ┆     │
┆             │ BBOX tensor                         │                               ┆     │
┆             ▼                                     │                               ┆     │
┆  ┌────────────────────────────────┐               │                               ┆     │
┆  │ Output "detections"            │               │                               ┆     │
┆  └────────────────────────────────┘               │                               ┆     │
┆             │ BBOX tensor                         │                               ┆     │
┆             ▼                                     ▼                               ┆     │
┆  ┌────────────────────────────────────────────────────────────────┐               ┆     │
┆  │ Combine "tracked" (pairs a frame with its detections)          │               ┆     │
┆  └────────────────────────────────────────────────────────────────┘               ┆     │
╰┄┄┄┄┄┄┄┄┄┄┄┄┄│┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄╯     │
              ▼ pull, decode_bbox_tensor                                                  │
   ┌────────────────────────────────┐                                                     │
   │ MultiClassTracker              │                                                     │
   │ (ByteTracker per class)        │                                                     │
   └────────────────────────────────┘                                                     │
              │ boxes with track IDs                                                      │
              ├──────────────┐ a new track's crop                                         │
              │              ▼                                                            │
              │    ┌──────────────────────┐ crop, prompts ┌───────────────────────┐       │
              │    │ TrackDescriber       │──────────────►│ genai_server.py       │       │
              │    │ (worker thread)      │◄──────────────│ (own process)         │       │
              │    └──────────────────────┘ description   └───────────────────────┘       │
              │              │ description per track ID                                   │
              ▼              ▼                                                            ▼
   ┌────────────────────────────────┐   tracks as JSON,                              ┌─────────┐
   │ MetadataSender                 │───────────────────────────────────────────────►│ Insight │
   └────────────────────────────────┘   label: description                           └─────────┘

With input.type usb, the camera's own JPEG goes to Insight, and the decoded frames feed
the same Branch, so the model and the host each read them:

 ┌────────────────────────────────┐  camera JPEG,       ┌──────────────────────┐
 │ UsbCameraInput                 │────────────────────►│ VideoSender          │
 └────────────────────────────────┘  every frame        └──────────────────────┘
            │ camera JPEG
            ▼
 ┌────────────────────────────────┐
 │ SimaDecode                     │
 └────────────────────────────────┘
            │ NV12, or NV16 from a 4:2:2 camera, to the Branch "decoded"
```

A MIPI camera delivers raw NV12, which the sender encodes for Insight. A USB camera carries MJPEG, which goes to Insight as received, and the decoder's frames go to the Branch. Either way a Branch sends the frames two ways, to the model and to the host, and a Combine pairs each frame with the detections found in it, so a track is cropped from the frame it was found in. The application pulls those pairs, and one ByteTrack tracker per configured class gives every object of that class an ID that lasts across frames. Each tracking message carries the frame's timestamp, so Insight draws the tracks on the frame they came from, colors each track by its ID, and draws its trail.

The application describes every confirmed track once. It hands the track's crop to a worker thread, which asks the GenAI server for a short description of what is visible. The application keeps the answer for the track ID and adds it to the label in every later message, so Insight draws `person: dark hoodie with faint logo` on the box. If a request fails, because the server could not be reached or returned no text, the application asks about that track again after the tracks it has not tried. After three failed requests, the track keeps its plain label. The application keeps the newest 256 descriptions and the newest 256 failed tracks, so it asks again about a track it has forgotten that is still in view.

One ByteTrack tracker runs per class under `tracking`, so a detection matches only a track of
its own class, and a track never changes class. Track IDs count from 1 across the classes. For
each frame, a class's tracker:

1. Predicts each track's box with a constant-velocity Kalman filter, using the class's `position_noise` and `velocity_noise`.
2. Matches detections at or above `high_score_threshold` to tracks by optimal (Hungarian) assignment on the overlap with the predicted box, at least `match_iou_threshold`. Lost tracks take part, so a track survives a short occlusion.
3. Lets detections between `low_score_threshold` and `high_score_threshold` continue only tracks that are still active, at an overlap of at least `low_match_iou_threshold`.
4. Starts a track from an unmatched detection at or above `new_track_threshold`, and publishes it once `min_confirmed_hits` detections matched it.
5. Ends a track that missed more than `max_missing_frames` frames.

The tracker counts the frames it receives, so a lost track ages by the frames it misses. There
is no appearance model: an object hidden longer than `max_missing_frames`, one that crosses
another object of its class while both are hidden, or a scene cut gets a new ID.

The vision-language model runs in `genai_server.py`, a second process started before the application. On Neat Core 0.6.2, a GenAI model and a Neat `Model` cannot be built in one process (core#1564), so the application calls the server over HTTP. Detection and generation still share the MLA, so a description costs frame rate while it runs: `app.max_pending_descriptions` and `app.description_interval_seconds` bound that cost.

## Preview

![Tracked object describer preview](../../../portal/assets/examples/genai/tracked-object-describer/image.png)

The preview is this example on a Modalix DevKit with a USB camera pointed at a screen showing a street: Insight drawing a box on each tracked person and car, labelled with its class, the VLM's description once it arrives, its track ID, and its score.

## Prerequisites

- `sima-cli` ([documentation](https://developer.sima.ai/software/tools/sima-cli/)) on the Modalix DevKit, or in a Neat SDK container paired with it.
- A MIPI camera module fitted to the DevKit, or a USB camera attached to it.
- An [Insight](https://developer.sima.ai/software/tools/insight/) host reachable from the target.
- A LLiMa vision-language model on the DevKit, for the descriptions.

## Install Apps

Install on the Modalix DevKit, or under `/workspace` in a Neat SDK container paired with it. Run the example itself on the DevKit. `sima-cli neat install apps` also offers to install the compatible Neat Library and Insight, and skips them when they are up to date. To keep the Neat Library and Insight you have without being asked, run the install as `NEAT_APPS_SKIP_DEPENDENCIES=1 sima-cli neat install apps`. See [Install Apps](https://github.com/sima-neat/apps/blob/main/README.md#install-apps).

Install the latest Neat Apps runtime and enter the installed bundle:

```bash
sima-cli neat install apps
cd prebuilt-apps
APP_DIR=examples/genai/tracked-object-describer
```

Run the remaining commands from `prebuilt-apps/`.

## Prepare the Model

The [model browser](https://developer.sima.ai/models/) has the YOLO26 detection models in five sizes, from n (nano) to x (extra large). The default detector is `yolo26m` with the `w16a16` variant. Download it and unpack it with `sima-cli` 2.1.20 or newer:

```bash
sima-cli models download --id yolo26m --variant w16a16
```

```bash
unzip -o models/yolo26m/w16a16/yolo26m_w16a16_default.zip -d models/yolo26m/w16a16
```

The download is a ZIP file with the model package and its license. `unzip` puts the model package, `models/yolo26m/w16a16/yolo26m_w16a16_mpk.tar.gz`, next to the ZIP file.

| ID | Variants | Role |
| --- | --- | --- |
| `yolo26m` | `w8a8`, `w8a16`, `w16a16` | Default (`w16a16`) |
| `yolo26n` | `w8a8`, `w8a16`, `w16a16` | Supported |
| `yolo26s` | `w8a8`, `w8a16`, `w16a16` | Supported |
| `yolo26l` | `w8a16`, `w16a16` | Supported |
| `yolo26x` | `w8a8`, `w8a16`, `w16a16` | Supported |

To use another detector, replace `yolo26m` and `w16a16` in both commands and in `model.path`. The variant is the number format the model was compiled with: `w8a8` stores weights and activations as 8-bit integers, `w8a16` keeps 8-bit integer weights and stores activations in BF16, a 16-bit float format, and `w16a16` uses BF16 for both.

Set `model.path` to the unpacked `.tar.gz` package, not to the ZIP file.

## Prepare the VLM

The descriptions come from a LLiMa vision-language model served by `genai_server.py`. The default is `Qwen3-VL-4B-Instruct-Autoround-a16w4`, a vision-language model (VLM), which takes an image and text together.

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

To use another LLiMa model that accepts an image, download it the same way and set `genai.model_dir` and `genai.model`. The example was validated with the default model.

With `app.describe` set to `false`, skip this section.

## Prepare Insight

[Insight](https://developer.sima.ai/software/tools/insight/) renders the video and the tracking metadata. Use the host and UDP port ranges reported by `neat` for the output settings, and a host the target can reach, not `localhost`. The application prints the resolved source and its mode on startup.

## Configure

Open `examples/genai/tracked-object-describer/src/common/config.yaml`.

- `input.type`: `mipi` or `usb`.
- `input.source`: a USB camera ID from `pyneat.usb_camera_ids()`. With `mipi` the key is not read.
- `input.width`, `input.height`, `input.fps`: one of the camera's modes. A camera is opened in the mode the config names, so all three are set. With `usb`, Insight receives the camera's own JPEG over RTP/JPEG, which carries 8 to 2040 pixels per side in steps of 8, so a mode outside that is rejected at startup.
- `model.path`: the unpacked detector package.
- `output.insight.host`, `output.insight.video_port_base`, `output.insight.metadata_port_base`: from `neat`.
- `tracking`: one entry per tracked class, each a label from `model.labels` with its own tracker settings. The shipped config tracks `person` and `car`, and only the classes listed here reach Insight.
- `genai.model_dir`: the directory the model was downloaded to.
- `genai.model`: the name the server serves the model under. Change it with the model.
- `app.describe`: `false` runs detection and tracking alone. The application then needs no GenAI server, and every track keeps its plain label.

Keep `inference.min_score` at or below every class's `low_score_threshold`, or the model drops the weak detections that keep tracks alive.

## Run

```bash
source ~/pyneat/bin/activate
pip install -r ${APP_DIR}/src/python/requirements.txt
```

Start the GenAI server first and leave it running. It loads the model, which takes about a minute, and prints the address it serves:

```bash
python3 ${APP_DIR}/src/python/genai_server.py \
  --config ${APP_DIR}/src/common/config.yaml
```

Then run the application in a second shell. Enter `prebuilt-apps/` there, and set up the shell again first:

```bash
source ~/pyneat/bin/activate
APP_DIR=examples/genai/tracked-object-describer
```

```bash
python3 ${APP_DIR}/src/python/main.py \
  --config ${APP_DIR}/src/common/config.yaml
```

Stop either with Ctrl-C, or with `SIGTERM`. The application closes the run and reports the descriptions it collected and any dropped metadata messages. With `app.describe` set to `false`, run only `main.py`.

## Expected Result

The startup banner names the camera, the tracked classes and the Insight destination, and the run reports the frames it processed. With `input.type` `usb` the banner also prints `source=` with the camera ID:

```text
type=mipi stream=1920x1080@30 classes=person,car insight=<insight-host-ip> video=9000 metadata=9100 genai=http://127.0.0.1:9996/v1/chat/completions
frames=<frames>
described=<descriptions>
```

`genai=` names the server. With `app.describe` set to `false`, it reads `off` and the run prints no `described=` line. `described=` counts the descriptions the server returned. When requests failed, a last line reports how many, as `<count> description requests failed`.

The shipped config runs until Ctrl-C, and the `frames=` line prints when you stop it. For a run that ends by itself, set `inference.frames` to a positive number, such as `200`.

Insight shows the camera's video with a box and an ID on every confirmed track, drawn on the frame it came from, and colors each track by its ID. A described track's label carries its description, which appears about a second after the track does.

## Troubleshooting

- `camera input is not forwarding DMA-BUFs`: the MIPI camera stage is copying frames. Check the libcamera package and the camera bridge on the target.
- `input.type must be one of mipi, usb`: the config names another input kind.
- No cameras listed by `cam -l`, or an empty `pyneat.usb_camera_ids()`: no camera is attached, or its driver did not bind.
- Video but no boxes in Insight: check `output.insight.metadata_port_base` against the ports `neat` reports.
- A detected object Insight never draws: only the classes under `tracking` are sent, and a track appears once its class's `min_confirmed_hits` detections matched it.
- An object that changes ID: it was hidden for more than its class's `max_missing_frames`, or it crossed another object of its class while both were hidden. There is no appearance model.
- Verify `model.path` points to the detector package, not the ZIP file.
- Boxes but no descriptions, and `description requests failed` at the end: `genai_server.py` is not running. It listens on `genai.host` and `genai.port`.
- `GenAIServer failed to listen on <host>:<port>`: another program uses `genai.port`. Stop it, or set `genai.port` to a free port.
- `genai.model_dir is not a directory`: set `genai.model_dir` to the directory the LLiMa model was downloaded to.
- A description that never arrives for one track: a crop smaller than eight pixels a side is skipped, and a track dropped by `app.max_pending_descriptions` is asked about again on a later frame.
- Detection frame rate falls while descriptions appear: raise `app.description_interval_seconds`.

## Source Files

- Application: `src/python/main.py`
- GenAI server: `src/python/genai_server.py`
- Tracker: `src/python/utils/tracker.py`
- Describer: `src/python/utils/describer.py`
- Frame crop: `src/python/utils/frame_rgb.py`
- Shared runtime files: `src/common/`

## Development From Source

To modify or test this example, use the [Apps contributor workflow](https://github.com/sima-neat/apps/blob/main/CONTRIBUTING.md).
