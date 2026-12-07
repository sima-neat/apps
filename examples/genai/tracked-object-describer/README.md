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

Detects and tracks objects in one MIPI or USB camera stream with YOLO26 and ByteTrack, and sends the video and each track with its VLM description to Insight.

```text
How does a frame move through tracked-object-describer?

╭┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄╮
┆ RUN, input.type mipi                                                              ┆
┆  ┌────────────────────────────────┐                                               ┆
┆  │ CameraInput                    │  NV12 frames,       ┌──────────────────────┐  ┆
┆  │                                │────────────────────►│ VideoSender          │──┼─────┐
┆  └────────────────────────────────┘  encoded            └──────────────────────┘  ┆     │
┆             │ NV12 frames, latest                                                 ┆     │ video
┆             ▼                                                                     ┆     │
┆  ┌────────────────────────────────┐                                               ┆     │
┆  │ Branch "decoded"               │───────────────┐                               ┆     │
┆  └────────────────────────────────┘               │ "frame"                       ┆     │
┆             │ "detector"                          │                               ┆     │
┆             ▼                                     │                               ┆     │
┆  ┌────────────────────────────────┐               │                               ┆     │
┆  │ YOLO26 Model                   │               │                               ┆     │
┆  └────────────────────────────────┘               │                               ┆     │
┆             │ BBOX tensor, "detections"           │                               ┆     │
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
              ├──────────────────────────┐ a new track's crop                             │
              │                          ▼                                                │
              │               ┌────────────────────┐   HTTP    ┌──────────────────────┐   │
              │               │ TrackDescriber     │──────────►│ genai_server.py      │   │
              │               │ (worker thread)    │◄──────────│ (its own process)    │   │
              │               └────────────────────┘  text     └──────────────────────┘   │
              ▼                          │ description per track ID                       │
   ┌────────────────────────────────┐◄───┘                                                ▼
   │ MetadataSender                 │───────────────────────────────────────────────►┌─────────┐
   └────────────────────────────────┘   tracks as JSON, label: description           │ Insight │
                                                                                     └─────────┘

With input.type usb, the camera's own JPEG goes to Insight, and the decoded frames feed
the same Branch, so the model and the host each read them:

 ┌────────────────────────────────┐  camera JPEG        ┌──────────────────────┐
 │ UsbCameraInput                 │────────────────────►│ VideoSender          │
 └────────────────────────────────┘                     └──────────────────────┘
            │ camera JPEG
            ▼
 ┌────────────────────────────────┐
 │ SimaDecode                     │
 └────────────────────────────────┘
            │ NV12, or NV16 from a 4:2:2 camera, to the Branch "decoded"
```

A MIPI camera delivers raw NV12, which the sender encodes for Insight. A USB camera carries MJPEG, which goes to Insight as received while the decoder feeds the rest. Either way a Branch sends the frames two ways, to the model and to the host, and a Combine pairs each frame with the detections found in it, so a track is cropped from the frame it was found in. The application pulls those pairs, and one ByteTrack tracker per configured class gives every object of that class an ID that lasts across frames. Each tracking message carries the frame's timestamp, so Insight draws the tracks on the frame they came from, colors each track by its ID, and draws its trail.

Every confirmed track is described once. The application crops it from its own frame and hands the crop to a worker thread, which asks the GenAI server for a short description of what is visible. The answer is kept against the track ID and follows the label in every later message, so Insight draws `person: dark hoodie with faint logo` on the box. A track is not asked about again while its description is cached. `genai.cache_entries` bounds that cache, so a track whose entry was evicted and that is still in view is described again.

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

The vision-language model runs in `genai_server.py`, a second process started before the application. A GenAI model and a Neat `Model` cannot be built in one process (core#1564), so the two talk over HTTP instead. Detection and generation still share the MLA, so a description costs frame rate while it runs: `genai.max_pending_requests` and `genai.interval_seconds` are what bound that cost.

Set `genai.enabled` to `false` to run detection and tracking alone. The application then needs no GenAI server, and every track keeps its plain label.

## Preview

![Tracked object describer preview](../../../portal/assets/examples/genai/tracked-object-describer/image.png)

The preview is an earlier version of this example on a Modalix DevKit with a USB camera: Insight drawing a box and a label on each detected object, without the track IDs and the VLM descriptions this version adds.

## Prerequisites

- `sima-cli` ([documentation](https://developer.sima.ai/software/tools/sima-cli/)) on the Modalix DevKit, or in a Neat SDK container paired with it.
- A MIPI camera module fitted to the DevKit, or a USB camera attached to it.
- An [Insight](https://developer.sima.ai/software/tools/insight/) host reachable from the target.
- A LLiMa vision-language model on the DevKit, for the descriptions. Not needed with `genai.enabled` set to `false`.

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

The descriptions come from a LLiMa vision-language model served by `genai_server.py`. The default is `Qwen3-VL-4B-Instruct-Autoround-a16w4`, which takes an image and text together.

The DevKit does not ship a Hugging Face client, so install one first:

```bash
pip install huggingface_hub
```

Then download the model onto the DevKit. It is several gigabytes, so put it on the NVMe drive:

```bash
hf download simaai/Qwen3-VL-4B-Instruct-Autoround-a16w4 --local-dir /media/nvme/llima/models/Qwen3-VL-4B-Instruct-Autoround-a16w4
```

On `huggingface_hub` older than 0.34, that command is `huggingface-cli download` with the same arguments.

Point `genai.model_dir` at that directory and `genai.model` at the name the server should serve it under. Any LLiMa model that accepts an image works; a larger one describes better and holds the MLA longer, which costs detection frame rate.

Skip this section entirely by setting `genai.enabled` to `false`.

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
- `genai.enabled`: `false` tracks without descriptions and needs no GenAI server.
- `genai.host`, `genai.port`: where `genai_server.py` listens. The default is `9997`, not `9998`, which GenAI Studio binds.
- `genai.model`, `genai.model_dir`: the name the server serves the model under, and the directory it reads it from.
- `genai.max_tokens`: generated tokens per description, which caps how long it is.
- `genai.max_pending_requests`, `genai.interval_seconds`: how much generation may contend with detection for the MLA.
- `genai.cache_entries`: descriptions kept before the oldest track is forgotten, and separately the failed tracks remembered.
- `genai.system_prompt`, `genai.user_prompt`: what the model is asked. The shipped prompts ask for visible attributes and forbid guessing identity.

Keep `inference.min_score` at or below every class's `low_score_threshold`, or the model drops the weak detections that keep tracks alive.

Raising `genai.max_pending_requests` above 1 costs detection frame rate: detection and generation share the MLA.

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

Then run the application in a second shell:

```bash
python3 ${APP_DIR}/src/python/main.py \
  --config ${APP_DIR}/src/common/config.yaml
```

Stop either with Ctrl-C, or with `SIGTERM`; the application closes the run and reports the descriptions it collected and any dropped metadata messages. With `genai.enabled` set to `false`, run only the second command.

## Expected Result

The startup banner names the camera, the tracked classes and the Insight destination, and the run reports the frames it processed. With `input.type` `usb` the banner also prints `source=` with the camera ID:

```text
type=mipi stream=1920x1080@30 classes=person,car insight=<insight-host-ip> video=9000 metadata=9100 vlm=http://127.0.0.1:9997/v1/chat/completions
frames=<frames>
described=<descriptions>
```

`vlm=` names the server, or reads `off` with `genai.enabled` set to `false`, in which case no `described=` line is printed. `described=` counts the descriptions the server returned, not the descriptions still cached: `genai.cache_entries` bounds the cache, and a track asked about again after its entry was evicted counts again. A run also reports how many requests failed, because the server could not be reached or returned no text, and keeps tracking. A track whose request failed is asked about again after the tracks not yet tried, and is left with its plain label after three failed requests. `genai.cache_entries` bounds how many failed tracks are remembered as well, so one that is forgotten while still in view is asked about again.

The shipped config runs until Ctrl-C, and the `frames=` line prints when you stop it. For a run that ends by itself, set `inference.frames` to a positive number, such as `200`.

Insight shows the camera's video with a box and an ID on every confirmed track, drawn on the frame it came from, and colors each track by its ID. A described track reads `person: dark hoodie with faint logo`, with the description appearing a second or so after the track does.

## Troubleshooting

- `camera input is not forwarding DMA-BUFs`: the MIPI camera stage is copying frames. Check the libcamera package and the camera bridge on the target.
- `input.type must be one of mipi, usb`: the config names another input kind.
- No cameras listed by `cam -l`, or an empty `pyneat.usb_camera_ids()`: no camera is attached, or its driver did not bind.
- Video but no boxes in Insight: check `output.insight.metadata_port_base` against the ports `neat` reports.
- A detected object Insight never draws: only the classes under `tracking` are sent, and a track appears once its class's `min_confirmed_hits` detections matched it.
- An object that changes ID: it was hidden for more than its class's `max_missing_frames`, or it crossed another object of its class while both were hidden. There is no appearance model.
- Verify `model.path` points to the detector package, not the ZIP file.
- Boxes but no descriptions, and `description requests failed` at the end: `genai_server.py` is not running, or `genai.host` and `genai.port` do not match where it listens.
- `genai.model_dir is not a directory`: the LLiMa model was not downloaded to that path.
- A description that never arrives for one track: a crop smaller than eight pixels a side is skipped, and a track dropped by `genai.max_pending_requests` is asked about again on a later frame.
- Detection frame rate falls while descriptions appear: detection and generation share the MLA. Lower `genai.max_pending_requests`, or raise `genai.interval_seconds`.

## Source Files

- Application: `src/python/main.py`
- GenAI server: `src/python/genai_server.py`
- Tracker: `src/python/utils/tracker.py`
- Describer: `src/python/utils/describer.py`
- Frame crop: `src/python/utils/frame_rgb.py`
- Shared runtime files: `src/common/`

## Development From Source

To modify or test this example, use the [Apps contributor workflow](https://github.com/sima-neat/apps/blob/main/CONTRIBUTING.md).
