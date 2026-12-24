# YOLO26 Tiny-Drone Tracker

## Metadata

| Field | Value |
| --- | --- |
| Category | tracking |
| Difficulty | Advanced |
| Tags | object-detection, yolo26, rtsp, insight, tiny-drone, tracking |
| Languages | C++, Python |
| Status | stable |
| Binary Name | yolo26-tiny-drone-tracker |
| Model | yolo26n-p2-tiny-drone-int8-qat |

## Concept

Tracks tiny drones in up to four RTSP streams with one shared YOLO26 model, and sends each stream's video and drone tracks to Insight.

![yolo26-tiny-drone-tracker graph topology](../../../portal/assets/examples/tracking/yolo26-tiny-drone-tracker/topology.svg)

The application pulls each frame's box tensor from the `detections` output and turns it into boxes. The stream's tracker gives every drone an ID that lasts across frames, and track IDs count from 1 in each stream. A tiny box rarely overlaps its last position, so the tracker matches each box to the position that the track's motion predicts. A track appears in Insight once `tracking.min_confirmed_hits` detections matched it. A drone gets a new ID when no detection matched it for more than `tracking.max_missing_frames` frames, and frames that the model skipped count too. `MetadataSender` sends each stream's tracks with the frame's timestamp, so Insight draws them on the frame they came from.

For each stream, the application connects one `RtspEncodedInput` to both `SimaDecode` and `VideoSender` with `Graph::connect()`, and sets `VideoSenderOptions::Passthrough`. Each stream then needs one RTSP connection, and the DevKit encodes no video for Insight. The link from each `SimaDecode` to the shared `Model` uses `GraphLinkPolicy::RealtimeLatestByStream`. A stream that the model falls behind on then drops frames instead of slowing the other streams.

## Preview

![YOLO26 tiny-drone tracker preview](../../../portal/assets/examples/tracking/yolo26-tiny-drone-tracker/image.png)

## Prerequisites

- `sima-cli` ([documentation](https://developer.sima.ai/software/tools/sima-cli/)) on the Modalix DevKit, or in a Neat SDK container paired with it.
- An H.264 or H.265 video that shows small drones in the sky, for Insight to stream.
- [Insight](https://developer.sima.ai/software/tools/insight/) running on a host the DevKit can reach. It streams the input videos and shows the output. `Configure` names its host and ports.
- For H.265, the computer that shows Insight needs hardware HEVC decoding.

## Install Apps

Install on the Modalix DevKit, or under `/workspace` in a Neat SDK container paired with it. Only the example itself must run on the DevKit. `sima-cli neat install apps` also offers to install the compatible Neat Library and Insight, and skips them when they are up to date. To keep the Neat Library and Insight you have without being asked, run the install as `NEAT_APPS_SKIP_DEPENDENCIES=1 sima-cli neat install apps`. Use it only when the installed Neat Library already matches the bundle. See [Install Apps](https://github.com/sima-neat/apps/blob/main/README.md#install-apps).

Install the latest Neat Apps runtime and enter the installed bundle:

```bash
sima-cli neat install apps
cd prebuilt-apps
APP_DIR=examples/tracking/yolo26-tiny-drone-tracker
```

Run the remaining commands from `prebuilt-apps/`.

## Prepare the Model

The drone detector's package comes from the Model Zoo release below, which can differ from the installed platform version. Model Zoo downloads need your SiMa Developer Portal login. Run `sima-cli login` once, or follow the device-login prompt that the first download prints.

| Model file | Role |
| --- | --- |
| `yolo26n_p2_tiny_drone_int8_qat_b1_mpk.tar.gz` | Default |

```bash
export MODELZOO_VERSION="3.0.0"
mkdir -p models
cd models
sima-cli download "https://docs.sima.ai/pkg_downloads/SDK${MODELZOO_VERSION}/models/modalix/yolo26n_p2_tiny_drone_int8_qat_b1_mpk.tar.gz"
cd ..
```

The command stores the package as `models/yolo26n_p2_tiny_drone_int8_qat_b1_mpk.tar.gz`. The shipped `model.path`, `../../../../../models/yolo26n_p2_tiny_drone_int8_qat_b1_mpk.tar.gz`, names this file, so the default model needs no edit. A relative `model.path` starts at the folder of the config file.

If the model fails to load, check that `model.path` names the downloaded `_mpk.tar.gz` file.

## Prepare the Input

[Insight](https://developer.sima.ai/software/tools/insight/) hosts the input streams and shows the video and tracks. The Insight catalog has no video that shows drones. Use an H.264 or H.265 video of your own that shows small drones in the sky. In the Insight Web UI, open Media Sources and upload the video, or bring it in with Insight's YouTube import. Under Streaming Sources, start the video in one source slot per stream, one to four slots, and copy each slot's RTSP URL into `input.source`. Every stream can play the same video. When Insight runs on another machine, use a host and port that the DevKit can reach, not `localhost`.

Every stream needs the same frame size and codec, because the streams share one model and one `input.codec`. For streams of different sizes, run one application per size.

The C++ and the Python application print each error with the prefix `[ERR] `, which the messages below leave out.

- If the run prints `failed to probe RTSP frame size: <url>; set input.width and input.height` or `failed to probe RTSP frame rate: <url>; set input.fps`, check the URL from the DevKit. If the stream plays but does not report that value, set the keys that the message names.
- If the run stops with `detections output closed unexpectedly`, a stream ended or dropped. The message names the cause after it when the run reports one. Check that each source slot still plays and that the DevKit reaches its URL, then run again.

## Configure

Open `${APP_DIR}/src/common/config.yaml` and set:

- `input.source` holds two placeholders, `<rtsp-url-1>` and `<rtsp-url-2>`. Set one to four RTSP URLs, one per line, from `Prepare the Input`, and delete each line you do not use.
- `input.codec` holds `h264`. Set it to `h265` for H.265 streams. Every stream uses this codec.
- `input.width`, `input.height`, and `input.fps` hold 0, which reads each value from the stream. `tracking.max_missing_frames` counts frames at `input.fps`, or at the probed rate when `input.fps` is 0. If you set `input.fps`, set the stream's real rate, because a wrong rate changes how fast tracks age.
- `output.insight.host` holds `<insight-host-ip>`. Set it to the address of the Insight host as the DevKit reaches it.
- `output.insight.video_port_base` holds `9000`, and `output.insight.metadata_port_base` holds `9100`. Set them to the video and metadata ports of Insight channel 0, from the `videoUDP` and `metadataUDP` ranges that `neat --json` reports. Stream `i` sends to each port plus `i`, so it shows on channel `i`. To start at another channel, add the channel's number to both ports.
- If a channel shows no video or no tracks, check `output.insight.host` and the stream's two ports against the ports that Insight listens on.
- If the run stops with `metadata send failed: <reason>`, a send failed for a reason other than a full network buffer. Check `output.insight.host` and `output.insight.metadata_port_base`.
- If a stream's last line reads `[stream <i>] <n> metadata messages dropped`, the network buffer was full and those tracking messages did not reach Insight. The run went on without them.
- If Insight shows the video but no tracks, check that the video shows small drones in the sky, because the model detects only drones. If drones are in view, lower `tracking.new_track_threshold` and `tracking.high_score_threshold`, because a track starts only at or above both thresholds.
- If drones get a new ID after they were hidden for a moment, raise `tracking.max_missing_frames`.
- `inference.frames` holds 0, which runs until you press Ctrl-C. Set it to a positive number, such as 200, to stop after each stream tracked that many frames.

## Run

### C++

```bash
./${APP_DIR}/src/cpp/pre-built/yolo26-tiny-drone-tracker \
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

Each stream's Insight channel shows its video with a box, an ID, and a trail on every confirmed drone track. When the run stops, it prints `[stream <i>] processed=<frames> tracks_started=<tracks>` for each stream, and `<frames>` is above 0.
