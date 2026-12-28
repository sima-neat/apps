# Single-Stream Thermal Face Detector

## Metadata

| Field | Value |
| --- | --- |
| Category | face-detection |
| Difficulty | Intermediate |
| Tags | face-detection, keypoints, yolov5s-face, thermal, rtsp, insight |
| Languages | C++, Python |
| Status | stable |
| Binary Name | single-stream-thermal-face-detector |
| Model | yolov5s_face_raw_split |

## Concept

Detects faces and five facial landmarks in a live thermal RTSP stream with YOLOv5s-Face, then sends the overlay to Insight.

![single-stream-thermal-face-detector graph topology](../../../portal/assets/examples/face-detection/single-stream-thermal-face-detector/topology.svg)

The `Model` runs YOLOv5s-Face on each decoded frame, and the application turns its raw head tensors into faces. Each face has five landmarks: the left eye, the right eye, the nose tip, and both mouth corners. `MetadataSender` sends them in one `pose-estimation` message per frame with the frame's timestamp, so Insight draws them as dots on the frame they came from. The application sends no face boxes, because Insight shows one metadata type per channel at a time.

The application connects `RtspEncodedInput` to both `SimaDecode` and `VideoSender` with `Graph::connect()`, and sets `VideoSenderOptions::Passthrough`. One RTSP connection then feeds both the model and Insight, and the DevKit encodes no video for Insight.

## Preview

![Thermal face detector reference preview](../../../portal/assets/examples/face-detection/single-stream-thermal-face-detector/image.png)

The preview is a reference visualization. It pairs the thermal stream with its visible-light source and draws face, eye, and mouth boxes. The application sends only the five landmarks of each face, not those boxes.

## Prerequisites

- `sima-cli` ([documentation](https://developer.sima.ai/software/tools/sima-cli/)) on the Modalix DevKit, or in a Neat SDK container paired with it.
- An H.264 video with faces in view, thermal or visible-light, for Insight to stream.
- [Insight](https://developer.sima.ai/software/tools/insight/) running on a host the DevKit can reach. It streams the input video and shows the output. `Configure` names its host and ports.

## Install Apps

Install on the Modalix DevKit, or under `/workspace` in a Neat SDK container paired with it. Only the example itself must run on the DevKit. `sima-cli neat install apps` also offers to install the compatible Neat Library and Insight, and skips them when they are up to date. To keep the Neat Library and Insight you have without being asked, run the install as `NEAT_APPS_SKIP_DEPENDENCIES=1 sima-cli neat install apps`. Use it only when the installed Neat Library already matches the bundle. See [Install Apps](https://github.com/sima-neat/apps/blob/main/README.md#install-apps).

Install the latest Neat Apps runtime and enter the installed bundle:

```bash
sima-cli neat install apps
cd prebuilt-apps
APP_DIR=examples/face-detection/single-stream-thermal-face-detector
```

Run the remaining commands from `prebuilt-apps/`.

## Prepare the Model

The model package comes from the Model Zoo release below, which can differ from the installed platform version. Model Zoo downloads need your SiMa Developer Portal login. Run `sima-cli login` once, or follow the device-login prompt that the first download prints.

| Model file | Role |
| --- | --- |
| `yolov5s_face_raw_split_mpk.tar.gz` | Default |

```bash
export MODELZOO_VERSION="3.0.0"
mkdir -p models
cd models
sima-cli download "https://docs.sima.ai/pkg_downloads/SDK${MODELZOO_VERSION}/models/modalix/yolov5s_face_raw_split_mpk.tar.gz"
cd ..
```

The command stores the package as `models/yolov5s_face_raw_split_mpk.tar.gz`. The shipped `model.path`, `../../../../../models/yolov5s_face_raw_split_mpk.tar.gz`, names this file, so the default model needs no edit. A relative `model.path` starts at the folder of the config file.

If the model fails to load, check that `model.path` names the downloaded `_mpk.tar.gz` file.

## Prepare the Input

[Insight](https://developer.sima.ai/software/tools/insight/) hosts the input stream and shows the video and metadata. In the Insight Web UI, install `catalog/person_gym_workout/person_gym_workout_1080p30_30fps_h264.mp4` from the catalog, start it at 30 FPS, and copy its RTSP URL into `input.source`. It is a visible-light video of one person, because the catalog has no thermal video. To see the model on the images it was trained for, upload an H.264 thermal video of your own with faces in view. When Insight runs on another machine, use a host and port that the DevKit can reach, not `localhost`.

When Insight runs in a Neat SDK container, the RTSP URL that the Web UI shows carries the container's own port, `8554`. Replace its host with the address of the SDK host and its port with the published RTSP port that `neat --json` reports under `exposedPorts`.

The C++ and the Python application print each error with the prefix `[ERR] `, which the messages below leave out.

- If the run prints `failed to probe RTSP frame size: <url>; set input.width and input.height` or `failed to probe RTSP frame rate: <url>; set input.fps`, check the URL from the DevKit, not from the machine that runs Insight. If the stream plays but does not report its size or rate, set the keys that the message names, as `Configure` says.
- If the run stops with `detections output closed unexpectedly`, the stream ended or dropped. The message names the cause after it when the run reports one. Check that the source slot still plays and that the DevKit reaches its URL, then run again.

## Configure

Open `${APP_DIR}/src/common/config.yaml`. Set:

- `input.source` holds `rtsp://<rtsp-source-ip>:<port>/<stream-name>`. Set it to the H.264 RTSP URL from `Prepare the Input`.
- `input.width`, `input.height`, and `input.fps` hold `0`, so the application reads each value from the RTSP stream. Set a value only for a stream that does not report it.
- `output.insight.host` holds `<insight-host-ip>`. Set it to the address of the Insight host as the DevKit reaches it.
- `output.insight.video_port_base` holds `9000`, and `output.insight.metadata_port_base` holds `9100`. Set them to the video and metadata ports of Insight channel 0, from the `videoUDP` and `metadataUDP` ranges that `neat --json` reports. To show the stream on another channel, add the channel's number to both ports.
- If Insight shows no video, check `output.insight.host` and `output.insight.video_port_base`. Insight's `/api/ingest/stats` shows whether the video arrives in `rtp.packets_received` and `media.seen_sps`.
- If Insight shows the video but no landmarks, check `output.insight.host` and `output.insight.metadata_port_base` against the metadata port of the Insight channel. Insight's `/api/ingest/stats` counts the messages it received in `metadata.messages_received`.
- If the run ends with `<count> metadata messages dropped`, the socket buffer was full and the landmarks of that many frames did not reach Insight. The run went on with the next frame.
- `inference.frames` holds `0`, so the run goes on until you stop it with Ctrl-C, `SIGTERM`, or a closed ssh session. Set a positive number of frames, such as `200`, for a run that ends by itself.
- If Insight shows no landmarks on faces in view, lower `inference.min_score`.
- If duplicate landmarks remain on one face, lower `inference.nms_iou`.

## Run

### C++

```bash
./${APP_DIR}/src/cpp/pre-built/single-stream-thermal-face-detector \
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

The Insight channel that `output.insight.video_port_base` and `output.insight.metadata_port_base` select shows the video of the stream with five dots on each face found. When the run stops, it prints `processed=<frames> video_sender=<host>:<port>`, where `<frames>` counts the frames it processed, not the faces it found.
