# Single-Stream Object Detector

## Metadata

| Field | Value |
| --- | --- |
| Category | object-detection |
| Difficulty | Intermediate |
| Tags | object-detection, yolo26, rtsp, insight |
| Languages | C++, Python |
| Status | stable |
| Binary Name | single-stream-object-detector |
| Model | yolo26m (w16a16) |

## Concept

Detects objects in one RTSP, HTTP MJPEG, or USB camera stream with YOLO26 and sends synchronized video and detection metadata to Insight.

![single-stream-object-detector graph topology (RTSP)](../../../portal/assets/examples/object-detection/single-stream-object-detector/topology.svg)

![single-stream-object-detector graph topology (HTTP MJPEG)](../../../portal/assets/examples/object-detection/single-stream-object-detector/topology-http.svg)

![single-stream-object-detector graph topology (USB MJPEG)](../../../portal/assets/examples/object-detection/single-stream-object-detector/topology-usb-mjpeg.svg)

![single-stream-object-detector graph topology (USB YUYV)](../../../portal/assets/examples/object-detection/single-stream-object-detector/topology-usb-yuyv.svg)

For every input, the `Model` runs YOLO26 on each frame, and the application turns the box tensor into boxes. `MetadataSender` sends the boxes with the frame's timestamp, so Insight draws them on the frame they came from. `VideoSender` sends the video to Insight beside them.

For RTSP and for a USB camera in MJPEG, the application connects the source to both `SimaDecode` and `VideoSender` with `Graph::connect()`, and sets `VideoSenderOptions::Passthrough`. One RTSP connection or one open camera then feeds both the model and Insight, and the DevKit encodes no video for Insight. `HttpMjpegDecodedInput` decodes an HTTP MJPEG stream, and `VideoSender` encodes its frames as H.264. A USB camera's YUYV frames go to the model's `Preproc` as captured, and `ColorConvert` converts them for `VideoSender`, which encodes them as H.264.

## Preview

![Single-stream object detector preview](../../../portal/assets/examples/object-detection/single-stream-object-detector/image.png)

## Prerequisites

- `sima-cli` ([documentation](https://developer.sima.ai/software/tools/sima-cli/)) on the Modalix DevKit, or in a Neat SDK container paired with it.
- An input: an RTSP stream in H.264, H.265, or MJPEG, or an HTTP or HTTPS MJPEG stream. A USB (UVC) camera with MJPEG or YUYV modes, plugged into the DevKit, works too.
- [Insight](https://developer.sima.ai/software/tools/insight/) running on a host the DevKit can reach. `Configure` names its host and ports.

## Install Apps

Install on the Modalix DevKit, or under `/workspace` in a Neat SDK container paired with it. Only the example itself must run on the DevKit. `sima-cli neat install apps` also offers to install the compatible Neat Library and Insight, and skips them when they are up to date. To keep the Neat Library and Insight you have without being asked, run the install as `NEAT_APPS_SKIP_DEPENDENCIES=1 sima-cli neat install apps`. Use it only when the installed Neat Library already matches the bundle. See [Install Apps](https://github.com/sima-neat/apps/blob/main/README.md#install-apps).

Install the latest Neat Apps runtime and enter the installed bundle:

```bash
sima-cli neat install apps
cd prebuilt-apps
APP_DIR=examples/object-detection/single-stream-object-detector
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

A variant names the number format the model was compiled with. `w8a8` stores the weights and the activations as 8-bit integers. `w8a16` stores the weights as 8-bit integers and the activations in BF16, a 16-bit floating-point format. `w16a16` stores both in BF16. The model browser lists the accuracy and speed of each size and variant.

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

## Prepare the Input

[Insight](https://developer.sima.ai/software/tools/insight/) hosts the input stream and shows the video and metadata. In the Insight Web UI, install `catalog/sj_almaden_street/sj_almaden_street_1080p30_30fps_h264.mp4` from the catalog, start it at 30 FPS, and copy its RTSP URL into `input.source`. When Insight runs on another machine, use a host and port that the DevKit can reach, not `localhost`. For the HTTP MJPEG input, start an MJPEG stream in Insight and copy its HTTP URL into `input.source` instead.

The C++ and the Python application print each error with the prefix `[ERR] `, which the messages below leave out. If the run prints `failed to probe RTSP frame size: <url>; set input.width and input.height` or `failed to probe RTSP frame rate: <url>; set input.fps`, check the URL from the DevKit. If the stream plays but does not report its size or rate, set the keys that the message names, as `Configure` says.

## Configure

Open `${APP_DIR}/src/common/config.yaml`. The shipped `input.type: rtsp` reads one RTSP stream. Set:

- `input.source` holds `rtsp://<rtsp-source-ip>:<port>/<stream-name>`. Set it to the RTSP URL from `Prepare the Input`.
- `input.codec` holds `h264`. Set it to the codec of the stream: `h264`, `h265`, or `mjpeg`.
- `input.width`, `input.height`, and `input.fps` hold `0`, so the application reads each value from the RTSP stream. Set a value only for a stream that does not report it. The application uses a value set here as it is, so it must match the stream.
- `output.insight.host` holds `<insight-host-ip>`. Set it to the address of the Insight host as the DevKit reaches it.
- `output.insight.video_port_base` holds `9000`, and `output.insight.metadata_port_base` holds `9100`. Set them to the video and metadata ports of Insight channel 0, from the `videoUDP` and `metadataUDP` ranges that `neat --json` reports. To show the stream on another channel, add the channel's number to both ports.
- If Insight shows no video and no boxes while the run reports no error, check `output.insight.host` and both ports.
- If the run ends with `<count> metadata messages dropped`, the socket buffer was full and the boxes of that many frames did not reach Insight. The run went on with the next frame.
- If the run prints `config.yaml has unset values:` with a list of keys, set each key in the list.
- `inference.frames` holds `0`, so the run goes on until you stop it with Ctrl+C. Set a positive number of frames for a run that ends by itself.
- If Insight shows the video without boxes on the objects in view, lower `inference.min_score`.
- If duplicate boxes remain on one object, lower `inference.nms_iou`.
- For an HTTP or HTTPS MJPEG stream, set `input.type: http` and `input.source` to its URL, and delete `input.codec` and `input.rtsp`. Set `input.width`, `input.height`, and `input.fps` to the frame size and rate of the stream, because the application reads them only from an RTSP stream. Add an `app:` section with `ssl_strict: true`, or with `ssl_strict: false` only for a server with a self-signed certificate.

To find a USB camera, list the connected camera IDs and each camera's modes on the DevKit:

```bash
source ~/pyneat/bin/activate
python3 -c "import pyneat; print(pyneat.usb_camera_ids())"
v4l2-ctl --list-devices
for dev in /dev/video*; do v4l2-ctl -d "$dev" --list-formats-ext; done
```

- For a USB camera in MJPEG, set `input.type: usb` and `input.source` to the camera's ID, and delete `input.codec` and `input.rtsp`. Add `usb:` under `input:` with `format: mjpeg`, and set `input.width`, `input.height`, and `input.fps` to one of the camera's MJPEG modes. Insight receives the camera's JPEG as RTP/JPEG, which carries each side in multiples of 8 up to 2040 pixels. Choose a mode within that, not a 4K one.
- With `input.codec: mjpeg` for RTSP or `format: mjpeg` for a USB camera, view the video with an Insight version that shows JPEG channels.
- If the run fails at startup with a message that names the camera ID, read the connected IDs or the camera's modes that it lists. Set `input.source` or the mode from that list. If the camera is in use, close the other program that holds it.
- For a USB camera in YUYV, set the keys as for MJPEG, but with `format: yuyv`. Set one of the camera's YUYV modes, with an even width and height. Uncompressed frames need more USB bandwidth than MJPEG, so cameras usually list YUYV at lower resolutions or frame rates.
- If the run prints `has no YUYV capture node`, the camera sends no YUYV. Set `format: mjpeg`.
- If a YUYV run fails when the camera starts streaming, run `dmesg` on the DevKit. If it shows `Failed to submit URB 0 (-28)`, the USB controller cannot reserve the bandwidth the mode needs. Choose a mode with a lower resolution or frame rate, or set `format: mjpeg`.

## Run

### C++

```bash
./${APP_DIR}/src/cpp/pre-built/single-stream-object-detector \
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

Insight shows the video of the stream with a box and a class label on each detected object. The stream appears on the channel that `output.insight.video_port_base` and `output.insight.metadata_port_base` select. When the run stops, it prints `processed=<frames> video_sender=<host>:<port>`, where `<frames>` counts the frames it processed.
