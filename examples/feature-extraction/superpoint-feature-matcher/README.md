# SuperPoint Feature Matcher

## Metadata

| Field | Value |
| --- | --- |
| Category | feature-extraction |
| Difficulty | Advanced |
| Tags | superpoint-open, lightglue, feature-matching, rtsp, http, usb-camera, mipi-camera, insight |
| Languages | C++, Python |
| Status | experimental |
| Binary Name | superpoint-feature-matcher |
| Model | superpoint_open (w8a8), lightglue_sima (w8a8) |

## Concept

Matches SuperPoint Open keypoints of a live video to a reference frame with LightGlue (SiMa) and shows both frames in Insight, joined by one line per match.

![superpoint-feature-matcher graph topology (RTSP)](../../../portal/assets/examples/feature-extraction/superpoint-feature-matcher/topology.svg)

![superpoint-feature-matcher graph topology (HTTP MJPEG)](../../../portal/assets/examples/feature-extraction/superpoint-feature-matcher/topology-http.svg)

![superpoint-feature-matcher graph topology (USB)](../../../portal/assets/examples/feature-extraction/superpoint-feature-matcher/topology-usb.svg)

![superpoint-feature-matcher graph topology (MIPI)](../../../portal/assets/examples/feature-extraction/superpoint-feature-matcher/topology-mipi.svg)

For every input, the first frame with 512 keypoints becomes the reference. SuperPoint Open finds the keypoints of each later frame, and LightGlue (SiMa) matches them to the reference. LightGlue (SiMa) takes exactly 512 keypoints per image, so a frame with fewer is shown without match lines and counts as `skipped` in the summary line. SiMa.ai fine-tuned LightGlue (SiMa) for drone images of an airfield, so it may match less accurately on other scenes.

`RtspDecodedInput` receives and decodes an RTSP stream. `HttpMjpegDecodedInput` does the same for an HTTP or HTTPS MJPEG stream. For a USB camera, `UsbCameraInput` captures JPEG frames and `SimaDecode` decodes them. For a MIPI camera, `CameraInput` delivers frames that need no decoding.

The application draws the matches directly on the NV12 frames and pushes the joined frame through `Input` to a `VideoSender` that takes raw frames and encodes them as H.264. This saves a conversion to BGR and back. For SuperPoint Open, the application sets `preprocess.kind = Image` and `ResizeMode::Stretch`, so the `Model` accepts frames of any size up to the stream's resolution and the application needs no resize code. With `BoxDecodeType::SuperPoint` and `SuperPointProfile::MagicLeapDemoV1`, the `Model` returns keypoints and descriptors instead of raw output tensors.

## Preview

![Aerial keypoints matched between a reference frame and a live frame](../../../portal/assets/examples/feature-extraction/superpoint-feature-matcher/image.png)

## Prerequisites

- `sima-cli` 2.1.20 or newer ([documentation](https://developer.sima.ai/software/tools/sima-cli/)) on the Modalix DevKit, or in a Neat SDK container paired with it.
- The Neat Library on the DevKit. `Install Apps` offers to install it.
- An input: an RTSP stream in H.264, H.265, or MJPEG, or an HTTP or HTTPS MJPEG stream. A USB (UVC) camera with MJPEG modes or a MIPI camera, connected to the DevKit, works too.
- [Insight](https://developer.sima.ai/software/tools/insight/) running on a host the DevKit can reach. It shows the output and can stream the RTSP or HTTP input. `Configure` names its host and port.

## Install Apps

Install on the Modalix DevKit, or under `/workspace` in a Neat SDK container paired with it. Only the example itself must run on the DevKit. `sima-cli neat install apps` also offers to install the compatible Neat Library and Insight, and skips them when they are up to date. To keep the Neat Library and Insight you have without being asked, run the install as `NEAT_APPS_SKIP_DEPENDENCIES=1 sima-cli neat install apps`. Use it only when the installed Neat Library already matches the bundle. See [Install Apps](https://github.com/sima-neat/apps/blob/main/README.md#install-apps).

Install the latest Neat Apps runtime and enter the installed bundle:

```bash
sima-cli neat install apps
cd prebuilt-apps
APP_DIR=examples/feature-extraction/superpoint-feature-matcher
```

Run the remaining commands from `prebuilt-apps/`.

## Prepare the Model

The example needs two models from the [model browser](https://developer.sima.ai/models/): `superpoint_open` finds the keypoints, and `lightglue_sima` matches them. The default variant of both is `w8a8`, which stores the weights and the activations as 8-bit integers. Download and unpack both with `sima-cli` 2.1.20 or newer:

```bash
sima-cli models download --id superpoint_open --variant w8a8
unzip -o models/superpoint_open/w8a8/superpoint_open_w8a8_default.zip -d models/superpoint_open/w8a8
sima-cli models download --id lightglue_sima --variant w8a8
unzip -o models/lightglue_sima/w8a8/lightglue_sima_w8a8_default.zip -d models/lightglue_sima/w8a8
```

Each download is a ZIP file with the model package and its license. SuperPoint Open is under the MIT license and LightGlue (SiMa) is under Apache-2.0. `unzip` puts each model package next to its ZIP file.

| ID | Variants | Role |
| --- | --- | --- |
| `superpoint_open` | `w8a8`, `w8a16`, `w16a16` | Default (`w8a8`), keypoints and descriptors |
| `lightglue_sima` | `w8a8`, `w8a8_mixed` | Default (`w8a8`), matcher |

`w8a16` stores the weights as 8-bit integers and the activations in BF16, a 16-bit floating-point format. `w16a16` stores both in BF16. `w8a8_mixed` is `w8a8` with parts of the model in BF16.

The shipped `path` of each `model` entry already names the package that the commands above unpack:

- `superpoint_open`: `../../../../../models/superpoint_open/w8a8/superpoint_open_w8a8_mpk.tar.gz`
- `lightglue_sima`: `../../../../../models/lightglue_sima/w8a8/lightglue_sima_w8a8_mpk.tar.gz`

The C++ and the Python application print each error with the prefix `[ERR] `, which the messages in this README leave out. If the run prints `model[<index>].path does not exist: <path>`, run the download and `unzip` commands of that model again. Index 0 is `superpoint_open` and index 1 is `lightglue_sima`. Check that its `path` names the `_mpk.tar.gz` file, not the ZIP file.

## Prepare the Input

[Insight](https://developer.sima.ai/software/tools/insight/) can host the input stream. No catalog video fits, because LightGlue (SiMa) was tuned for aerial footage of the ground. Use an H.264, H.265, or MJPEG aerial video of a textured scene, up to 1080p, in which the camera moves and part of the first view stays visible. In the Insight Web UI, add the video under **Media Sources**, assign it under **Streaming Sources**, and start it at its own frame rate. Copy its RTSP URL into `input.source`. When Insight runs on another machine, use a host and port that the DevKit can reach, not `localhost`. For the HTTP MJPEG input, start an MJPEG stream and copy its HTTP URL instead. For a USB or MIPI camera, `Configure` says how to find the camera and its modes.

- If the run prints `failed to probe RTSP frame size: <url>; set input.width and input.height` or `failed to probe RTSP frame rate: <url>; set input.fps`, check the URL from the DevKit. If the stream plays but does not report its size or rate, set the keys that the message names.
- If an HTTP run prints `could not read the frame rate of <url>; set input.fps`, check the URL from the DevKit. If the stream plays, set `input.fps` to its rate.
- If the run stops with `no frame arrived from input.source: none for 20000 ms`, check that the stream still plays or that the camera is connected, then run again. When the source closes or fails and reports a cause, Python prints that cause in place of `none for 20000 ms`. C++ prints `frame output closed unexpectedly: <cause>` or `failed to pull frame: <cause>` instead.
- If the run starts but prints nothing and Insight shows no video, no frame with 512 keypoints has arrived yet. Point the camera at a scene with more texture, or use another video.

## Configure

Open `${APP_DIR}/src/common/config.yaml`. The shipped `input.type: rtsp` reads one RTSP stream. Set:

- `input.source` holds `rtsp://<rtsp-source-ip>:<port>/<stream-name>`. Set it to the RTSP URL from `Prepare the Input`.
- `input.codec` holds `h264`. Set it to the codec of the stream: `h264`, `h265`, or `mjpeg`.
- `input.width`, `input.height`, and `input.fps` hold `0`, so the application reads each value from the stream. Set a value only for a stream that does not report it.
- `output.insight.host` holds `<insight-host-ip>`. Set it to the address of the Insight host as the DevKit reaches it.
- `output.insight.video_port_base` holds `9000`. Set it to the video port of Insight channel 0, the start of the `videoUDP` range that `neat --json` reports. To show the video on another channel, add the channel's number to the port.
- If the run prints a line that starts with `source=` but Insight shows no video, check `output.insight.host` and `output.insight.video_port_base`.
- If the video in Insight looks blocky, raise `output.insight.bitrate_kbps`.
- If the run stops with `<width>x<height> at <fps> fps and <bitrate> kbit/s exceeds H.264 level 5.2`, the joined frame is too large to encode. It is twice as wide as the source, for every input type. Use a source of 1080p or smaller, a lower frame rate, or a lower `output.insight.bitrate_kbps`.
- If too few match lines appear, lower `app.match_threshold`. If lines join points that do not belong together, raise it.
- `inference.frames` holds `0`, so the run goes on until you stop it with Ctrl+C. Set a positive number of frames for a run that ends by itself.
- To save joined frames as JPEG files, set `output.dir` to a folder and `output.save_every` to `<n>` to save every `<n>`th frame.
- For an HTTP or HTTPS MJPEG stream, set `input.type: http` and `input.source` to its URL. Add `ssl_strict: true` under `app:`, or `ssl_strict: false` only for a server with a self-signed certificate.

To find a USB or MIPI camera, run these commands on the DevKit. They list the USB camera IDs, the modes of each USB camera, and the MIPI cameras:

```bash
source ~/pyneat/bin/activate
python3 -c "import pyneat; print(pyneat.usb_camera_ids())"
for dev in /dev/video*; do v4l2-ctl -d "$dev" --list-formats-ext; done
cam -l
```

- For a USB camera, set `input.type: usb` and `input.source` to the camera's ID. Set `input.width`, `input.height`, and `input.fps` to one of the camera's MJPEG modes.
- For a MIPI camera, set `input.type: mipi` and `input.source` to a camera name from `cam -l`, or to `""` for the default camera. Set `input.width`, `input.height`, and `input.fps` to a mode the sensor supports.

## Run

### C++

```bash
./${APP_DIR}/src/cpp/pre-built/superpoint-feature-matcher \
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

The Insight channel that `output.insight.video_port_base` selects shows the reference frame on the left and the live frame on the right, with one line per match, from red for a low score to green for a high score. When the run stops, it prints `frames=<frames> matched=<matched> skipped=<skipped> average_matches=<matches> inlier_ratio=<ratio> output_fps=<fps> video_sender=<host>:<port>`, where `<matches>` is the average number of lines per matched frame and `<ratio>` is the share of matches that fit one camera motion. When saving is on, `output.dir` holds one `frame_<nnnnnn>.jpg` per saved frame.
