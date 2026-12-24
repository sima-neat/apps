# High-Density Multi-Stream Object Detector

## Metadata

| Field | Value |
| --- | --- |
| Category | object-detection |
| Difficulty | Advanced |
| Tags | object-detection, rtsp, multistream, high-density, insight, yolo26 |
| Languages | C++, Python |
| Status | stable |
| Binary Name | high-density-multi-stream-object-detector |
| Model | yolo26n (w8a8) |

## Concept

Runs one YOLO26 detector across 20, 30, or 60 RTSP streams and sends synchronized video and detection metadata to Insight.

![high-density-multi-stream-object-detector graph topology](../../../portal/assets/examples/object-detection/high-density-multi-stream-object-detector/topology.svg)

For each stream, the application connects one `RtspEncodedInput` to both `SimaDecode` and `VideoSender` with `Graph::connect()`, and sets `VideoSenderOptions::Passthrough`. Each stream then needs one RTSP connection, and the DevKit encodes no video for Insight. The link from each `SimaDecode` to the shared YOLO26 `Model` uses `GraphLinkPolicy::RealtimeLatestByStream`, which keeps only the newest frame of each stream. The application pulls the model's results from its `Output`, makes boxes from the tensor, and the stream's `MetadataSender` sends them to that stream's Insight channel.

The three profiles run the same application and model:

| Config | Streams | Source FPS |
| --- | ---: | --- |
| `config.yaml` | 20 | Read from the stream, such as 30 or 29.97 |
| `config-30x720p20fps.yaml` | 30 | 20 |
| `config-60x720p10fps.yaml` | 60 | 10 |

## Preview

![High-density multi-stream object detector in Insight](../../../portal/assets/examples/object-detection/high-density-multi-stream-object-detector/image.png)

## Prerequisites

- `sima-cli` ([documentation](https://developer.sima.ai/software/tools/sima-cli/)) on the Modalix DevKit, or in a Neat SDK container paired with it.
- A Modalix DevKit compatible with the selected Apps release, with the decoder service running.
- [Insight](https://developer.sima.ai/software/tools/insight/) running on a host the DevKit can reach. It streams the input videos and shows the output. `Configure` names its host and ports.
- For H.265, the computer that shows Insight needs hardware HEVC decoding.

## Install Apps

Install on the Modalix DevKit, or under `/workspace` in a Neat SDK container paired with it. Only the example itself must run on the DevKit. `sima-cli neat install apps` also offers to install the compatible Neat Library and Insight, and skips them when they are up to date. To keep the Neat Library and Insight you have without being asked, run the install as `NEAT_APPS_SKIP_DEPENDENCIES=1 sima-cli neat install apps`. Use it only when the installed Neat Library already matches the bundle. See [Install Apps](https://github.com/sima-neat/apps/blob/main/README.md#install-apps).

Install the latest Neat Apps runtime and enter the installed bundle:

```bash
sima-cli neat install apps
cd prebuilt-apps
APP_DIR=examples/object-detection/high-density-multi-stream-object-detector
```

Run the remaining commands from `prebuilt-apps/`.

## Prepare the Model

The application uses the YOLO26 nano detection model, `yolo26n`, with the `w8a8` variant, which stores weights and activations as 8-bit integers. Find it in the [model browser](https://developer.sima.ai/models/). Download it with `sima-cli` 2.1.20 or newer, and unpack it:

```bash
sima-cli models download --id yolo26n --variant w8a8
unzip -o models/yolo26n/w8a8/yolo26n_w8a8_default.zip -d models/yolo26n/w8a8
```

The download is a ZIP file with the model package and its license. `unzip` puts the model package, `models/yolo26n/w8a8/yolo26n_w8a8_mpk.tar.gz`, next to the ZIP file. `model.path` in each profile's config under `${APP_DIR}/src/common/` holds `<model-path>`. Set it to `../../../../../models/yolo26n/w8a8/yolo26n_w8a8_mpk.tar.gz`, because a relative `model.path` starts at the config file.

If the model fails to load, check that `model.path` names the `_mpk.tar.gz` file that `unzip` made, not the ZIP file.

## Prepare the Input

[Insight](https://developer.sima.ai/software/tools/insight/) hosts the input streams and shows the video and metadata. Use a video with:

- 1280×720 frames
- H.264, or H.265 when `input.codec` is `h265`
- a constant frame rate
- no B-frames
- a short, regular IDR interval

In the Insight Web UI, install these ten videos from the catalog. The names are for `config.yaml`, which runs at 30 FPS:

1. `catalog/sj_highway/sj_highway_720p30_30fps_h264.mp4`: highway traffic
2. `catalog/sj_highway2/sj_highway2_720p30_30fps_h264.mp4`: highway traffic from above
3. `catalog/sj_highway3/sj_highway3_720p30_30fps_h264.mp4`: a wide highway
4. `catalog/sj_highway4/sj_highway4_720p30_30fps_h264.mp4`: an interchange
5. `catalog/sj_intersection/sj_intersection_720p30_30fps_h264.mp4`: a city intersection
6. `catalog/sj_intersection_san_carlos/sj_intersection_san_carlos_720p30_30fps_h264.mp4`: an intersection by a hotel
7. `catalog/sj_intersection_san_carlos2/sj_intersection_san_carlos2_720p30_30fps_h264.mp4`: a wide intersection
8. `catalog/sj_almaden_street/sj_almaden_street_720p30_30fps_h264.mp4`: a street corner
9. `catalog/sj_train_cars/sj_train_cars_720p30_30fps_h264.mp4`: a light-rail crossing from above
10. `catalog/parking_garage_cars/parking_garage_cars_720p30_30fps_h264.mp4`: a parking garage

Start each video at the profile's FPS, and copy the RTSP URLs into `input.source` in the order of the list. Then repeat the whole list until `input.source` has one entry per stream:

| Config | Streams | Files to install | FPS to start each at | Times the list repeats |
| --- | ---: | --- | ---: | ---: |
| `config.yaml` | 20 | the ten files above | 30 | 2 |
| `config-30x720p20fps.yaml` | 30 | the same names with `720p20_20fps` for `720p30_30fps` | 20 | 3 |
| `config-60x720p10fps.yaml` | 60 | the same names with `720p10_10fps` for `720p30_30fps` | 10 | 6 |

For H.265, use the files of the same names that end in `_hevc.mp4`. One URL can repeat in several entries, so ten source slots feed every channel. With fewer free slots, start fewer of the videos and repeat their URLs. When Insight runs on another machine, use a host and port that the DevKit can reach, not `localhost`. The application starts all streams together, so start every stream before you run it. If channels do not start, check that every stream was reachable before the start, and restart the application after you restart a stream.

Check each stream before the run. A Modalix DevKit does not ship `ffprobe`, so run this from the machine that hosts the streams or from any computer with FFmpeg:

```bash
ffprobe -v error \
  -select_streams v:0 \
  -show_entries stream=codec_name,width,height,avg_frame_rate,has_b_frames \
  -of default=noprint_wrappers=1 \
  <rtsp-url>
```

The result must report the codec that `input.codec` names, `1280x720`, the profile's FPS, and `has_b_frames=0`.

The C++ and the Python application print each error with the prefix `[ERR] `, which the messages below leave out.

- If the run prints `every input.source stream needs the same frame size, because the streams share one model: <url> is <width>x<height>, <url> is <width>x<height>`, use streams of one size.
- If the run prints `failed to probe RTSP frame size: <url>; set input.width and input.height` or `failed to probe RTSP frame rate: <url>; set input.fps`, check the URL from the DevKit. If the stream plays but does not report that value, set the keys that the message names.

## Configure

Open the profile's config under `${APP_DIR}/src/common/` and set:

- `input.source` holds one placeholder per stream, from `<rtsp-url-1>` to `<rtsp-url-20>`, `<rtsp-url-30>`, or `<rtsp-url-60>`. Set each entry to an RTSP URL from `Prepare the Input`.
- `input.codec` holds `h264`. Set it to `h265` for H.265 streams. Every stream uses this codec.
- `input.width` and `input.height` hold 0, which reads each value from the stream. `input.fps` holds 0 in `config.yaml`, 20 in `config-30x720p20fps.yaml`, and 10 in `config-60x720p10fps.yaml`.
- `output.insight.host` holds `<insight-host-ip>`. Set it to the address of the Insight host as the DevKit reaches it.
- `output.insight.video_port_base` holds `9000`, and `output.insight.metadata_port_base` holds `9100`. Set them to the video and metadata ports of Insight channel 0, from the `videoUDP` and `metadataUDP` ranges that `neat --json` reports. Stream `i`, counted from 0, sends to each port plus `i`, so it shows on channel `i`. To start at another channel, add the channel's number to both ports.
- If a channel shows no video or no boxes, check `output.insight.host` and the stream's two ports against the ports that Insight listens on.
- If boxes come and go while the video plays, keep one Insight viewer open, because Insight shows the metadata to one viewer at a time.
- If a stream's last line reads `stream <i>: <count> metadata messages dropped`, the socket buffer was full and those boxes did not reach Insight. The run went on without them.

## Run

Pick the profile's config. The 20-stream profile uses `config.yaml`:

```bash
CONFIG="$APP_DIR/src/common/config.yaml"
```

For 30 streams, use this config instead:

```bash
CONFIG="$APP_DIR/src/common/config-30x720p20fps.yaml"
```

For 60 streams, use this config instead:

```bash
CONFIG="$APP_DIR/src/common/config-60x720p10fps.yaml"
```

### C++

```bash
./${APP_DIR}/src/cpp/pre-built/high-density-multi-stream-object-detector --config "$CONFIG"
```

### Python

```bash
source ~/pyneat/bin/activate
pip install -r ${APP_DIR}/src/python/requirements.txt
python3 ${APP_DIR}/src/python/main.py --config "$CONFIG"
```

The run goes on until you stop it with Ctrl-C.

## Expected Result

Insight shows one channel per `input.source` entry. The first channel is the one that `output.insight.video_port_base` and `output.insight.metadata_port_base` select. Each channel shows that stream's video with a box and a class label on each detected object.
