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

For each stream, `SimaDecode` decodes the frames for the YOLO26 `Model` that every stream shares. The application pulls the model's results from its `Output`, makes boxes from the tensor, and the stream's `MetadataSender` sends them to that stream's Insight channel.

For each camera, `Graph::connect()` connects one RTSP source to two branches. One sends the encoded video directly to Insight through `VideoSender`. The other decodes the video and sends frames to the detector shared across streams. Both branches use one RTSP connection per camera, and the video is not re-encoded for Insight.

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
- [Insight](https://developer.sima.ai/software/tools/insight/) running on a host the DevKit can reach. It streams the input and shows the result.
- For H.265, the computer that runs the Insight viewer needs hardware HEVC decoding.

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

The download is a ZIP file with the model package and its license. `unzip` puts the model package, `models/yolo26n/w8a8/yolo26n_w8a8_mpk.tar.gz`, next to the ZIP file. The application reads only the `.tar.gz` file.

## Prepare the Input

[Insight](https://developer.sima.ai/software/tools/insight/) hosts the input streams and shows the video and metadata. Use a video with:

- 1280×720 frames
- H.264, or H.265 when `input.codec` is `h265`
- a constant frame rate
- no B-frames
- a short, regular IDR interval

In the Insight Web UI, install such a video from the catalog, start it at 30 or 29.97 FPS for `config.yaml`, 20 FPS for `config-30x720p20fps.yaml`, or 10 FPS for `config-60x720p10fps.yaml`, and copy its RTSP URL into `input.source`. One URL can repeat in every entry, so one Insight stream can feed all 20, 30, or 60 channels. Use a host and port that the DevKit can reach, not `localhost`.

The application starts all streams together, so start every stream before you run it. If channels do not start, check that every stream was reachable before the start, and restart the application after you restart a stream.

Check each stream before the run. A Modalix DevKit does not ship `ffprobe`, so run this from the machine that hosts the streams or from any computer with FFmpeg:

```bash
ffprobe -v error \
  -select_streams v:0 \
  -show_entries stream=codec_name,width,height,avg_frame_rate,has_b_frames \
  -of default=noprint_wrappers=1 \
  <rtsp-url>
```

The result must report the codec that `input.codec` names, `1280x720`, the profile's FPS, and `has_b_frames=0`.

## Configure

Open the profile's config under `${APP_DIR}/src/common/` and set:

- `model.path` to the `.tar.gz` package, not to the ZIP file. A relative `model.path` starts at the config file, so it is `../../../../../models/yolo26n/w8a8/yolo26n_w8a8_mpk.tar.gz`. If the run cannot open the model, check that `model.path` leads to that file.
- Every entry under `input.source` to an RTSP URL from Prepare the Input.
- `input.codec` to `h264` or `h265`, to match the streams.
- `output.insight.host` to the Insight host.

`input.width`, `input.height`, and `input.fps` stay at 0 to be read from each stream. The 30- and 60-stream configs set `input.fps` to 20 and 10. Every stream needs the same frame size, because the streams share one model. If the run reports `every input.source stream needs the same frame size`, use streams of one size. If it reports `failed to probe RTSP frame size` or `failed to probe RTSP frame rate`, check that the URL opens from the DevKit, then set the value that the message names.

Stream `i`, counted from 0, goes to Insight channel `i`. Its video uses port `9000 + i` and its metadata port `9100 + i`, from `output.insight.video_port_base` and `output.insight.metadata_port_base`.

Both languages print an error with the prefix `[ERR] `. `<config> is missing <key>` or `<key> must be <kind>, got '<value>'` names a key that the config lacks or sets to the wrong type. Compare it with the packaged config.

## Run

Pick the profile's config. The 20-stream profile uses `config.yaml`:

```bash
CONFIG="$APP_DIR/src/common/config.yaml"
```

For 30 or 60 streams, use one of these instead:

```bash
CONFIG="$APP_DIR/src/common/config-30x720p20fps.yaml"
CONFIG="$APP_DIR/src/common/config-60x720p10fps.yaml"
```

### C++

```bash
./${APP_DIR}/src/cpp/pre-built/high-density-multi-stream-object-detector --config "$CONFIG"
```

### Python

```bash
source ~/pyneat/bin/activate
python3 -m pip install -r "$APP_DIR/src/python/requirements.txt"
python3 "$APP_DIR/src/python/main.py" --config "$CONFIG"
```

Stop the application with `Ctrl-C`. If boxes come and go while the video plays, keep one Insight viewer open, because Insight shows the metadata to one viewer at a time.

## Expected Result

Insight shows one channel per `input.source` entry, channel `i` for entry `i`, with that stream's video and its detection boxes. A frame with no object shows no box, and the application writes no file.
