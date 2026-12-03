# Face Recognizer

## Metadata

| Field | Value |
| --- | --- |
| Category | face-recognition |
| Difficulty | Advanced |
| Tags | face-recognition, face-detection, scrfd, arcface, rtsp, insight |
| Languages | C++, Python |
| Status | stable |
| Binary Name | face-recognizer |
| Model | scrfd_2.5g_bnkps.mla, w600k_r50.surgery |

## Concept

Names the known people in one RTSP H.264 or H.265 stream with SCRFD face detection and ArcFace recognition. Insight receives the video with each face's box and name.

```text
How does a frame move through face-recognizer?

╭┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄╮
┆ RUN                                                                  ┆
┆  ┌─────────────────────────┐  encoded frames ┌──────────────────┐    ┆
┆  │ RtspEncodedInput        │────────────────►│ VideoSender      │────────────┐
┆  │ (H.264, H.265)          │  every frame    └──────────────────┘    ┆       │
┆  └─────────────────────────┘                                         ┆       │
┆               │ encoded frames                                       ┆       │
┆               ▼                                                      ┆       │
┆  ┌─────────────────────────┐                                         ┆       │
┆  │ SimaDecode              │                                         ┆       │
┆  └─────────────────────────┘                                         ┆       │
┆               │ NV12 frames                                          ┆       │
┆               ▼                                                      ┆       │
┆  ┌─────────────────────────┐  NV12 frames    ┌──────────────────┐    ┆       │
┆  │ Branch "decoded"        │────────────────►│ Output "frame"   │    ┆       │
┆  └─────────────────────────┘                 └──────────────────┘    ┆       │ video
┆               │ NV12 frames                            │             ┆       │
┆               ▼                                        │ frame       ┆       │
┆  ┌─────────────────────────┐                           │             ┆       │
┆  │ SCRFD Model             │                           │             ┆       │
┆  └─────────────────────────┘                           │             ┆       │
┆               │ nine tensors                           │             ┆       │
┆               ▼                                        ▼             ┆       │
┆  ┌─────────────────────────┐  detections     ┌──────────────────┐    ┆       │
┆  │ Output "detections"     │────────────────►│ Combine "faces", │    ┆       │
┆  └─────────────────────────┘                 │ by frame         │    ┆       │
┆                                              └──────────────────┘    ┆       │
╰┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄│┄┄┄┄┄┄┄┄┄┄┄┄┄╯       │
                                                         │ pull, by frame      │
   ┌─────────────────────────┐  one embedding            │                     │
   │ build_gallery           │────────────────────────┐  │                     │
   │ once at start           │  per person            │  │                     │
   └─────────────────────────┘                        ▼  ▼                     │
   ┌─────────────────────────┐                 ┌──────────────────┐            │
   │ ArcFace Model           │  aligned faces  │ send_faces       │            │
   │ (Model.run per face)    │◄───────────────►│                  │            │
   └─────────────────────────┘  embeddings     └──────────────────┘            │
                                                         │ boxes and names     │
                                                         │ as JSON             │
                                                         ▼                     │
                                               ┌──────────────────┐        ┌───▼─────┐
                                               │ MetadataSender   │───────►│ Insight │
                                               └──────────────────┘        └─────────┘
```

- At start, `build_gallery` reads one folder of photos per person. For each photo, SCRFD finds the best face and its five landmarks. ArcFace turns the aligned face into a 512-value embedding. The application averages each person's embeddings.
- `RtspEncodedInput` feeds both `VideoSender`, which passes the encoded video to Insight unchanged, and `SimaDecode`.
- `Branch "decoded"` sends each NV12 frame to SCRFD and to `Output "frame"`. `Combine "faces"` pairs each frame with its detections. Every face is then cropped from the frame it was found in.
- `send_faces` decodes the SCRFD outputs, aligns each face, and runs ArcFace once per face. A face gets a person's name when its cosine similarity reaches `app.match_threshold`. It must also lead the second-best person by `app.match_margin`. Every other face is `unknown`.
- Each face costs one ArcFace run, so many faces in view can lower the rate. On a Modalix DevKit with Neat Core 0.6.2, a 30 fps 1280x720 stream gave 30 results per second. That held with up to 2.5 detected faces per frame on average. The application handles at most 20 faces per frame.
- A frame with faces is converted to BGR once, and all its faces are cropped from that copy. The C++ application reads the frame through a view of its planes. Python copies it twice first, because pyneat has no plane view.

## Preview

<!-- preview: replace with the Insight screenshot of the DevKit run -->
![Face recognizer preview](../../../portal/assets/examples/face-recognition/face-recognizer/image.png)

## Prerequisites

- `sima-cli` ([documentation](https://developer.sima.ai/software/tools/sima-cli/)) on the Modalix DevKit, or in a Neat SDK container paired with it.
- An RTSP H.264 or H.265 source and an [Insight](https://developer.sima.ai/software/tools/insight/) URL reachable from the target.
- For H.265, the computer running the Insight viewer must support hardware HEVC decoding. Chromium has no software decoder for WebRTC H.265.
- One or more photos of each person to recognize.
- For the optional demo video in [Prepare the Gallery](#prepare-the-gallery), any machine with FFmpeg, libx264, and a clone of the [Apps repository](https://github.com/sima-neat/apps).

## Install Apps

Install on the Modalix DevKit, or under `/workspace` in a Neat SDK container paired with it. Only the example itself must run on the DevKit. `sima-cli neat install apps` also offers to install the compatible Neat Library and Insight, and skips them when they are up to date. To keep the Neat Library and Insight you have without being asked, run the install as `NEAT_APPS_SKIP_DEPENDENCIES=1 sima-cli neat install apps`. See [Install Apps](https://github.com/sima-neat/apps/blob/main/README.md#install-apps).

Install the latest Neat Apps runtime and enter the installed bundle:

```bash
sima-cli neat install apps
cd prebuilt-apps
APP_DIR=examples/face-recognition/face-recognizer
```

Run the remaining commands from `prebuilt-apps/`.

## Prepare the Model

| Model file | Role |
| --- | --- |
| `scrfd_2.5g_bnkps.mla_mpk.tar.gz` | Face detector (`model.path`) |
| `w600k_r50.surgery_mpk.tar.gz` | Face embedding, ArcFace (`app.embedding_model_path`) |

Neither model is in the [model browser](https://developer.sima.ai/models/) yet. Download both from the Model Zoo release below, which can differ from the installed platform version:

```bash
export MODELZOO_VERSION="3.0.0"
mkdir -p models
cd models
sima-cli download "https://docs.sima.ai/pkg_downloads/SDK${MODELZOO_VERSION}/models/modalix/scrfd_2.5g_bnkps.mla_mpk.tar.gz"
sima-cli download "https://docs.sima.ai/pkg_downloads/SDK${MODELZOO_VERSION}/models/modalix/w600k_r50.surgery_mpk.tar.gz"
cd ..
```

`model.path` and `app.embedding_model_path` already point at these files. A relative model path starts at the config file, and `../../../../../models/` from `${APP_DIR}/src/common/` is `prebuilt-apps/models/`.

## Prepare the Gallery

The example names only the people in its gallery. You choose the names, because the application does not know who is in a photo.

Make one folder per person, named after them, and put their photos in it. The folder name is the label Insight draws on that person's face:

```text
people/
  Alice/front.jpg
  Alice/side.jpg
  Bob/front.jpg
```

Each photo should show only that person, because the application takes the best face of each photo. Photos in `.jpg`, `.jpeg`, `.png`, or `.bmp` work. The application embeds every photo at start and keeps the gallery in memory. To add or remove a person, change the folders and start the application again.

To try the example with the bundled images, make a gallery of two people from the COCO images:

```bash
mkdir -p people/PersonA people/PersonB
cp assets/datasets/coco/000000493864.jpg people/PersonA/
cp assets/datasets/coco/000000116439.jpg people/PersonB/
```

The stream must then show these two people. [`make-face-stream.sh`](tests/make-face-stream.sh) builds such a 20-second video from the same images. Run it on the machine with FFmpeg, from the root of the Apps clone:

```bash
bash examples/face-recognition/face-recognizer/tests/make-face-stream.sh . faces.mp4
```

On the computer with the Insight web page, upload `faces.mp4` under **Media Sources**. Then start it under **Streaming Sources**, as [Prepare Insight](#prepare-insight) says.

A photo without a face that scores at least `inference.min_score` is skipped with a warning that names it. If no photo has a face, the application stops with an error that names the folder.

## Prepare Insight

[Insight](https://developer.sima.ai/software/tools/insight/) can host the input stream and render the video with a box and name on each face. Install videos directly from the Insight catalog or through Insight's YouTube support.

In the Insight Web UI, start the stream and copy its RTSP source URL. Use a host and published port that the target can reach, not `localhost`. To stream a video of your own, such as `faces.mp4`, upload it from the browser under **Media Sources**. Then assign it under **Streaming Sources** and start the source.

## Configure

Edit `${APP_DIR}/src/common/config.yaml`:

- `input.source`: the RTSP URL.
- `input.codec`: `h265` if the stream is H.265.
- `app.gallery_dir`: the gallery folder. A relative path starts at the working directory, `prebuilt-apps/` in these steps. The shipped `people` is then `prebuilt-apps/people/`.
- `output.insight.host`, and `video_port_base` and `metadata_port_base` if Insight uses other ports.

Leave `input.width`, `input.height`, and `input.fps` at 0 to read the frame size and rate from the stream. Keep `inference.frames` at `0` to run until you stop the application.

| Setting | Default | Effect |
| --- | --- | --- |
| `app.match_threshold` | `0.55` | Lowest similarity that names a person. Raise it for fewer wrong names. |
| `app.match_margin` | `0.12` | Lead the best person needs over the second best. Raise it when people in the gallery look alike. |
| `inference.min_score` | `0.50` | Face detection score threshold, in the stream and in the photos. Lower it for small or partly hidden faces. Raise it if boxes appear where there is no face. |

## Run

### C++

```bash
./${APP_DIR}/src/cpp/pre-built/face-recognizer \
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

The application prints the gallery, the time it took to build, and then the stream:

```text
gallery=Alice,Bob people=2 seconds=<s>
source=rtsp://<rtsp-source-ip>:<port>/<stream-name> codec=h264 stream=1280x720@30 insight=<insight-host-ip> video=9000 metadata=9100
```

Insight then shows the video on channel 0 with a box on each face. Each box carries the person's name, or `unknown` for a face that matches nobody.

The application runs until Ctrl-C, or until it has processed `inference.frames` frames when that is positive, and then prints the frame count and rate:

```text
processed=<n> fps=<results per second>
```

If the network could not take every message, a last line counts them: `<n> metadata messages dropped`.

The end-to-end tests require at least 20 results per second on the 25 fps test streams, and 24 on the 30 fps face stream.

## Troubleshooting

- `<config> is missing <key>` or `<key> must be <type>` names a key the config lacks or sets to the wrong type. Compare it with the packaged config.
- `input.codec: unknown value '<codec>'` lists the codecs the example reads. Use `h264` or `h265`.
- `app.gallery_dir is not a folder` or `no face found`: make the gallery as [Prepare the Gallery](#prepare-the-gallery) says. Use photos where the face is large and seen from the front.
- `no .jpg, .jpeg, .png, or .bmp files in <folder>`: a person folder holds no photo in these formats. Add one, or remove the folder.
- A known person shows as `unknown`: add photos of them in the lighting and angle of the camera, or lower `app.match_threshold`. The score Insight shows next to a face is SCRFD's detection score, not the match similarity.
- `failed to probe RTSP frame size` or `faces output closed`: check that the stream plays and that `input.codec` matches it.
- No video or names in Insight: check `output.insight.host` and the UDP ports.

## Source Files

- C++ reference source: `src/cpp/main.cpp`, the SCRFD decode in `src/cpp/utils/scrfd.h`, and the alignment, gallery, and matching in `src/cpp/utils/recognition.h`
- Python source: `src/python/main.py`, with `src/python/utils/scrfd.py` and `src/python/utils/recognition.py`
- Shared config: `src/common/config.yaml`
- Helpers the examples share: `support/python/sima_examples/` at the root of the installed bundle. `main.py` finds it in a folder above itself. Their C++ reference source is in `support/cpp/sima_examples/`.

The packaged C++ source is an implementation reference. Run the executable under `src/cpp/pre-built/`. The installed bundle does not include CMake files.

## Development From Source

To modify, compile, or test this example, use the [Apps contributor workflow](https://github.com/sima-neat/apps/blob/main/CONTRIBUTING.md).
