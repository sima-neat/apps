# EfficientSAM3 Promptable Segmenter

## Metadata

| Field | Value |
| --- | --- |
| Category | segmentation |
| Difficulty | Advanced |
| Tags | segmentation, efficientsam3, sam3, promptable-segmentation, open-vocabulary, rtsp, insight |
| Languages | C++, Python |
| Status | stable |
| Binary Name | efficientsam3-promptable-segmenter |
| Model | efficientsam3_mpk |

## Concept

Segments whatever a text prompt names, such as a person or a red car, in one RTSP H.264 or H.265 stream with EfficientSAM3, and sends the video and the instance outlines to Insight.

![efficientsam3-promptable-segmenter graph topology](../../../portal/assets/examples/segmentation/efficientsam3-promptable-segmenter/topology.svg)

At startup, the application turns `app.prompt` into tokens with a CLIP tokenizer. The EfficientSAM3 text encoder `Model` then turns the tokens into text features once. Whenever the EfficientSAM3 `Model` has room, the application pushes it the newest frame with the text features. `MetadataSender` sends Insight the outline of the largest region of each instance, labelled with the prompt. The model segments only some of the frames, so the application sends every video frame the result of the segmented frame nearest to it in time. The outlines then follow the video and change at the model's rate.

The application connects `RtspDecodedInput` to both `VideoSender` and the `frames` `Output` with `Graph::connect()`. One RTSP connection and one decode then feed both Insight and the application. `VideoSender` encodes the decoded frames as H.264 with `VideoSenderOptions::FromRaw`, for an H.265 stream too. The video and the outlines carry the timestamps of the same frames, so Insight draws each outline on its frame.

## Preview

![EfficientSAM3 promptable segmenter preview](../../../portal/assets/examples/segmentation/efficientsam3-promptable-segmenter/image.png)

## Prerequisites

- `sima-cli` ([documentation](https://developer.sima.ai/software/tools/sima-cli/)) on the Modalix DevKit, or in a Neat SDK container paired with it.
- [Insight](https://developer.sima.ai/software/tools/insight/) running on a host the DevKit can reach. It streams the input video and shows the output. `Configure` names its host and ports.

## Install Apps

Install on the Modalix DevKit, or under `/workspace` in a Neat SDK container paired with it. Only the example itself must run on the DevKit. `sima-cli neat install apps` also offers to install the compatible Neat Library and Insight, and skips them when they are up to date. To keep the Neat Library and Insight you have without being asked, run the install as `NEAT_APPS_SKIP_DEPENDENCIES=1 sima-cli neat install apps`. Use it only when the installed Neat Library already matches the bundle. See [Install Apps](https://github.com/sima-neat/apps/blob/main/README.md#install-apps).

Install the latest Neat Apps runtime and enter the installed bundle:

```bash
sima-cli neat install apps
cd prebuilt-apps
APP_DIR=examples/segmentation/efficientsam3-promptable-segmenter
```

Run the remaining commands from `prebuilt-apps/`.

## Prepare the Model

The application needs two model packages. They come from the Model Zoo release below, which can differ from the installed platform version. Model Zoo downloads need your SiMa Developer Portal login. Run `sima-cli login` once, or follow the device-login prompt that the first download prints.

| Model file | Role |
| --- | --- |
| `efficientsam3_mpk.tar.gz` | Default segmentation model, runs for every segmented frame |
| `efficientsam3_text_encoder_mpk.tar.gz` | Text encoder, runs once at startup |

```bash
export MODELZOO_VERSION="3.0.0"
mkdir -p models
cd models
sima-cli download "https://docs.sima.ai/pkg_downloads/SDK${MODELZOO_VERSION}/models/modalix/efficientsam3_mpk.tar.gz"
sima-cli download "https://docs.sima.ai/pkg_downloads/SDK${MODELZOO_VERSION}/models/modalix/efficientsam3_text_encoder_mpk.tar.gz"
cd ..
```

The shipped `model.path`, `../../../../../models/efficientsam3_mpk.tar.gz`, names the segmentation model, so the default needs no edit. A relative `model.path` starts at the folder of the config file. The application loads the text encoder from the folder of the package that `model.path` names, so keep both packages in `models/`.

- If the run fails at startup while it loads a model, download both packages into `models/`, next to each other.

## Prepare the Input

[Insight](https://developer.sima.ai/software/tools/insight/) hosts the input stream and shows the video and metadata. In the Insight Web UI, install `catalog/person_gym_jumping/person_gym_jumping_1080p30_30fps_h264.mp4` from the catalog, start it at 30 FPS, and copy its RTSP URL into `input.source`. When Insight runs on another machine, use a host and port that the DevKit can reach, not `localhost`. For H.265, use `catalog/person_gym_jumping/person_gym_jumping_1080p30_30fps_hevc.mp4` instead.

The C++ and the Python application print each error with the prefix `[ERR] `, which the messages below leave out.

- If the run prints `failed to probe RTSP frame size: <url>; set input.width and input.height` or `failed to probe RTSP frame rate: <url>; set input.fps`, check the URL from the DevKit. If the stream plays but does not report that value, set the keys that the message names, as `Configure` says.
- If the run stops with `frames output closed unexpectedly`, the stream ended or dropped. The message names the cause after it when the run reports one. Check that the stream still plays and that `input.codec` matches it, then run again.

## Configure

Open `${APP_DIR}/src/common/config.yaml` and set:

- `app.prompt` holds `person`. Set it to what to segment, a short noun phrase such as `red car` or `traffic sign`. The text encoder reads at most 14 CLIP tokens, about ten words. The application stops at startup on an empty prompt or a longer one. The tokenizer and its vocabulary, `src/common/bpe_simple_vocab_16e6.txt.gz`, follow OpenAI CLIP and come under the MIT license in `src/common/LICENSE-CLIP.txt`.
- If Insight outlines nothing that the prompt names, use a more specific prompt, or lower `inference.min_score`.
- If Insight outlines things that the prompt does not name, raise `inference.min_score`.
- `input.source` holds `rtsp://<rtsp-source-ip>:<port>/<stream-name>`. Set it to the RTSP URL from `Prepare the Input`.
- `input.codec` holds `h264`. Set it to `h265` for an H.265 stream.
- `input.width`, `input.height`, and `input.fps` hold `0`, so the application reads each value from the RTSP stream. Set a value only for a stream that does not report it.
- `output.insight.host` holds `<insight-host-ip>`. Set it to the address of the Insight host as the DevKit reaches it.
- `output.insight.video_port_base` holds `9000`, and `output.insight.metadata_port_base` holds `9100`. Set them to the video and metadata ports of Insight channel 0, from the `videoUDP` and `metadataUDP` ranges that `neat --json` reports. To show the stream on another channel, add the channel's number to both ports.
- If Insight shows no video and no outlines while the run reports no error, check `output.insight.host` and both ports.
- If the run ends with `<count> metadata messages dropped`, the socket buffer was full and the outlines of that many frames did not reach Insight. The run went on with the next frame.
- `inference.frames` holds `0`, so the run goes on until you stop it with Ctrl-C. Set a positive number for a run that stops after it segmented that many frames.

## Run

### C++

```bash
./${APP_DIR}/src/cpp/pre-built/efficientsam3-promptable-segmenter \
  --config ${APP_DIR}/src/common/config.yaml
```

### Python

```bash
source ~/pyneat/bin/activate
pip install -r ${APP_DIR}/src/python/requirements.txt
python3 ${APP_DIR}/src/python/main.py \
  --config ${APP_DIR}/src/common/config.yaml
```

The application checks the prompt and the stream first. It then loads the two models, which takes about a minute, before it prints its first line.

## Expected Result

Insight shows the video of the stream with an outline, labelled with the prompt, on each instance that the prompt names. The stream appears on the channel that `output.insight.video_port_base` and `output.insight.metadata_port_base` select. When the run stops, it prints `processed=<frames> video_sender=<host>:<port>`, where `<frames>` counts the frames it segmented.
