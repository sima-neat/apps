# PCIe High-Density Multi-Stream Object Detector

## Metadata

| Field | Value |
| --- | --- |
| Category | object-detection |
| Difficulty | Advanced |
| Tags | object-detection, rtsp, multistream, high-density, pcie, insight |
| Languages | C++ |
| Status | stable |
| Binary Name | pcie-high-density-multi-stream-object-detector |
| Model | yolo26n (w8a8) |

## Concept

Runs YOLO26 object detection across 20, 30, or 60 RTSP streams with a host PC and a Modalix PCIe Card, and sends each stream's video and detections to Insight.

![pcie-high-density-multi-stream-object-detector graph topology](../../../portal/assets/examples/object-detection/pcie-high-density-multi-stream-object-detector/topology.svg)

The example has two programs. The host program receives the RTSP streams and sends the encoded video to the card and to Insight. The card program decodes every stream, runs one shared model, and returns each stream's boxes to the host, which sends them to Insight.

```text
How does a frame move through pcie-high-density-multi-stream-object-detector?

  ┌──────────────────────┐   encoded frames   ┌──────────────────────┐
  │ rtspsrc × N          │───────────────────►│ rtph264pay × N       │──────────────────────┐
  └──────────────────────┘   latest frame     └──────────────────────┘                      │
             │                                                                              │ video
             │ frame ID, leaky                                                              │
             ▼                                                                              ▼
  ┌──────────────────────────────────────────┐       ┌──────────────────────┐         ┌───────────┐
  │ neatpciehost                             │──────►│ send_detections × N  │────────►│ Insight   │
  └──────────────────────────────────────────┘ boxes └──────────────────────┘ JSON    └───────────┘
             │                          ▲
             │ PCIe, per stream         │ PCIe, per stream
             │                          │
╭┄┄┄┄┄┄┄┄┄┄┄┄│┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄│┄┄┄┄┄┄┄┄┄┄╮
┆ CARD RUN   ▼                          │          ┆
┆ ┌──────────────────────┐              │          ┆
┆ │ PCIeSrc              │              │          ┆
┆ └──────────────────────┘              │          ┆
┆            │ encoded frames           │          ┆
┆            ▼                          │          ┆
┆ ┌──────────────────────┐              │          ┆
┆ │ SimaDecode × N       │              │          ┆
┆ └──────────────────────┘              │          ┆
┆            │ NV12, latest per stream  │          ┆
┆            ▼                          │          ┆
┆ ┌──────────────────────┐              │          ┆
┆ │ YOLO26 Model         │              │          ┆
┆ └──────────────────────┘              │          ┆
┆            │ BBOX tensor              │          ┆
┆            ▼                          │          ┆
┆ ┌──────────────────────┐              │          ┆
┆ │ PcieResultSink       │──────────────┘          ┆
┆ └──────────────────────┘  BBOX per stream        ┆
╰┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄╯
```

- `rtspsrc` receives each stream once. Its encoded frames go to `rtph264pay`, which sends them to Insight unchanged, and to `neatpciehost`, which sends them to the card on that stream's PCIe channel.
- The host stamps each frame with a frame ID before it goes to the card. Its queue to the card holds `inference.max_inflight_per_stream` frames and drops new ones while full. `send_detections` uses the ID the card returns to find the frame's presentation time, which Insight uses to pair the boxes with the video.
- On the card, `PCIeSrc` has one output per stream. The link into the shared model keeps only the latest frame of each stream, so a slow stream cannot hold back the others.
- `PcieResultSink` sends each stream's boxes back on that stream's PCIe channel. Core's `PCIeSink` takes one stream, so the card program provides this node.

The three configs use the same programs and model:

| Config | Streams | Input |
| --- | ---: | --- |
| `config.yaml` | 20 | 1280×720 at 30 FPS |
| `config-30x720p20fps.yaml` | 30 | 1280×720 at 20 FPS |
| `config-60x720p10fps.yaml` | 60 | 1280×720 at 10 FPS |

## Preview

![PCIe high-density detector preview](../../../portal/assets/examples/object-detection/pcie-high-density-multi-stream-object-detector/image.png)

## Prerequisites

- An x86-64 Ubuntu 22.04 or 24.04 host with a Modalix PCIe Card and the [SiMa.ai PCIe driver](https://developer.sima.ai/hardware/getting-started/pcie-mode/driver-installation).
- The Neat Library on the card, compatible with the selected Apps release.
- Passwordless SSH from the host to the card with `~/.ssh/sima_neat_pcie_ed25519`. The PCIe host package installer in `Prepare the Host Application` sets it up.
- `cmake`, a C++20 compiler, and `libyaml-cpp-dev` on the host: `sudo apt install cmake g++ libyaml-cpp-dev`.
- A source checkout of this Apps repository on the host, at the revision of the card's Apps package. The installed bundle does not include the host program's source.
- 20, 30, or 60 H.264 RTSP streams reachable from the host, each with exactly the frame size and a whole-number frame rate that the config sets, such as 30, not 29.97. Every profile uses 1280×720.
- An [Insight](https://developer.sima.ai/software/tools/insight/) instance reachable from the host.

## Install Apps

Install the precompiled card program on the Modalix PCIe Card:

```bash
cd "$HOME"
sima-cli neat install apps
cd prebuilt-apps
APP_DIR=examples/object-detection/pcie-high-density-multi-stream-object-detector
```

The card program is installed at `${APP_DIR}/src/cpp/pre-built/pcie-high-density-multi-stream-object-detector`, which is where the launcher on the host looks for it.

## Prepare the Model

On the card, download the YOLO26 nano detection model, `yolo26n`, with the `w8a8` variant, and unpack it. The download needs `sima-cli` 2.1.20 or newer:

```bash
sima-cli models download --id yolo26n --variant w8a8
unzip -o models/yolo26n/w8a8/yolo26n_w8a8_default.zip -d models/yolo26n/w8a8
```

The ZIP file holds the model package and its license. Set `model.path` to the absolute path of the unpacked package on the card, such as `/home/sima/prebuilt-apps/models/yolo26n/w8a8/yolo26n_w8a8_mpk.tar.gz`, because the launcher copies the config to another folder on the card.

## Prepare the Host Application

On the host, install the Neat PCIe host development package of the card's Neat version, which `dpkg -s sima-neat` prints on the card. Use the line for the host's Ubuntu release:

```bash
sima-cli neat install core/pciehost/ubuntu22/amd64@v<neat-version>
sima-cli neat install core/pciehost/ubuntu24/amd64@v<neat-version>
```

Then build the host program from the root of the Apps source checkout:

```bash
APP_DIR=examples/object-detection/pcie-high-density-multi-stream-object-detector
cmake -S "${APP_DIR}/src/host" -B build-host-pcie -DCMAKE_BUILD_TYPE=Release
cmake --build build-host-pcie --parallel
```

## Prepare Insight

[Insight](https://developer.sima.ai/software/tools/insight/) can host the input streams and render each output channel. Install videos from the Insight catalog, start the streams in the Insight Web UI, and copy their RTSP URLs into `input.source`. One URL may repeat in every entry, so a single Insight stream can feed all 20, 30, or 60 channels. The host receives the streams and sends the results, so use URLs and an Insight address that the host can reach, not `localhost` on another machine.

Verify each source from the host, or from any workstation with FFmpeg installed:

```bash
ffprobe -v error \
  -select_streams v:0 \
  -show_entries stream=codec_name,width,height,avg_frame_rate,has_b_frames \
  -of default=noprint_wrappers=1 \
  <rtsp-url>
```

The result must report `h264`, `1280x720`, the selected profile's frame rate as a whole number, and no B-frames.

## Configure

On the host, copy the config of the profile you run:

```bash
cp "${APP_DIR}/src/common/config-60x720p10fps.yaml" "${APP_DIR}/src/common/config.local.yaml"
```

Edit `config.local.yaml` and set:

- `model.path`: the absolute path of the model package on the card.
- `input.source`: one RTSP URL per stream, as many as the profile lists. The same URL may repeat.
- `input.width`, `input.height`, `input.fps`: the size and rate of your streams, if they differ from the profile's. The card cannot reach the streams, so these values are not probed.
- `output.insight.host`: the address of the machine running Insight.
- `app.card_id`: the card's number, if the host has more than one card.

## Run

From the root of the Apps source checkout on the host, start both programs:

```bash
APP_DIR=examples/object-detection/pcie-high-density-multi-stream-object-detector
./${APP_DIR}/run.sh --config ${APP_DIR}/src/common/config.local.yaml
```

The launcher copies the config to the card, starts the card program at `${APP_DIR}/src/cpp/pre-built/pcie-high-density-multi-stream-object-detector` on the card, waits for its graph, and then starts the host program built in `build-host-pcie`. Run `./${APP_DIR}/run.sh --help` for the card's address, user, key, and the paths of both programs.

Press `Ctrl-C` once. The launcher stops the host program first and the card program second, and prints the host's final counts.

## Expected Result

- Insight shows each stream's video with its detection boxes, on channel 0 for the first stream, channel 1 for the second, and so on.
- On a Modalix PCIe Card with the `yolo26n` `w8a8` model, every profile returns about 600 results per second: 30 per stream with 20 streams, 20 with 30, and 10 with 60.
- When stopped, the host prints `[host] final` with seven counts, summed over all streams: `frames_received` from the RTSP sources, `frames_admitted` to the card, `frames_dropped` while the queue to the card was full, before a stream's first keyframe, or after a stop, `frames_without_result` that got no result within 30 s, `results_matched` to their frame, `metadata_sent` to Insight, and `metadata_dropped` because the host's send buffer or result queue was full. While the card runs, a frame without a result is one it replaced with a newer frame of the same stream before the model reached it.

## Troubleshooting

The launcher keeps the card program's log. Read it from the host:

```bash
ssh -i ~/.ssh/sima_neat_pcie_ed25519 sima@<card-address> tail -n 100 tmp/pcie-high-density/card.log
```

- `[host] failed: stream N stopped returning results for 60 s`: the card returned no result for stream `N` while it had frames to process. A card in this state does not recover. Stop the launcher and reboot the card before the next session.
- `[host] teardown did not finish within 10 s, exiting without waiting for the card`: the card stopped answering. Reboot the card before the next session.
- `The previous session did not stop cleanly`: a previous session had to kill the card program, which can leave the card's PCIe endpoint in a state that makes later sessions stall or crash the card. Reboot the card. `--allow-dirty-card` starts anyway, for debugging.
- `[host] failed: ... not-negotiated` on every start: a stream's frame size or frame rate differs from `input.width`, `input.height`, and `input.fps`. Set them to the stream's values.
- The 60-stream profile can fail right after a start, with `[host] failed: ... not-negotiated` or with `stream N stopped returning results` after 60 s, while the card's kernel log shows `Ran out of output buffers`. Stop the launcher and start it again.
- `SoC Kernel Crashed` in the host's kernel log and no `veth-simaai` interface: power-cycle the host to recover the card. The card keeps its previous kernel log, which `journalctl -b -1 -k` shows on the card.
- `CmaFree` near zero in the card's `/proc/meminfo`: lower `input.decoder_buffers` or `input.pcie.pool_size`.

## Performance

Measured with `yolo26n` (`w8a8`) on a Modalix PCIe Card with the MLA at 1 GHz, Platform 3.0.1, one 720p H.264 source repeated across every stream. Results are the detection messages Insight received per second, counted from its ingest statistics over 60 s after a 25 s warm-up:

| Profile | Results per second | Per stream | Card memory in use (CMA) |
| --- | ---: | --- | ---: |
| 20 × 720p30 | 599.9 | 29.99 to 30.02 | 0.6 GB |
| 30 × 720p20 | 600.1 | 19.99 to 20.01 | 1.3 GB |
| 60 × 720p10 | 596.8 | 9.95 to 9.96 | 1.6 GB |

## Source Files

- `run.sh`: the launcher the host runs.
- `src/common/`: the three configs.
- `src/cpp/`: the card program, as reference source. `src/cpp/pre-built/` holds its binary.

## Development From Source

The host program's source is in `src/host/` of the source checkout, and the card program's in `src/cpp/`. To build the card program and its unit test, follow the [Apps contributor workflow](https://github.com/sima-neat/apps/blob/main/CONTRIBUTING.md).

The host build from `Prepare the Host Application` also builds the host's unit and end-to-end tests. The end-to-end test starts both programs through `run.sh` with the 20-stream config, once with video and once without, and needs the card program and model on the card, one 720p 30 FPS H.264 stream, and UDP ports 9000 to 9019 and 9100 to 9119 free on the host:

```bash
ctest --test-dir build-host-pcie -L unit --output-on-failure
SIMANEAT_TEST_RTSP_H264_URL=<rtsp-url> \
SIMANEAT_APPS_PCIE_CARD_MODEL=<model-path-on-card> \
ctest --test-dir build-host-pcie -L e2e --output-on-failure
```
