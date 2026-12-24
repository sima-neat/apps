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

The example has two programs. The host program receives each RTSP stream once and sends its encoded frames unchanged to Insight as RTP video, and over PCIe to the card. The card program decodes every stream, runs one shared YOLO26 model, and sends each stream's boxes back over PCIe. The host turns them into JSON and sends them to that stream's Insight channel with the frame's timestamp, so Insight draws them on the frame they came from.

On the card, one `PCIeSrc` receives every stream and gives each stream its own output, `src_<i>`, which `Graph::connect()` connects to that stream's `SimaDecode`. The link from each `SimaDecode` to the shared `Model` uses `GraphLinkPolicy::RealtimeLatestByStream`. A stream that the model falls behind on then drops frames instead of slowing the other streams. The card program sends each stream's boxes back on that stream's PCIe channel through its own node, `PcieResultSink`.

The three profiles run the same programs and model:

| Config | Streams | Input |
| --- | ---: | --- |
| `config.yaml` | 20 | 1280×720 at 30 FPS |
| `config-30x720p20fps.yaml` | 30 | 1280×720 at 20 FPS |
| `config-60x720p10fps.yaml` | 60 | 1280×720 at 10 FPS |

## Preview

![PCIe high-density detector preview](../../../portal/assets/examples/object-detection/pcie-high-density-multi-stream-object-detector/image.png)

## Prerequisites

- `sima-cli` ([documentation](https://developer.sima.ai/software/tools/sima-cli/)) on the Modalix PCIe Card and on the host.
- An x86-64 Ubuntu 22.04 or 24.04 host with a Modalix PCIe Card and the [SiMa.ai PCIe driver](https://developer.sima.ai/hardware/getting-started/pcie-mode/driver-installation).
- The Neat Library on the card, compatible with the selected Apps release.
- Passwordless SSH from the host to the card with `~/.ssh/sima_neat_pcie_ed25519`. The PCIe host package installer in `Prepare the Host Application` sets it up.
- `cmake`, a C++20 compiler, and `libyaml-cpp-dev` on the host: `sudo apt install cmake g++ libyaml-cpp-dev`.
- A source checkout of this Apps repository on the host, at the revision of the card's Apps package. The installed bundle does not include the host program's source.
- [Insight](https://developer.sima.ai/software/tools/insight/) running on a machine the host can reach. It streams the input videos and shows the output. `Configure` names its host and ports.

## Install Apps

Install on the Modalix PCIe Card, from the home folder of the card user, because the launcher on the host looks for the card program under `prebuilt-apps/` in that folder. `sima-cli neat install apps` also offers to install the compatible Neat Library and Insight, and skips them when they are up to date. To keep the Neat Library and Insight you have without being asked, run the install as `NEAT_APPS_SKIP_DEPENDENCIES=1 sima-cli neat install apps`. Use it only when the installed Neat Library already matches the bundle. See [Install Apps](https://github.com/sima-neat/apps/blob/main/README.md#install-apps).

Install the latest Neat Apps runtime and enter the installed bundle:

```bash
cd "$HOME"
sima-cli neat install apps
cd prebuilt-apps
APP_DIR=examples/object-detection/pcie-high-density-multi-stream-object-detector
```

Run `Prepare the Model` from `prebuilt-apps/` on the card. The sections after it run on the host.

## Prepare the Model

On the card, the application uses the YOLO26 nano detection model, `yolo26n`, with the `w8a8` variant, which stores weights and activations as 8-bit integers. Find it in the [model browser](https://developer.sima.ai/models/). Download it with `sima-cli` 2.1.20 or newer, and unpack it:

```bash
sima-cli models download --id yolo26n --variant w8a8
unzip -o models/yolo26n/w8a8/yolo26n_w8a8_default.zip -d models/yolo26n/w8a8
```

The download is a ZIP file with the model package and its license. `unzip` puts the model package, `models/yolo26n/w8a8/yolo26n_w8a8_mpk.tar.gz`, next to the ZIP file. `model.path` in each profile's config under `${APP_DIR}/src/common/` holds `<model-path>`. In the copy of the config that `Configure` makes on the host, set it to `/home/sima/prebuilt-apps/models/yolo26n/w8a8/yolo26n_w8a8_mpk.tar.gz`, the package's absolute path on the card for the card user `sima`. Use an absolute path, because the launcher copies the config to another folder on the card.

If the model fails to load, check that `model.path` names the `_mpk.tar.gz` file that `unzip` made, not the ZIP file.

## Prepare the Host Application

On the host, install the Neat PCIe host development package of the card's Neat version, which `dpkg -s sima-neat` prints on the card. For an Ubuntu 22.04 host:

```bash
sima-cli neat install core/pciehost/ubuntu22/amd64@v<neat-version>
```

For an Ubuntu 24.04 host:

```bash
sima-cli neat install core/pciehost/ubuntu24/amd64@v<neat-version>
```

Then build the host program from the root of the Apps source checkout:

```bash
APP_DIR=examples/object-detection/pcie-high-density-multi-stream-object-detector
cmake -S "${APP_DIR}/src/host" -B build-host-pcie -DCMAKE_BUILD_TYPE=Release
cmake --build build-host-pcie --parallel
```

## Prepare the Input

[Insight](https://developer.sima.ai/software/tools/insight/) hosts the input streams and shows the video and boxes. Use H.264 streams with:

- exactly the frame size that `input.width` and `input.height` set, 1280×720 in every profile
- the whole-number frame rate that `input.fps` sets, such as 30, not 29.97
- no B-frames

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

One URL can repeat in several entries, so ten source slots feed every channel. With fewer free slots, start fewer of the videos and repeat their URLs. When Insight runs on another machine, use a host and port that the host can reach, not `localhost`. Check each stream from the host, or from any computer with FFmpeg:

```bash
ffprobe -v error \
  -select_streams v:0 \
  -show_entries stream=codec_name,width,height,avg_frame_rate,has_b_frames \
  -of default=noprint_wrappers=1 \
  <rtsp-url>
```

The result must report `h264`, `1280x720`, the profile's FPS as a whole number, and `has_b_frames=0`.

## Configure

From the root of the Apps source checkout on the host, copy the profile's config. The 20-stream profile uses `config.yaml`:

```bash
cp "${APP_DIR}/src/common/config.yaml" "${APP_DIR}/src/common/config.local.yaml"
```

For 30 streams, copy this config instead:

```bash
cp "${APP_DIR}/src/common/config-30x720p20fps.yaml" "${APP_DIR}/src/common/config.local.yaml"
```

For 60 streams, copy this config instead:

```bash
cp "${APP_DIR}/src/common/config-60x720p10fps.yaml" "${APP_DIR}/src/common/config.local.yaml"
```

Open `${APP_DIR}/src/common/config.local.yaml`, set `model.path` as `Prepare the Model` says, and set:

- `input.source` holds one placeholder per stream, from `<rtsp-url-1>` to `<rtsp-url-20>`, `<rtsp-url-30>`, or `<rtsp-url-60>`. Set each entry to an RTSP URL from `Prepare the Input`.
- `input.width` and `input.height` hold 1280 and 720. `input.fps` holds 30 in `config.yaml`, 20 in `config-30x720p20fps.yaml`, and 10 in `config-60x720p10fps.yaml`. If your streams have another size or rate, set these keys to it. The card cannot reach the streams to read these values, so 0 does not work here.
- If the run fails with `[host] failed: ... not-negotiated` on every start, a stream's frame size or frame rate differs from `input.width`, `input.height`, and `input.fps`. Set them to the stream's values.
- `output.insight.host` holds `<insight-host-ip>`. Set it to the address of the Insight host as the host PC reaches it.
- `output.insight.video_port_base` holds `9000`, and `output.insight.metadata_port_base` holds `9100`. Set them to the video and metadata ports of Insight channel 0, from the `videoUDP` and `metadataUDP` ranges that `neat --json` reports. Stream `i`, counted from 0, sends to each port plus `i`, so it shows on channel `i`. To start at another channel, add the channel's number to both ports.
- If a channel shows no video or no boxes, check `output.insight.host` and the stream's two ports against the ports that Insight listens on.
- If the host's final line shows `metadata_dropped` above 0, the host's send buffer or result queue was full and those boxes did not reach Insight. The run went on without them.
- `app.card_id` holds 0. If the host has more than one card, set it to the number of the card you use.
- If `CmaFree` in the card's `/proc/meminfo` nears zero, lower `input.decoder_buffers` or `input.pcie.pool_size`.

## Run

From the root of the Apps source checkout on the host, start both programs:

```bash
APP_DIR=examples/object-detection/pcie-high-density-multi-stream-object-detector
./${APP_DIR}/run.sh --config ${APP_DIR}/src/common/config.local.yaml
```

The launcher copies the config to the card. It starts the card program at `${APP_DIR}/src/cpp/pre-built/pcie-high-density-multi-stream-object-detector` under `prebuilt-apps/` on the card and waits for its graph. Then it starts the host program that `Prepare the Host Application` built in `build-host-pcie`. It reaches the card as `sima@10.0.0.2` with the key `~/.ssh/sima_neat_pcie_ed25519`. To use another address, user, key, or program path, see `./${APP_DIR}/run.sh --help`. The run goes on until you stop it. Press `Ctrl-C` once. The launcher stops the host program first and the card program second.

An error from the card names the card's copy of the config. Fix the file you passed to `run.sh`, and run it again. The launcher keeps the card program's log. Read it from the host:

```bash
ssh -i ~/.ssh/sima_neat_pcie_ed25519 sima@10.0.0.2 tail -n 100 tmp/pcie-high-density/card.log
```

- If the run fails with `[host] failed: stream <i> stopped returning results for <seconds> s`, the card returned no result for that stream while it had frames to process, and the launcher stops. A card in this state does not recover. Reboot the card before the next session.
- If the host prints `[host] teardown did not finish within 10 s, exiting without waiting for the card`, the card stopped answering. Reboot the card before the next session.
- If the launcher prints `The previous session did not stop cleanly`, a previous session had to kill the card program, which can leave the card's PCIe endpoint in a state that makes later sessions stall or crash the card. Reboot the card.
- If the 60-stream profile fails right after a start, with `[host] failed: ... not-negotiated` or with `stream <i> stopped returning results` after 60 s, while the card's kernel log shows `Ran out of output buffers`, start the launcher again.
- If the host's kernel log shows `SoC Kernel Crashed` and the host has no `veth-simaai` interface, power-cycle the host to recover the card. The card keeps its previous kernel log, which `journalctl -b -1 -k` shows on the card.

## Expected Result

Insight shows one channel per `input.source` entry, from the channel that `output.insight.video_port_base` and `output.insight.metadata_port_base` select. Each channel shows that stream's video with a box and a class label on each detected object. When you stop the run, the host prints `[host] final frames_received=<n> frames_admitted=<n> frames_dropped=<n> frames_without_result=<n> results_matched=<n> metadata_sent=<n> metadata_dropped=<n>`, summed over all streams, and `results_matched` is above 0.

## Performance

Measured with `yolo26n` (`w8a8`) on a Modalix PCIe Card with the MLA at 1 GHz, Platform 3.0.1, one 720p H.264 source repeated across every stream. Results are the detection messages Insight received per second, counted from its ingest statistics over 60 s after a 25 s warm-up:

| Profile | Results per second | Per stream | Card memory in use (CMA) |
| --- | ---: | --- | ---: |
| 20 × 720p30 | 599.9 | 29.99 to 30.02 | 0.6 GB |
| 30 × 720p20 | 600.1 | 19.99 to 20.01 | 1.3 GB |
| 60 × 720p10 | 596.8 | 9.95 to 9.96 | 1.6 GB |
