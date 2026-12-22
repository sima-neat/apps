# ROS 2 High-Density Detector

## Metadata

| Field | Value |
| --- | --- |
| Category | ros2 |
| Difficulty | Advanced |
| Tags | ros2, object-detection, rtsp, multistream, high-density, insight, yolo26 |
| Languages | Python |
| Status | experimental |
| Binary Name | high-density-detector |
| Model | yolo26n (w8a8) |

## Concept

Runs one YOLO26 detector across 20, 30, or 60 RTSP streams in one ROS 2 node, and publishes each stream's detections on its own ROS topic.

![high-density-detector graph topology](../../../portal/assets/examples/ros2/high-density-detector/topology.svg)

Neat reads the cameras itself, and no frame ever enters ROS. ROS carries only the detections, as small JSON messages. The frame rate of this example is therefore the rate of the Neat graph, not the rate at which ROS transports images.

One process and one thread do all the work. `main.py` pulls each result from the graph, decodes its boxes, and serializes them once. It sends that text to Insight, and publishes the same text with a ROS header in front.

| Topic | Type | Content |
| --- | --- | --- |
| `/stream<i>/detections`, one per stream from `/stream0/detections` | `std_msgs/String` | One JSON object per detected frame of `input.source` entry `i` |

- **Header.** `header.stamp` is ROS time when the result leaves Neat, so a robot can compare it with its other sensors. It is slightly later than the capture. `header.frame_id` is `stream<i>`. `timestamp` and `pts_ns` keep the stream's own time, which Insight uses to match the boxes with the video.
- **Quality of service.** Each topic uses ROS's default: reliable, keeping the last 10 results. Reliable means that ROS sends a lost message again, and best effort means that it does not. A subscriber with the default settings receives it, and so does a best effort subscriber. A best effort publisher would send nothing to a default subscriber. ROS replaces the oldest of the 10 results with the newest, so a slow subscriber misses old results.
- **No subscriber, no cost.** The node asks each publisher for its subscriber count and builds no ROS message for a topic that nobody reads.
- **No parameters.** The node only publishes and never spins. It has no parameter services, and it does not follow a simulated clock. `config.yaml` holds every setting.

If you do not need ROS, use the native example, [high-density-multi-stream-object-detector](../../object-detection/high-density-multi-stream-object-detector/README.md). It builds the same graph from the same config keys, in C++ and Python. Its Concept explains the queue and in-flight settings of the three profiles. Compare the two `main.py` files to see what ROS adds.

## Preview

![ROS 2 high-density detector in Insight](../../../portal/assets/examples/ros2/high-density-detector/image.png)

## Prerequisites

- A Modalix DevKit compatible with the selected Apps release.
- ROS 2 Jazzy from SiMa on the DevKit, in `/usr/local/ros2`. Install it with `sima-cli neat install ros2@v3.0.0`.
- An [Insight](https://developer.sima.ai/software/tools/insight/) host that the DevKit can reach.
- 20, 30, or 60 H.264 or H.265 RTSP streams of 1280×720 without B-frames, at the frame rate of the selected profile. One stream may repeat.
- `sima-cli` 2.1.20 or newer, to download the model.

## Install Apps

Install on the Modalix DevKit, or under `/workspace` in a Neat SDK container paired with it. Only the example itself must run on the DevKit. `sima-cli neat install apps` also offers to install the compatible Neat Library and Insight, and skips them when they are up to date. To keep the Neat Library and Insight you have without being asked, run the install as `NEAT_APPS_SKIP_DEPENDENCIES=1 sima-cli neat install apps`. See [Install Apps](https://github.com/sima-neat/apps/blob/main/README.md#install-apps).

Install the latest Neat Apps runtime and enter the installed bundle:

```bash
sima-cli neat install apps
cd prebuilt-apps
APP_DIR=examples/ros2/high-density-detector
```

Run the remaining commands from `prebuilt-apps/`. The example needs no `colcon` build.

## Prepare the Model

The application uses `yolo26n` from the [model browser](https://developer.sima.ai/models/), variant `w8a8`. Download it and unpack it:

```bash
sima-cli models download --id yolo26n --variant w8a8
unzip -o models/yolo26n/w8a8/yolo26n_w8a8_default.zip -d models/yolo26n/w8a8
```

Print the absolute path of the model package, which `model.path` needs:

```bash
echo "$(pwd)/models/yolo26n/w8a8/yolo26n_w8a8_mpk.tar.gz"
```

## Prepare Insight

[Insight](https://developer.sima.ai/software/tools/insight/) can host the input streams, and it shows the video with the boxes. In the Insight Web UI, install the catalog video of the profile you want to run, start it at the profile's frame rate, and copy its RTSP URL. Every entry of `input.source` may hold the same URL. Use a host and port that the DevKit can reach, not `localhost`.

| Streams | Catalog video | Start at |
| ---: | --- | ---: |
| 20 | `sj_highway/720p30/720p30_h264.mp4` | 30 FPS |
| 30 | `sj_highway/720p20/720p20_h264.mp4` | 20 FPS |
| 60 | `sj_highway/720p10/720p10_h264.mp4` | 10 FPS |

## Configure

Choose one profile under `${APP_DIR}/src/common/`:

| Config | Streams | Source FPS |
| --- | ---: | --- |
| `config.yaml` | 20 | 30 or 29.97, read from each stream |
| `config-30x720p20fps.yaml` | 30 | 20 |
| `config-60x720p10fps.yaml` | 60 | 10 |

Edit these keys in it:

- `model.path`: the path printed in Prepare the Model. A relative path starts at the config file.
- `input.source`: one RTSP URL per stream. The list may be shorter or longer than the profile's.
- `input.codec`: `h264` or `h265`.
- `output.insight.host`: the machine that runs Insight. Stream `i` uses video port `9000 + i` and metadata port `9100 + i`.

## Run

Source ROS 2 first and the Neat environment second, then start the node:

```bash
source /usr/local/ros2/setup.bash
source ~/pyneat/bin/activate
pip install -r ${APP_DIR}/src/python/requirements.txt
python3 ${APP_DIR}/src/python/main.py --config ${APP_DIR}/src/common/config.yaml
```

For another profile, name its config file in the last command. Stop the node with `Ctrl-C`.

ROS arguments follow the example's own. This command puts every topic under `/front`, such as `/front/stream0/detections`:

```bash
python3 ${APP_DIR}/src/python/main.py --config ${APP_DIR}/src/common/config.yaml \
  --ros-args -r __ns:=/front
```

Read the detections in a second terminal, where ROS 2 is sourced too:

```bash
source /usr/local/ros2/setup.bash
ros2 topic list
ros2 topic echo /stream0/detections --once --full-length --field data
ros2 topic hz /stream0/detections
```

Stop the last command with `Ctrl-C`.

## Expected Result

The node prints one line when the graph is ready to start:

```text
streams=20 insight=<insight-host-ip> video_ports=9000+ metadata_ports=9100+
```

`ros2 topic list` shows one `/stream<i>/detections` per stream. Each message holds one JSON object of this form, on one line:

```json
{
  "header": {"stamp": {"sec": 1767225600, "nanosec": 250000000}, "frame_id": "stream0"},
  "type": "object-detection",
  "timestamp": 4000,
  "frame_id": "120",
  "stream_id": "stream0",
  "stream_index": 0,
  "pts_ns": 4000000000,
  "dts_ns": -1,
  "duration_ns": 33333333,
  "input_seq": -1,
  "orig_input_seq": -1,
  "data": {
    "objects": [
      {"id": "obj_1", "label": "car", "confidence": 0.87, "bbox": [412.0, 233.0, 96.0, 58.0]}
    ]
  }
}
```

`bbox` is `[x, y, width, height]` in frame pixels. A frame without objects has an empty `objects` list. In Insight, each channel shows its stream's video with the same boxes.

## Performance

Every profile kept up with its streams on a DevKit with 8 GB and the accelerator (MLA) at 1 GHz. The table counts the detection messages, one per frame, that reached Insight's ports in 25 seconds, over all streams of the profile's catalog video:

| Profile | Frames sent per second | Messages per second | CPU without a ROS subscriber | CPU with one on every topic |
| --- | ---: | ---: | ---: | ---: |
| 20 streams at 30 FPS | 600 | at least 600 | 510% | 590% |
| 30 streams at 20 FPS | 600 | at least 598 | 475% | 540% |
| 60 streams at 10 FPS | 600 | at least 600 | 590% | 660% |

100% is one CPU core, and the DevKit has eight. The rates hold with and without subscribers, and the subscribers received every message. The native example gave the same rates with the same CPU use, so ROS costs little here, because a message holds only the boxes.

With 28 streams at 30 FPS, more than the model can process, the node sent 655 messages per second without a ROS subscriber and 644 with one on every topic. Subscribe only to the streams you need.

## Troubleshooting

- `ModuleNotFoundError: No module named 'rclpy'`: ROS 2 is not sourced in this terminal. Run `source /usr/local/ros2/setup.bash`.
- `ros2 topic list` shows no detections topic: the two terminals use different values of `ROS_DOMAIN_ID`, or the node is still starting.
- `config.yaml has unset values`: set each key the message lists.
- `ModelPack: invalid_archive: archive path does not exist`: `model.path` is relative to the config file. Use the absolute path printed in Prepare the Model.
- `failed to probe RTSP frame size: <url>` or `failed to probe RTSP frame rate: <url>`: the DevKit cannot reach the stream, or the stream does not report the value. For a stream the DevKit can reach, set the value the message names.
- `[misconfig.media_caps]` with `rtspsrc`: the stream declares another frame rate than `input.fps`, or none. Start the video at the profile's frame rate. Set `input.fps` to 0 to use the rate each stream declares.
- `every input.source stream needs the same frame size`: use streams of one size, because they share one model.

## Source Files

- ROS 2 node: `src/python/main.py`
- Default 20-stream profile: `src/common/config.yaml`
- 30-stream profile: `src/common/config-30x720p20fps.yaml`
- 60-stream profile: `src/common/config-60x720p10fps.yaml`
- Class labels: `support/labels/coco80.txt` in `prebuilt-apps/`
- Helpers shared with other examples: `support/python/sima_examples/` in `prebuilt-apps/`

## Development From Source

To modify or test this example, use the [Apps contributor workflow](https://github.com/sima-neat/apps/blob/main/CONTRIBUTING.md). The CI DevKits have no ROS 2, so run its end-to-end test by hand on a DevKit that has it.
