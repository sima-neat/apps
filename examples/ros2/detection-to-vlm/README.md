# ROS 2 Detection to VLM

## Metadata

| Field | Value |
| --- | --- |
| Category | ros2 |
| Difficulty | Intermediate |
| Tags | ros2, object-detection, yolo26, vlm, rtsp, insight |
| Languages | Python |
| Status | experimental |
| Binary Name | detection-to-vlm |
| Model | yolo26m (w16a16) + Qwen3-VL-2B-Instruct-GPTQ-a16w4 |

## Concept

Detects objects in one RTSP stream with YOLO26 in one ROS 2 node, and describes a detected person with a vision-language model in a second node.

![detection-to-vlm graph topology](../../../portal/assets/examples/ros2/detection-to-vlm/topology.svg)

The two models run at very different speeds. The detector keeps up with the camera, and the vision-language model (VLM) needs far longer for one answer. Each model therefore has its own ROS 2 node, in its own process:

- `detector_node.py` decodes the stream and detects objects in one Neat graph, so full frames never cross ROS. It sends the camera's video to Insight without encoding it again. ROS carries each frame's detections as text and, at most every `app.crop_interval_seconds`, one crop of the best person.
- `vlm_node.py` receives the crop, runs the VLM inside the subscription callback, and publishes the description.

Neither node starts a thread of its own. The crop topic keeps one message, so a crop that arrives while the VLM runs waits in ROS, and a newer crop replaces it. The VLM therefore always continues with the newest crop. The two models share the accelerator (MLA), so a description can cost detection rate on a faster stream.

| Topic | Type | Quality of service | Content |
| --- | --- | --- | --- |
| `detections` | `std_msgs/String` | reliable, last 10, volatile | One JSON object per detected frame: the message Insight receives, with a ROS header in front |
| `crop` | `sensor_msgs/Image`, `bgr8` | reliable, last 1, transient local | The highest-score box of `app.crop_label`, with a small margin |
| `description` | `std_msgs/String` | reliable, last 1, transient local | A JSON object with the VLM's `description` of one crop |

- **Quality of service.** Reliable means that ROS sends a lost message again, and best effort means that it does not. `detections` is a stream, so a late subscriber needs no old boxes. A reliable publisher serves both reliable and best effort subscribers. The crop and its description change only every few seconds, so their topics are transient local: ROS gives the last message to a subscriber that starts later, such as a VLM node that is still loading its model.
- **Header.** The detector gives a frame's detections and crop one header, and the VLM node copies the crop's header to the description. A subscriber finds the box that a description belongs to by the equal `header.stamp`. The stamp is ROS time when the frame leaves Neat, so it is slightly later than the capture. The stream's own time stays in `timestamp` and `pts_ns`, which Insight uses to match the boxes with the video.
- **Cost of a crop.** The detector copies and converts a frame only when a crop is due. From all other frames it reads only the boxes. ROS then copies the crop, not the full frame.
- **Start order.** A VLM takes all the accelerator memory it finds and puts the rest of the model elsewhere, which YOLO26 cannot do. The launch file therefore starts the VLM node when the detector prints `detector ready`, after its first frame.
- **No parameters on the detector.** The detector pulls from Neat in its own loop and never spins. It therefore offers no parameter services, because they would never answer.

For descriptions of every tracked object in Insight, without ROS, see [tracked-object-describer](../../genai/tracked-object-describer/README.md).

## Preview

![Detection to VLM preview](../../../portal/assets/examples/ros2/detection-to-vlm/image.png)

## Prerequisites

- A Modalix DevKit with 8 GB of memory or more, on which both default models fit together.
- `sima-cli` ([documentation](https://developer.sima.ai/software/tools/sima-cli/)) 2.1.20 or newer on the Modalix DevKit.
- ROS 2 Jazzy from SiMa on the DevKit, in `/usr/local/ros2`. Install it with `sima-cli neat install ros2@v3.0.0`.
- An [Insight](https://developer.sima.ai/software/tools/insight/) host that the DevKit can reach.
- An H.264 or H.265 RTSP stream that shows people.

## Install Apps

Install on the Modalix DevKit, or under `/workspace` in a Neat SDK container paired with it. Only the example itself must run on the DevKit. `sima-cli neat install apps` also offers to install the compatible Neat Library and Insight, and skips them when they are up to date. To keep the Neat Library and Insight you have without being asked, run the install as `NEAT_APPS_SKIP_DEPENDENCIES=1 sima-cli neat install apps`. See [Install Apps](https://github.com/sima-neat/apps/blob/main/README.md#install-apps).

Install the latest Neat Apps runtime and enter the installed bundle:

```bash
sima-cli neat install apps
cd prebuilt-apps
APP_DIR=examples/ros2/detection-to-vlm
```

Run the remaining commands from `prebuilt-apps/`. The example needs no `colcon` build.

## Prepare the Model

The detector is `yolo26m` from the [model browser](https://developer.sima.ai/models/), variant `w16a16`. Download it and unpack it:

```bash
sima-cli models download --id yolo26m --variant w16a16
unzip -o models/yolo26m/w16a16/yolo26m_w16a16_default.zip -d models/yolo26m/w16a16
```

`unzip` puts the model package, `models/yolo26m/w16a16/yolo26m_w16a16_mpk.tar.gz`, next to the ZIP file. The shipped `model.path` already names it.

## Prepare the VLM

The VLM is `Qwen3-VL-2B-Instruct-GPTQ-a16w4`, a model that takes an image and text together. The DevKit does not ship a Hugging Face client, so install one into the Neat Python environment first:

```bash
source ~/pyneat/bin/activate
pip install huggingface_hub
```

Then download the model onto the DevKit. It takes about 3 GB:

```bash
hf download simaai/Qwen3-VL-2B-Instruct-GPTQ-a16w4 \
  --local-dir models/Qwen3-VL-2B-Instruct-GPTQ-a16w4
```

On `huggingface_hub` older than 0.34, that command is `huggingface-cli download` with the same arguments. The shipped `genai.model_dir` already names this directory. If you download to another drive, or use another LLiMa model that accepts an image, set `genai.model_dir`.

## Prepare Insight

[Insight](https://developer.sima.ai/software/tools/insight/) hosts the input stream and shows the video with the boxes. In the Insight Web UI, install `person_gym_bike/1080p30/1080p30_h264.mp4` from the catalog, start it at 30 FPS, and copy its RTSP URL into `input.source`. Use a host and port that the DevKit can reach, not `localhost`.

## Configure

Open `${APP_DIR}/src/common/config.yaml`. Both nodes read it.

- `input.source`: the RTSP URL of the stream.
- `input.codec`: `h264` or `h265`.
- `output.insight.host`: the machine that runs Insight.
- `genai.model_dir`: the directory the VLM was downloaded to.
- `app.crop_label`: the class to crop and describe, a label from `model.labels`. For a class other than `person`, change the two prompts under `genai` too.
- `app.crop_interval_seconds`: the shortest time between two crops.

## Run

Source ROS 2 first and the Neat environment second, then start both nodes:

```bash
source /usr/local/ros2/setup.bash
source ~/pyneat/bin/activate
pip install -r ${APP_DIR}/src/python/requirements.txt
ros2 launch ${APP_DIR}/src/python/app.launch.py
```

To use another config file, add `config:=<path>`. A relative `model.path` starts at that file.

Read the results in a second terminal. The second command names the quality of service of `description`, so it prints the last description at once instead of waiting for the next one. Stop the last two commands with `Ctrl-C`:

```bash
source /usr/local/ros2/setup.bash
ros2 topic echo /detections --once --full-length --field data
ros2 topic echo /description std_msgs/msg/String --full-length --field data \
  --qos-reliability reliable --qos-durability transient_local
ros2 topic hz /detections
```

Stop the example with `Ctrl-C`. The VLM node finishes and publishes the description in progress before it stops. `genai.max_tokens` limits how long that takes, and the launch file waits 30 seconds before it sends `SIGTERM` and 10 more before it kills a node. If one node stops, the launch file stops the other. Do not stop `ros2 launch` with a plain `kill`, because its nodes then keep running.

To run the nodes separately, start each one in its own terminal with ROS 2 and the Neat environment sourced. Start the VLM node after the detector prints `detector ready`:

```bash
python3 ${APP_DIR}/src/python/detector_node.py --config ${APP_DIR}/src/common/config.yaml
python3 ${APP_DIR}/src/python/vlm_node.py --config ${APP_DIR}/src/common/config.yaml
```

## Expected Result

Each node prints a line when it starts, and the VLM node prints each description. The last two lines appear when you stop the example. `ros2 launch` puts the node's name in front of each line:

```text
[detector_node-1] stream=1920x1080@30 insight=<insight-host-ip> video=9000 metadata=9100
[detector_node-1] detector ready
[vlm_node-2] genai=models/Qwen3-VL-2B-Instruct-GPTQ-a16w4
[vlm_node-2] described in <seconds> s: <description>
[detector_node-1] frames=<frames> crops=<crops>
[vlm_node-2] described=<descriptions>
```

`described` can be lower than `crops`, because a newer crop replaces one that still waits.

A `detections` message holds one JSON object of this form, on one line. `bbox` is `[x, y, width, height]` in frame pixels:

```json
{
  "header": {"stamp": {"sec": 1767225600, "nanosec": 250000000}, "frame_id": "camera"},
  "type": "object-detection",
  "timestamp": 4000,
  "frame_id": "120",
  "stream_id": "<stream-id>",
  "stream_index": 0,
  "pts_ns": 4000000000,
  "dts_ns": -1,
  "duration_ns": 33333333,
  "input_seq": 101,
  "orig_input_seq": 101,
  "data": {
    "objects": [
      {"id": "obj_1", "label": "person", "confidence": 0.87, "bbox": [412.0, 233.0, 96.0, 258.0]}
    ]
  }
}
```

The `description` message for that frame's crop has the same header:

```json
{
  "header": {"stamp": {"sec": 1767225600, "nanosec": 250000000}, "frame_id": "camera"},
  "description": "<description>"
}
```

Insight shows the video on channel 0 with a box, a label, and a score on each detected object.

## Performance

On a DevKit with 8 GB and the accelerator (MLA) at 1 GHz, `detections` kept the stream's rate, also while the VLM wrote: 25 messages per second at 1280×720 and 30 at 1920×1080. A description took 1.0 to 1.3 seconds. With the larger `Qwen3-VL-4B-Instruct-Autoround-a16w4` it took 2.2 to 2.5 seconds, and that model left almost no accelerator memory free on the 8 GB DevKit.

## Troubleshooting

- `ModuleNotFoundError: No module named 'rclpy'`: ROS 2 is not sourced in this terminal. Run `source /usr/local/ros2/setup.bash`.
- `ModuleNotFoundError: No module named 'pyneat'`: the Neat environment is not active. Run `source ~/pyneat/bin/activate` after sourcing ROS 2.
- `config.yaml has unset values`: set each key the message lists.
- `genai.model_dir is not a directory`: run the launch command from `prebuilt-apps/`, or set `genai.model_dir` to an absolute path.
- `Unable to allocate direct MLA output arena`: another process, such as a VLM that started first, holds the accelerator memory. Stop it and start the example again.
- `genai.model_dir needs a model that accepts images`: the directory holds a text-only model. Download a vision-language model.
- `failed to probe RTSP frame size: <url>`: the DevKit cannot reach the stream, or the stream does not report its size. For a stream the DevKit can reach, set `input.width` and `input.height`.
- `ros2 topic echo` prints nothing: compare `ROS_DOMAIN_ID` in both terminals. For `description`, also check that the video shows a person.
- `no description: <message>`: the VLM failed on one crop, and the message is its error. The node continues with the next crop.
- The detection rate falls while descriptions appear: raise `app.crop_interval_seconds`.

## Source Files

- Detector node: `src/python/detector_node.py`
- VLM node: `src/python/vlm_node.py`
- Launch file: `src/python/app.launch.py`
- Choice of the crop: `src/python/utils/crop_picker.py`
- Config of both nodes: `src/common/config.yaml`
- Class labels: `support/labels/coco80.txt` in `prebuilt-apps/`
- Helpers shared with other examples: `support/python/sima_examples/` in `prebuilt-apps/`

## Development From Source

To modify or test this example, use the [Apps contributor workflow](https://github.com/sima-neat/apps/blob/main/CONTRIBUTING.md). The CI DevKits have no ROS 2, so run its end-to-end test by hand on a DevKit that has it.
