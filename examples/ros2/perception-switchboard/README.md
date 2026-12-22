# ROS 2 Perception Switchboard

## Metadata

| Field | Value |
| --- | --- |
| Category | ros2 |
| Difficulty | Advanced |
| Tags | ros2, instance-segmentation, depth-estimation, vlm, yolo26, rtsp, insight |
| Languages | Python |
| Status | experimental |
| Binary Name | perception-switchboard |
| Model | yolo26m_seg (w16a16) + depth_anything_3_small_1view_280x504 (w8a16) + Qwen3-VL-2B-Instruct-GPTQ-a16w4 |

## Concept

Feeds one ROS 2 camera topic to three models on one DevKit: segmentation, depth, and a vision-language model. Segmentation and depth switch on and off while the application runs.

![perception-switchboard graph topology](../../../portal/assets/examples/ros2/perception-switchboard/topology.svg)

Use this example when your robot already has a ROS camera driver, or when several nodes need the same images. Each node is its own process with one thread:

- `camera_node.py` decodes one RTSP stream with Neat and publishes its frames. It stands in for a camera driver, and `image_topic` replaces it with yours.
- `yolo_node.py` finds the outline of each object with YOLO26. It is on at the start.
- `depth_node.py` estimates depth with Depth Anything 3. It is on standby at the start.
- `vlm_node.py` answers questions about the newest image with a vision-language model (VLM). It runs its model only when a question arrives.

| Topic | Type | Quality of service | Content |
| --- | --- | --- | --- |
| `image` | `sensor_msgs/Image`, `bgr8` or `rgb8` | reliable, last 1 | The camera's frames |
| `yolo/segments` | `std_msgs/String` | reliable, last 10 | One JSON object per processed image, with each object's label, box, and outline |
| `depth/image` | `sensor_msgs/Image`, `32FC1` | reliable, last 1 | Relative depth, 504×280 |
| `question` | `std_msgs/String` | reliable, last 1 | Your question, as plain text |
| `answer` | `std_msgs/String` | reliable, last 1, transient local | A JSON object with the question and the VLM's `text` |

- **What crosses ROS.** Full `bgr8` frames cross ROS, about 2.8 MB each at 1280×720 and 6.2 MB at 1920×1080. ROS copies each frame when the camera node publishes it, and again in each subscriber. This is why the example uses one camera at a modest rate. For many cameras, keep the frames inside Neat and publish only the results, as [high-density-detector](../high-density-detector/README.md) does.
- **Every camera driver.** The model nodes subscribe to `image` with best effort, so they receive from a reliable and from a best effort driver. Best effort means that ROS does not send a lost message again, so a lost image is skipped and the next one follows.
- **Newest image only.** Each model runs inside its subscription callback. The images that arrive meanwhile wait in a queue of one, where a newer image replaces an older one. A slow model therefore skips images instead of falling behind.
- **Standby.** The parameter `enabled` of `/yolo` and `/depth` switches the node. On standby, the node has no image subscription, so it copies no frames and runs no model. The model stays loaded, so the node keeps its memory and switches on again without a new load.
- **Header.** Each result carries the header of the image it describes, unchanged. Two results with an equal `header.stamp` describe the same image.
- **Start order.** A VLM takes all the accelerator memory it finds and puts the rest of the model elsewhere, which the other two models cannot do. Each of them therefore runs once on a blank image while it starts, also on standby, which reserves its memory. The launch file starts the segmentation, depth, and VLM nodes one after another, each when the one before prints that it is ready. All three are ready after about 40 seconds.
- **Depth is not in meters.** `depth/image` holds relative depth: a larger value is farther away, and the scale can differ between images. It covers the center of the image at the model's 504×280 size, so a camera that is not 16:9 loses its edges.
- **Answers.** The VLM node takes the newest image when it starts on a question. One further question waits during an answer, and a newer one replaces it. `answer` is transient local, so ROS also gives the last answer to a subscriber that starts later.

The three models share the accelerator (MLA), so each active model can slow the others.

## Preview

![Perception switchboard preview](../../../portal/assets/examples/ros2/perception-switchboard/image.png)

## Prerequisites

- A Modalix DevKit with 8 GB of memory or more. The three models stay loaded together.
- `sima-cli` ([documentation](https://developer.sima.ai/software/tools/sima-cli/)) 2.1.20 or newer on the Modalix DevKit.
- ROS 2 Jazzy from SiMa on the DevKit, in `/usr/local/ros2`. Install it with `sima-cli neat install ros2@v3.0.0`.
- An [Insight](https://developer.sima.ai/software/tools/insight/) host that the DevKit can reach.
- An H.264 or H.265 RTSP stream, or a ROS camera driver that publishes `bgr8` or `rgb8` images of one constant size. Images can be up to 1920 pixels wide and 1080 high, so a portrait 1080×1920 image is too tall.

## Install Apps

Install on the Modalix DevKit, or under `/workspace` in a Neat SDK container paired with it. Only the example itself must run on the DevKit. `sima-cli neat install apps` also offers to install the compatible Neat Library and Insight, and skips them when they are up to date. To keep the Neat Library and Insight you have without being asked, run the install as `NEAT_APPS_SKIP_DEPENDENCIES=1 sima-cli neat install apps`. See [Install Apps](https://github.com/sima-neat/apps/blob/main/README.md#install-apps).

Install the latest Neat Apps runtime and enter the installed bundle:

```bash
sima-cli neat install apps
cd prebuilt-apps
APP_DIR=examples/ros2/perception-switchboard
```

Run the remaining commands from `prebuilt-apps/`. The example needs no `colcon` build.

## Prepare the Model

Both models come from the [model browser](https://developer.sima.ai/models/): `yolo26m_seg`, variant `w16a16`, and `depth_anything_3_small_1view_280x504`, variant `w8a16`. Download and unpack them:

```bash
sima-cli models download --id yolo26m_seg --variant w16a16
unzip -o models/yolo26m_seg/w16a16/yolo26m_seg_w16a16_default.zip -d models/yolo26m_seg/w16a16
sima-cli models download --id depth_anything_3_small_1view_280x504 --variant w8a16
unzip -o models/depth_anything_3_small_1view_280x504/w8a16/depth_anything_3_small_1view_280x504_w8a16_default.zip \
  -d models/depth_anything_3_small_1view_280x504/w8a16
```

`unzip` puts each model package, a `.tar.gz` file, next to its ZIP file. The two `path` values under `model` already name them.

## Prepare the VLM

The VLM is `Qwen3-VL-2B-Instruct-GPTQ-a16w4`, a model that takes an image and text together. The DevKit does not ship a Hugging Face client, so install one into the Neat Python environment first:

```bash
source ~/pyneat/bin/activate
pip install huggingface_hub
```

Then download the model onto the DevKit:

```bash
hf download simaai/Qwen3-VL-2B-Instruct-GPTQ-a16w4 \
  --local-dir models/Qwen3-VL-2B-Instruct-GPTQ-a16w4
```

On `huggingface_hub` older than 0.34, that command is `huggingface-cli download` with the same arguments. The shipped `genai.model_dir` already names this directory. If you download to another drive, or use another LLiMa model that accepts an image, set `genai.model_dir`.

## Prepare Insight

[Insight](https://developer.sima.ai/software/tools/insight/) hosts the input stream and shows the two views. In the Insight Web UI, install `parking_garage_cars/1080p30/1080p30_h264.mp4` from the catalog, start it at 10 FPS, and copy its RTSP URL into `input.source`. Use a host and port that the DevKit can reach, not `localhost`.

With your own camera driver, you need Insight only for the views.

## Configure

Open `${APP_DIR}/src/common/config.yaml`. All four nodes read it.

- `input.source`: the RTSP URL of the stream. Only `camera_node.py` reads it, so leave it unset when you use `image_topic`.
- `input.codec`: `h264` or `h265`.
- `output.insight.host`: the machine that runs Insight.
- `inference.min_score`: the lowest score of a published object.
- `genai.model_dir`: the directory the VLM was downloaded to.
- `genai.max_tokens`: the longest answer, in tokens.

## Run

Source ROS 2 first and the Neat environment second, then start the application:

```bash
source /usr/local/ros2/setup.bash
source ~/pyneat/bin/activate
pip install -r ${APP_DIR}/src/python/requirements.txt
ros2 launch ${APP_DIR}/src/python/app.launch.py
```

To use another config file, add `config:=<path>`. A relative `path` under `model` starts at that file.

To use your own camera driver instead of `camera_node.py`, name its image topic:

```bash
ros2 launch ${APP_DIR}/src/python/app.launch.py image_topic:=/camera/image_raw
```

Control the application from a second terminal, after the node you address has printed that it is ready. Switch the models:

```bash
source /usr/local/ros2/setup.bash
ros2 param set /depth enabled true
ros2 param set /yolo enabled false
ros2 param set /yolo enabled true
```

`ros2 param set` returns when the node has finished the image it is busy with.

Ask a question, and read the answer. The second command names the quality of service of `answer`, so it prints the last answer even when that answer came before the command. It then waits for the next answer until you press `Ctrl-C`:

```bash
ros2 topic pub --once /question std_msgs/msg/String "{data: 'What is in front of the camera?'}"
ros2 topic echo /answer std_msgs/msg/String --full-length --field data \
  --qos-reliability reliable --qos-durability transient_local
```

Read the other results. A node on standby publishes nothing, so each command needs its model enabled:

```bash
ros2 topic echo /yolo/segments --once --full-length --field data
ros2 topic hz /depth/image
```

Stop the application with `Ctrl-C`. The VLM node finishes and publishes the answer in progress before it stops. `genai.max_tokens` limits how long that takes, and the launch file waits 30 seconds before it sends `SIGTERM` and 10 more before it kills a node. If one node stops, the launch file stops the others. Do not stop `ros2 launch` with a plain `kill`, because its nodes then keep running.

## Expected Result

Each node prints a line when it starts, when you switch it, and when it stops. `ros2 launch` puts the node's name in front of each line:

```text
[camera_node-2] camera ready: 1920x1080@10
[yolo_node-1] yolo enabled
[yolo_node-1] yolo ready
[depth_node-3] depth on standby
[depth_node-3] depth ready
[vlm_node-4] vlm ready: models/Qwen3-VL-2B-Instruct-GPTQ-a16w4
[depth_node-3] depth enabled
[vlm_node-4] answered in <seconds> s: <answer>
[yolo_node-1] yolo stopped: <images> images segmented
[depth_node-3] depth stopped: <images> images processed
[vlm_node-4] vlm stopped: <questions> questions answered
[camera_node-2] camera stopped: <images> images published
```

Insight shows the camera's images with an outline, a label, and a score on each object on channel 0. Channel 1 shows the depth in color, nearer brighter, after you enable `/depth`. A view stops at its last image while its node is on standby.

A `yolo/segments` message holds one JSON object of this form, on one line. `bbox` is `[x, y, width, height]`, and `mask` lists the corners of the outline, all in image pixels:

```json
{
  "header": {"stamp": {"sec": 1767225600, "nanosec": 250000000}, "frame_id": "camera"},
  "segments": [
    {
      "id": "seg_1",
      "label": "car",
      "confidence": 0.87,
      "bbox": [412, 233, 96, 58],
      "mask_format": "polygon",
      "mask": [[414, 240], [505, 236], [507, 288], [416, 290]]
    }
  ]
}
```

An `answer` message has the header of the image it describes:

```json
{
  "header": {"stamp": {"sec": 1767225600, "nanosec": 250000000}, "frame_id": "camera"},
  "question": "What is in front of the camera?",
  "text": "<answer>"
}
```

## Performance

These are images per second that a node received over ROS and processed, on a DevKit with 8 GB and the accelerator (MLA) at 1 GHz. The stream showed an office with about 16 objects, and more objects take more time per image:

| Stream | Segmentation alone | Depth alone | Segmentation and depth together |
| --- | ---: | ---: | --- |
| 1920×1080 at 10 FPS | 10.0 | 10.0 | 10.0 and 10.0 |
| 1280×720 at 25 FPS | 17.5 | 22.4 | 16.4 and 18.1 |
| 1920×1080 at 30 FPS | 14.7 | 17.6 | 14.2 and 15.9 |

A result arrives about 0.1 seconds after its image was published. With all three models active on the 10 FPS stream, an answer of a few words took 0.7 seconds and one of several sentences 3.7 seconds. Segmentation and depth kept at least 93% of their rate meanwhile.

## Troubleshooting

- `ModuleNotFoundError: No module named 'rclpy'`: ROS 2 is not sourced in this terminal. Run `source /usr/local/ros2/setup.bash`.
- `ModuleNotFoundError: No module named 'pyneat'`: the Neat environment is not active. Run `source ~/pyneat/bin/activate` after sourcing ROS 2.
- `config.yaml has unset values`: set each key the message lists.
- `genai.model_dir is not a directory`: run the launch command from `prebuilt-apps/`, or set `genai.model_dir` to an absolute path.
- `Unable to allocate direct MLA output arena`: another process, such as a VLM that started first, holds the accelerator memory. Stop it and start the application again.
- `genai.model_dir needs a model that accepts images`: the directory holds a text-only model. Download a vision-language model.
- `failed to probe RTSP frame size: <url>`: the DevKit cannot reach the stream, or the stream does not report its size. For a stream the DevKit can reach, set `input.width` and `input.height`.
- `Node not found` from `ros2 param set`: the node is still loading its model, or the two terminals use different values of `ROS_DOMAIN_ID`.
- `input width <width> exceeds configured capacity 1920`, or the same for a height above 1080: the image is larger than the models accept by default. Configure the camera for a smaller size, or set `options.preprocess.input_max_width` and `options.preprocess.input_max_height` in `model_options` of `yolo_node.py` and `depth_node.py`.
- The answer is `no image yet`: no image has reached the VLM node. Check the camera topic with `ros2 topic hz`, and the name you gave as `image_topic`.
- `the image size changed from <size> to <size>`: the view in Insight needs one image size. Configure the camera driver to keep one, then restart.
- The answer starts with `generation failed`: the rest of the text is the VLM's error, such as a question that is too long. The node still answers the next question.
- The rate of `image` is much lower than the stream's: lower the stream's rate or its size, because each frame is copied for every subscriber.

## Source Files

- Camera node: `src/python/camera_node.py`
- Segmentation node: `src/python/yolo_node.py`
- Depth node: `src/python/depth_node.py`
- VLM node: `src/python/vlm_node.py`
- Launch file: `src/python/app.launch.py`
- Drawing of the two views: `src/python/utils/views.py`
- Config of all nodes: `src/common/config.yaml`
- Class labels: `support/labels/coco80.txt` in `prebuilt-apps/`
- Helpers shared with other examples: `support/python/sima_examples/` in `prebuilt-apps/`

## Development From Source

To modify or test this example, use the [Apps contributor workflow](https://github.com/sima-neat/apps/blob/main/CONTRIBUTING.md). The CI DevKits have no ROS 2, so run its end-to-end test by hand on a DevKit that has it.
