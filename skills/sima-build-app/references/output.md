# Application output

Decide where the results go: Insight, stdout, a video file, or a local window.

Live results go to Insight, which shows them in a browser: video through the `VideoSender`
graph fragment and results through `MetadataSender`. Offline applications can save results or
show annotated images in a local window. Viewer setup belongs to the Insight documentation or
the installed Insight skill. [Python spellings](choose-topology.md#python-spellings) converts
the C++ names used here.

**Contents**

- [Insight](#insight)
- [Video to Insight](#video-to-insight)
- [Metadata to Insight](#metadata-to-insight)
- [Box overlay payload](#box-overlay-payload)
- [Track overlay payload](#track-overlay-payload)
- [Pose overlay payload](#pose-overlay-payload)
- [Mask overlay payload](#mask-overlay-payload)
- [Result lines on stdout](#result-lines-on-stdout)
- [A video file](#a-video-file)
- [Local display](#local-display)

## Insight

- **Where it runs:** Insight usually runs in the Palette SDK on the host PC. The application
  on the DevKit sends to the host's address. Find that address yourself:
  - In the Palette SDK, read `CONTAINER_HOST_IP` from `~/.devkit-sync.rc`. Pairing with
    another DevKit updates it, but `NFS_SERVER_HOST_IP` keeps the address the Palette SDK was
    created with. `dk status` prints the address at which the DevKit reached Insight.
  - Without it, use the host address that the DevKit can reach, and check it from the DevKit.
    `ssh <user>@<devkit> 'echo ${SSH_CLIENT%% *}'` prints the address from which the DevKit
    sees your SSH connection.
  - Ask the customer only when neither works.
- **Whether it runs:** before you report Insight as stopped, request
  `https://<host>:<port>/api/health` with `curl -k` from the host PC, where the port is
  `mainUI` in the port map, 9900 by default. The service state in `neat --json` describes only
  the container that the command runs in.
- **Ports:** sima-cli publishes Insight on other host ports when the defaults are in use.
  Read them in the Palette SDK from `~/.insight-config/neat-port-map.json`. DevKit Sync
  copies that file to the same path on the DevKit. Without the file, use the defaults, 9000
  for video and 9100 for metadata, and tell the customer that the ports are unchecked.
  - Set `video_port_base` and `metadata_port_base` to `videoUDP.hostStart` and
    `metadataUDP.hostStart`. The senders use the base plus the channel.
  - `insightVideoChannels` is the number of channels, 4 unless the SDK was created with more.
    More channels need the Palette SDK created again, up to 80. The customer runs this on the
    host PC, not in the Palette SDK, and lets it remove the old container:
    `sima-cli sdk setup --devkit <devkit-ip> --insight-video-channels <n>`. Without `--devkit`,
    the new Palette SDK is not paired with the DevKit.
  - Before a run, check that `hostEnd` of `videoUDP` and of `metadataUDP` reaches the base
    plus the last channel the run sends to. Otherwise the host never receives the later channels.
  - The `sima-use-neat-insight` skill, when it is installed, covers the other ports and
    Insight's API.
- **Insight on the DevKit:** a DevKit runs Insight only when someone installed it there. To
  check, run `systemctl list-unit-files 'neat-insight*'` or `command -v neat-insight`. Do not use
  `systemctl is-active`, which prints `inactive` for a unit that does not exist too.
  - It reads the port map DevKit Sync copied there. So its RTSP and viewer URLs can name the
    Palette SDK's ports, not 8554 and 8081.
- **The viewer's delay:** Insight's viewer holds each video frame back by its video sync buffer,
  so that the frame's metadata can arrive first. A delay that ends on the screen therefore
  counts the buffer, and not the metadata's lag on top, because that lag runs inside the buffer.
  - Before you plan such a delay, read the buffer's default length under "Late metadata" in
    [Insight: the video viewer](https://github.com/sima-neat/insight/blob/main/docs/user-interface.md).
    No open viewer is needed for it. The customer can have changed the length: while a viewer is
    open, `video_sync_buffer_ms` in Insight's `/api/egress/stats` gives the one in effect.
  - A limit at or below the buffer is missed until the customer lowers the buffer in the
    viewer's settings. Recommend a smaller buffer only after the viewer showed overlays with it.
- **Late metadata:** Insight drops each overlay whose metadata arrives after its frame was
  shown, with a `Metadata late` badge on the channel. The badge shows how late the metadata is
  and offers a larger buffer for that channel. An application that scores frames on the host
  after the model can need the larger buffer. Before you raise it, check that the decoder uses
  the low-latency profile, as [Decode and caps](core-api/inputs/decode-and-caps.md#pitfalls)
  says, and count the added delay.
- **What it draws:** the metadata types that the `sima-use-neat-insight` skill lists. None
  draws a free line or a text panel. To show a counting line, send it as a thin box whose
  label carries the counts.

## Video to Insight

Choose the sender by what the video is. Then open
[VideoSender](core-api/outputs/video-sender.md#options) for the options.

- **Video the application does not change:** `VideoSenderOptions::Passthrough(codec)` (Python
  `pyneat.VideoSenderOptions.passthrough(codec)`) forwards encoded video without re-encoding.
  Pass the `RtspCodec` the source uses, the same one as `RtspEncodedInputOptions::codec`.
  Insight plays MJPEG in releases after v0.0.8.
- **Raw frames:** encode with `VideoSenderOptions::FromRaw(SimaEncodeOptions{...})` (Python
  `pyneat.VideoSenderOptions.from_raw(...)`) only when the sender must take raw frames: a
  camera's frames, pixels the application changed, such as burned-in boxes, or video in a
  codec Insight cannot play.
- **Frames the application draws on:** keep the decoder's NV12 and draw on it, on the luma
  rows and at half the coordinates on the interleaved chroma rows. Push the frame to the
  `FromRaw` sender as an NV12 tensor in the encoder's layout: row pitch rounded up to 64 bytes
  and plane rows rounded up to 8. Set `planes` (Y, then UV at `pitch * rows`), `shape`, and
  `strides_bytes` before `.cvu()` whenever padding is added, and for any NV12 frame on Neat Core
  0.6.2 (where `Tensor.from_numpy` and `Tensor::from_cv_mat` do not describe NV12 planes), as
  `encoder_tensor` in the `superpoint-feature-matcher` example does. A BGR frame needs a
  `ColorConvert` to NV12 with
  `ImageSurfaceLayout::EncoderNv12` instead, which runs on the EV74 beside the model's
  preprocessing: at 3840x1080 the sender ran at 50 frames per second with it and 62 with NV12
  pushed directly.
- **MJPEG** goes out as RTP/JPEG, which limits the frame size, as
  [VideoSender](core-api/outputs/video-sender.md#pitfalls) says.
- Set `host`, `channel`, and `video_port_base`. Give each stream its own channel, one that no
  other application sends to.
- **The link to the sender:** connect the sender with a plain `connect` and no
  `GraphLinkOptions`, whatever feeds it. For passthrough beside inference, connect the
  `RtspEncodedInput` or `UsbCameraInput` graph directly to both the decoder and the
  `VideoSender`, with no `graphs::Branch`. Drop frames only after the decoder.
  [GraphLinkOptions](core-api/graph/links.md#pitfalls) says what the plain link costs, when
  Core runs the sender inside the source's pipeline, and how much headroom a `FromRaw` sender
  needs.
- A sender that drops no frame describes one stage. The camera, the network, and Insight can
  still lose frames, so delivery is measured at the receiver.
- Change pixels in Python with OpenCV calls, such as `cv2.line`, `cv2.resize`, and
  `cv2.cvtColor`, never in a Python loop or with NumPy indexing. On a DevKit, one 1280x360
  side-by-side frame with match lines took 155 ms to draw in a Python loop and 6 ms with
  OpenCV, and an application that drew the lines with NumPy indexing reached 8.6 frames per
  second against 16.5 with OpenCV. Check that `cv2` imports, as
  [From the Palette SDK to the DevKit](build-and-run.md#from-the-palette-sdk-to-the-devkit)
  says under "Python packages".

## Metadata to Insight

- `MetadataSender(MetadataSenderOptions)` is an object the application calls, not a graph node.
  Set `host`, `channel`, and `metadata_port_base`, and create one sender per stream channel.
  Insight pairs metadata channel `N` with video channel `N`.
- [MetadataSender](core-api/outputs/metadata-sender.md#options) gives the send calls and the
  size limit, and its Language differences say how each language reports a dropped message
  and a failure.
- A message larger than 1200 bytes is split into chunks that the receiving Insight version
  must reassemble.
- Report results pulled, messages sent, and messages dropped as three counts when the run
  ends. A pulled result is not a sent message.
- **Loose points,** such as feature points: send them as the keypoints of one `pose-estimation`
  pose, `{"poses": [{"keypoints": [{"x": 120, "y": 80}, ...]}]}`. Without joint names and
  confidences, Insight draws only dots, with no skeleton and no box.

## Box overlay payload

```json
{"type": "object-detection", "timestamp": 1234567, "frame_id": "42",
 "data": {"objects": [{"id": "obj_1", "label": "car", "confidence": 0.92,
                       "bbox": [120, 80, 96, 64]}]}}
```

- `type` is `object-detection`. Each entry of `data.objects` has a string `id`, the class
  `label`, the `confidence` score, and `bbox` as `[x, y, width, height]` in pixels of the video
  Insight shows. From a decoded [`Box`](core-api/model/decoding.md#box-and-boxdecoderesult),
  `bbox` is `[x1, y1, x2 - x1, y2 - y1]`. The boxes match
  the passthrough video only when the decoder outputs frames at the stream's own size.
- `timestamp` lines the boxes up with their video frame. Set it to the pulled `Sample`'s
  `pts_ns` in whole milliseconds: `sample.pts_ns / 1000000` on the integer in C++, and
  `sample.pts_ns // 1_000_000` in Python. `VideoSender` sends RTP timestamps of `pts` on the 90 kHz
  clock with no offset, and Insight multiplies `timestamp` by 90 and matches it to a video frame
  within 1 ms. A negative or missing `timestamp` sends the boxes without pairing.
  Check each sample's `pts_ns`, and send `-1` when it is absent, as it can be on a frame from
  `HttpMjpegDecodedInput`. Those boxes show unpaired.
- `frame_id` is the `Sample`'s `frame_id` as a string. Insight reports it in its statistics.
- `confidence`, of a box or a `segmentation` segment, is a score from 0 to 1, which Insight
  shows as a percentage after the label. A raw score, such as a feature distance of 30, shows as
  `3000%`: scale it to 0 to 1 before sending.

## Track overlay payload

When the application follows objects across frames, send `type` `tracking` with the entries
in `data.tracks` instead of `data.objects`. Each entry has the box entry's fields, and its `id`
is the track ID, such as `"7"`. Insight colors a track by its `id`, separately on each channel,
and draws its trail. Entries without an `id` draw in one color. `timestamp` and `frame_id` work
as for boxes. See "Metadata colors" in
[Insight: the video viewer](https://github.com/sima-neat/insight/blob/main/docs/user-interface.md).

## Pose overlay payload

For poses, send `type` `pose-estimation` with the entries in `data.poses`. Each entry has the
box entry's fields and `keypoints`, a list of `name`, `x`, `y`, and `confidence`. Insight joins
the skeleton by the 17 COCO keypoint names. Insight colors a pose by its `id`, separately on
each channel, and draws poses without an `id` in one neutral color. Send an `id` only when the
application follows the person across frames: an index within the frame, such as `pose_1`,
gives a person a new color whenever the order of the poses changes. With
four-digit coordinates, one pose takes about 1.1 KB, so cap the poses per frame at about 50.

## Mask overlay payload

For masks, send `type` `segmentation` with the entries in `data.segments`. Each entry has
`label`, `confidence`, `bbox` in frame pixels, `mask_format`, and `mask`.

| `mask_format` | `mask` | Coordinates |
|---|---|---|
| `polygon` | `[[x, y], ...]`, at least three points | The frame's. `bbox` is optional |
| `rle` | `{"size": [h, w], "counts": [...]}` | The `bbox` rectangle's, not the frame's. `bbox` is required |

The run lengths go down the columns, the first run is background, and `counts` is a list of
integers, not the packed string that `pycocotools` returns. Send the mask at the model's mask
size, and Insight stretches it onto `bbox`. Insight hides a segment's rectangle unless the
entry sets `show_rectangle` to `true`. A segment it drops is named once in the browser
console. See "Segmentation Metadata" in the
[Insight skill](https://github.com/sima-neat/insight/blob/main/skills/use-neat-insight/SKILL.md).

## Result lines on stdout

Flush each result line when you print it (`std::endl` in C++ or `print(..., flush=True)` in
Python), or launch through `stdbuf -oL` for C++ or `PYTHONUNBUFFERED=1` for Python. Core
redirects stdout once it starts GStreamer, so a line still in the buffer at exit can be lost
while the exit code stays 0. Flushing narrows the exit race but does not close it, so a test
reading the last lines can still miss them. [Run](core-api/run/run.md#pitfalls) gives the
cause. The redirect forwards whole lines, so text printed without a newline, such as a
transcript streamed onto one line, appears only when the line ends. Print such text to a copy
of stdout taken before the first run: in Python, `sys.stdout = open(os.dup(1), "w", buffering=1)`.

## A video file

Core has no node that writes MP4 or another container file. When the application saves
encoded H.264 as a raw file, wrap that file afterwards where FFmpeg is installed, and name
that step and where it runs in the plan:

```bash
ffmpeg -framerate <fps> -i out.h264 -c copy out.mp4
```

A raw H.264 file carries no timestamps, so the command needs the frame rate. A DevKit ships no
FFmpeg. There, `gst-launch-1.0 filesrc ! h264parse ! mp4mux` stops with `Buffer has no PTS`,
with `h264timestamper` too.

## Local display

For a local window, check the selected GStreamer sink or OpenCV backend on the DevKit. The
installed platform documentation covers the display session, DRM, connector, and driver
requirements. For an OpenCV window, handle the close button as well as keyboard exit: check
`getWindowProperty(name, WND_PROP_VISIBLE) < 1` before the next `imshow` call, which would
otherwise recreate a closed window.
