# Application Output

Live results go to Insight, which shows them in a browser: video through the `VideoSender`
graph fragment and results through `MetadataSender`. Offline applications can save results or
show annotated images in a local window. `include/nodes/groups/VideoSender.h`,
`include/nodes/io/MetadataSender.h`, and Core's `video_sender.md` and `metadata_sender.md`
under `docs/develop-apps/advanced-concepts/application-design/` define both senders. Viewer
setup belongs to the Insight documentation or the installed Insight skill. [Python spellings](api-surface-map.md#python-spellings) converts the C++ names used here.

**Contents**

- [Insight](#insight)
- [Video to Insight](#video-to-insight)
- [Metadata to Insight](#metadata-to-insight)
- [Result lines on stdout](#result-lines-on-stdout)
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
- **What it draws:** the metadata types that the `sima-use-neat-insight` skill lists. None
  draws a free line or a text panel. To show a counting line, send it as a thin box whose
  label carries the counts.

## Video to Insight

- `VideoSenderOptions::Passthrough(codec)` (Python
  `pyneat.VideoSenderOptions.passthrough(codec)`) forwards encoded video without re-encoding. It
  takes all three codecs: H.264, H.265, and MJPEG. Pass the `RtspCodec` the source uses, the
  same one as `RtspEncodedInputOptions::codec`. Insight plays MJPEG in releases after v0.0.8.
- MJPEG goes out as RTP/JPEG, so each side must be a multiple of 8, at most 2040 pixels, such
  as 1280x720. Another size fails the sender, with `Passthrough` and `FromRaw` alike. When the
  sender's input has a size at build, as decoded frames do, the build throws
  `VideoSender MJPEG: RTP/JPEG carries widths and heights in multiples of 8 up to 2040`. RTSP
  MJPEG input always fits, because the source sends RTP/JPEG too: a 1276x716 RTSP source
  reaches the application as 1280x720.
- `VideoSenderOptions::FromRaw(SimaEncodeOptions{...})` (Python
  `pyneat.VideoSenderOptions.from_raw(...)`) encodes raw frames, from a camera, a decoder, or
  a push, at their input resolution, as H.264 by default. It replaces the deprecated
  `H264RtpUdpFromRaw`.
- Set `host`, `channel`, and `video_port_base`. Give each stream its own channel, one that no
  other application sends to.
- **The link to the sender:** connect the sender with a plain `connect` and no
  `GraphLinkOptions`, whatever feeds it. A `RealtimeLatestByStream` link replaces its one
  pending frame, so a burst of frames loses some, and their metadata has no frame in Insight. Metadata gaps
  that match a gap in the same stream's video come from the input network, not from this link.
- **Encoded passthrough beside inference:** connect the `RtspEncodedInput` or
  `UsbCameraInput` graph to both the decoder and the `VideoSender`. Passthrough works for
  every codec above, fused or not. Fusion only decides where the sender runs: Core runs it
  inside the source's pipeline when all of these hold:
  - `VideoSenderOptions::async` is `false`, its default.
  - The source graph feeds exactly two graphs and no third consumer, through the fan-out Core
    generates for them.
  - One of the two starts with a `SimaDecode` of the source's codec, over a link with default
    options.
  - The other holds only the sender, in 3 nodes or fewer as `describe_backend()` lists them. A
    `Passthrough` sender fits, and a `FromRaw` sender does not.
  - The codec is H.264 or H.265 from an `RtspEncodedInput`, or MJPEG from a `UsbCameraInput`.
    MJPEG fuses only when the board has the `neatjpegudpsink` element, which Core's
    `video_sender.md` describes. RTSP MJPEG never fuses, and it still passes through in its
    own segment.

  The link after the decoder does not matter.
- **What the plain link costs:**
  - A fused sender drops no frame at the sender stage, and a slow sender holds back the
    source and its decoder. This describes one stage. The camera, the network, and Insight
    can still lose frames, so delivery is measured at the receiver.
  - Any other sender runs in its own segment. When it is slow, Core waits until the sender
    takes the frame or the Run stops, and reports no error. The fan-out is serial, so the
    decoder and the model wait too. Meanwhile the source drops frames before the split.
  - An RTSP source hands its frames to the rest of the graph through a queue that holds the
    run's resolved queue depth. When that queue is full, Core drops its oldest frame.
  - A camera source drops frames the same way unless the run's overflow policy is `Block`. With
    `Block`, the camera stalls. The `Realtime` preset resolves the policy to `KeepLatest`.
  - To check fusion, call `Graph::describe_backend()`. A fused sender's segment shows
    `consumed_by_fused_realtime=true`.
- **Raw frames encoded:** connect the camera, the decoder, or the pushed `Input` to a `FromRaw`
  sender. It runs in its own segment.
  - On a plain link, the sender can hold the run's resolved queue depth in raw frames, plus
    the sender pipeline's own buffers. Give the source pool that headroom.
  - A `RunOptions::queue_depth` left unset resolves to the preset default: 2 for `Realtime`,
    4 for `Balanced`, and 8 for `Reliable`. Core treats a `queue_depth` of 4, the field's
    default, as unset.
  - For a decoder, raise `SimaDecodeOptions::num_buffers`.
  - For a camera on a platform whose camera stack accepts a capture buffer count, use C++
    `CameraInputWithCaptureBuffers` or Python `camera_input(..., capture_buffer_count=...)`
    (`include/nodes/io/CameraInput.h`). Platform 3.0 accepts none, as
    [Cameras](cameras.md) explains under "Capture buffers". There, set a small
    `RunOptions::queue_depth` instead.
  - On a DevKit, a camera-fed `FromRaw` sender kept 30 fps beside a model that kept up with
    the camera, and fell to 1.9 fps beside a route whose preprocessing took about 0.6 s per
    frame. The cause was not established, so measure the video rate at the receiver.
  - Encode with `FromRaw` only when the sender must take raw frames: a camera's frames, pixels
    the application changed, such as burned-in boxes, or video in a codec Insight cannot play.
  - Change pixels in Python with OpenCV calls, such as `cv2.line`, `cv2.resize`, and
    `cv2.cvtColor`, never in a Python loop or with NumPy indexing. On a DevKit, one 1280x360
    side-by-side frame with match lines took 155 ms to draw in a Python loop and 6 ms with
    OpenCV, and an application that drew the lines with NumPy indexing reached 8.6 frames per
    second against 16.5 with OpenCV. Check that `cv2` imports, as
    [Python packages](validation.md#from-the-palette-sdk-to-the-devkit) says.

## Metadata to Insight

- `MetadataSender(MetadataSenderOptions)` is an object the application calls, not a graph node.
  Set `host`, `channel`, and `metadata_port_base`, and create one sender per stream channel.
  Insight pairs metadata channel `N` with video channel `N`.
- **Construction:** in C++, pass an error string to the constructor and check `ok()`. In
  Python, the constructor raises when the sender cannot open.
- **Sending:** `send_metadata(type, data_json, timestamp_ms, frame_id)` builds the envelope
  `{"type", "timestamp", "frame_id", "data"}` from a JSON object string. `send_raw_json(payload)`
  sends an envelope the application built itself, as the high-density example does.
- **Drops and errors:** sends are nonblocking by default. When the socket buffer is full, the
  message is dropped and `stats().send_failures` counts it.
  - C++: the call returns `false`. A drop leaves the error string empty, and a real failure
    fills it. Treat a filled error string as a failure.
  - Python: the call returns `False` only for a drop and raises on a real failure.
  - Report results pulled, messages sent, and messages dropped as three counts when the run
    ends. A pulled result is not a sent message.
- A message larger than 1200 bytes is split into chunks that the receiving Insight version
  must reassemble. One message holds at most 65507 bytes.
- **Loose points,** such as feature points: send them as the keypoints of one `pose-estimation`
  pose, `{"poses": [{"keypoints": [{"x": 120, "y": 80}, ...]}]}`. Without joint names and
  confidences, Insight draws only dots, with no skeleton and no box.

### Box overlay payload

```json
{"type": "object-detection", "timestamp": 1234567, "frame_id": "42",
 "data": {"objects": [{"id": "obj_1", "label": "car", "confidence": 0.92,
                       "bbox": [120, 80, 96, 64]}]}}
```

- `type` is `object-detection`. Each entry of `data.objects` has a string `id`, the class
  `label`, the `confidence` score, and `bbox` as `[x, y, width, height]` in pixels of the video
  Insight shows. From a decoded `Box`, `bbox` is `[x1, y1, x2 - x1, y2 - y1]`. The boxes match
  the passthrough video only when the decoder outputs frames at the stream's own size.
- `timestamp` lines the boxes up with their video frame. Set it to the pulled `Sample`'s
  `pts_ns` in whole milliseconds: `sample.pts_ns / 1000000` on the integer in C++, and
  `sample.pts_ns // 1_000_000` in Python. `VideoSender` sends RTP timestamps of `pts` on the 90 kHz
  clock with no offset, and Insight multiplies `timestamp` by 90 and matches it to a video frame
  within 1 ms. A negative or missing `timestamp` sends the boxes without pairing.
  `HttpMjpegDecodedInput` delivers some frames with `pts_ns = -1`. Send `-1` for those frames,
  and expect some boxes from an HTTP source to show unpaired.
- `frame_id` is the `Sample`'s `frame_id` as a string. Insight reports it in its statistics.
- `confidence`, of a box or a `segmentation` segment, is a score from 0 to 1, which Insight
  shows as a percentage after the label. A raw score, such as a feature distance of 30, shows as
  `3000%`: scale it to 0 to 1 before sending.
- Insight holds the video back by a sync buffer and drops each overlay whose metadata arrives
  after its frame was shown, with a `Metadata late` badge on the channel. The badge shows how
  late the metadata is and offers a larger buffer for that channel. An application that scores
  frames on the host after the model can need the larger buffer.
  The buffer delays every displayed frame by its length, so count it in a delay KPI before
  you raise it. The metadata's lag runs inside the buffer, so an estimate counts the buffer
  and not the lag on top. Recommend a smaller buffer only after the viewer showed overlays
  with it.
  Before you raise it, check that the decoder uses the low-latency profile, as
  [RTSP and decoder options](graph-topologies.md#rtsp-and-decoder-options) says.

### Track overlay payload

When the application follows objects across frames, send `type` `tracking` with the entries
in `data.tracks` instead of `data.objects`. Each entry has the box entry's fields, and its `id`
is the track ID, such as `"7"`. Insight colors a track by its `id`, separately on each channel,
and draws its trail. Entries without an `id` draw in one color. `timestamp` and `frame_id` work
as for boxes. See "Metadata colors" in
[Insight: the video viewer](https://github.com/sima-neat/insight/blob/main/docs/user-interface.md).

### Pose overlay payload

For poses, send `type` `pose-estimation` with the entries in `data.poses`. Each entry has the
box entry's fields and `keypoints`, a list of `name`, `x`, `y`, and `confidence`. Insight joins
the skeleton by the 17 COCO keypoint names. Insight colors a pose by its `id`, separately on
each channel, and draws poses without an `id` in one neutral color. Send an `id` only when the
application follows the person across frames: an index within the frame, such as `pose_1`,
gives a person a new color whenever the order of the poses changes. With
four-digit coordinates, one pose takes about 1.1 KB, so cap the poses per frame at about 50.

## Result lines on stdout

- Once Core starts GStreamer, it redirects stdout and stderr into pipes, unless
  `SIMA_GST_SUPPRESS_DEVICE_LOGS=0` is set. A C++ program's stdout is then fully buffered even
  on a terminal, and Python's is block-buffered on a pipe or file. Any line still in the
  buffer at exit can be lost, and the exit code stays 0.
- Flush each result line when you print it (`std::endl` in C++ or `print(..., flush=True)` in
  Python), or launch through `stdbuf -oL` for C++ or `PYTHONUNBUFFERED=1` for Python. Flushing
  narrows the exit race but does not close it, so a test reading the last lines can still miss
  them.

## Local display

For a local window, check the selected GStreamer sink or OpenCV backend on the DevKit. The
installed platform documentation covers the display session, DRM, connector, and driver
requirements. For an OpenCV window, handle the close button as well as keyboard exit: check
`getWindowProperty(name, WND_PROP_VISIBLE) < 1` before the next `imshow` call, which would
otherwise recreate a closed window.
