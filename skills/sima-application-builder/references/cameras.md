# Cameras

Core's `mipi-camera-input.md` and `usb-camera-input.md`, under
`docs/develop-apps/advanced-concepts/application-design/`, list the supported cameras and
modes. `include/nodes/io/CameraInput.h` and `UsbCameraInput.h` define the options.

- **MIPI camera:** capture is zero-copy. Set `allow_cpu_fallback` only as a deliberate
  compatibility choice. `CameraInputOptions::leaky_queue` defaults to `true` with a
  `queue_depth` of 2, so a graph slower than the camera drops frames without an error. Set it
  to `false` on a path that must process every frame.
- **Capture buffers:** on Platform 3.0, create the camera with `CameraInput` rather than
  `CameraInputWithCaptureBuffers`. Platform 3.0's `libcamerasrc` has no `buffer-count`
  property, so a nonzero capture buffer count fails at graph build.
- **Check the camera first:** on the DevKit, `cam -l` lists the cameras libcamera sees, and
  `SIMA_CLI_CHECK_FOR_UPDATE=0 sima-cli peripherals describe <camera>` lists a camera's
  modes. Set `width`, `height`, and `framerate_num` to one of them.
- **Sensor orientation:** a sensor with no rotation control delivers its frames as mounted.
  When libcamera reports `Rotation control not available, default to 0 degrees`, an inverted
  module yields an inverted frame: `CameraInputOptions` has no rotation option and the
  model's preprocessing does not rotate, so a detector that expects upright scenes finds
  nothing in them. Mount the module in the orientation the model expects, or rotate the
  frame in the application before inference.
- **MIPI camera into a model:** make the camera the graph's first node and add the model with
  `Model::RouteOptions`: `include_input = false`, and `upstream_name` set to the camera's
  `buffer_name`. The frames then reach the model without a copy or a CPU conversion. The
  route's own `buffer_name` only names its output, so a named `Output` after it is enough.
- **Camera to a model and to Insight:** connect the camera graph to the model and to
  `VideoSender` directly, with no `graphs.branch` or `Input` node between them. Link it into the
  model with `RealtimeLatestByStream`, so the model works on the newest frame, and to the sender
  with a plain link, so the video keeps every frame. On a DevKit with a 1920 × 1080 camera at
  30 FPS, YOLO26n returned 30 results/s and Insight received 30 FPS video.
- **Camera to a model, to Insight, and to the application:** when the application also reads
  each frame, such as to crop the detected objects, branch the camera's frames as
  the graph topologies reference describes ("A second model on crops of the detected
  objects"). Link the camera into the `Branch` with `RealtimeLatestByStream`, and to the
  sender with a plain link. The model then reads the `Input` named after its `Branch` output,
  so add it with the default route: `upstream_name` is only for a model the camera feeds
  directly. Release each pulled frame before the next pull, as the graph topologies reference
  says ("Output memory").
- **Camera modes above 1920 × 1080:** the model's preprocessing takes frames up to
  1920 × 1080 by default. For a larger mode, set `preprocess.input_max_width` and
  `input_max_height` to the mode's size.
- **`Camera buffer is not one forwardable DMA-BUF and copying is disabled`:** the camera
  delivered a frame that is not one DMA-BUF, and Core's camera bridge refuses to copy it. Use the
  platform `libcamera` package, which delivers each frame as one DMA-BUF.
- **USB webcam:** open it by a stable ID from `usb_camera_ids()` at an exact MJPEG mode the
  camera lists. Call `usb_camera_info(options)` once and pass the result to `UsbCameraInput`.
  Its `decoded_format` (NV12, or NV16 for 4:2:2 webcams) is the `SimaDecode` output format and
  the model's preprocessing input format. Forward the JPEG frames to Insight with
  `Passthrough(RtspCodec::MJPEG)`, which carries RTP/JPEG: at most 2040 pixels per side, in
  multiples of 8, so pick a camera mode within that or the sender's caps fail to negotiate.
