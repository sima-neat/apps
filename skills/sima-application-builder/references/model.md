# Model

`Model` loads a compiled model archive and assembles its route: preprocessing, inference, and
box decoding. Use that route as it is. A route rebuilt by hand loses the adapters the archive
requires. `include/model/Model.h` and Core's
`docs/develop-apps/development-workflow/model.mdx` define every option named here.

## Choose a model

The [Model Browser](https://developer.sima.ai/models/) shows the public models registry, so
both give the same numbers. `scripts/model_numbers.py` in this skill's folder reads that
registry, so an agent needs no browser. It prints the rate, latency, estimated SoM power,
accuracy, and license of every variant. It needs the network, sima-cli 2.1.22 or newer, and
Python's standard library.

- Run it with `--tasks` to list the task names. Then run it with `--task <task>` to compare
  every model for that task. Run it with `--model <model-id>`, repeated, for the models you
  already have in mind. `--variant w8a8` keeps one variant, and `--json` prints every field.
- It exits with status 0 when every requested model and variant was found and the registry
  answered. On any failure it exits with status 2 and prints a message on stderr. A failure is
  a missing model or variant, no match, an unknown task, or an error from sima-cli or the
  registry.
- A compiled model's archive is named `<model-id>_<variant>_mpk.tar.gz`. Pass that model ID
  and variant to find its numbers.
- When the script reports that a model is not in the Model Browser, the registry has no
  numbers for it. Measure a compiled model with `Model::benchmark(...)` on the DevKit, as the
  `sima-application-optimizer` skill describes. Compile a model that is not compiled yet in
  the Palette SDK first, as [SKILL.md](../SKILL.md#keep-in-mind) says.
- `numbers withheld` means that the registry's benchmark measured other builds than the ones
  sima-cli lists. sima-cli withholds those numbers too. Measure that model on the DevKit.
- Choose by the customer's KPIs. Compare the rate a model needs with its rate, as the
  `sima-application-optimizer` skill's "The rate fits" says. Compare the variants of a model
  too, such as `w8a8`, `w8a16`, and `w16a16`, because each one trades accuracy for speed
  differently.
- The license column shows the license and whether it allows redistribution. A `restricted`
  license, such as AGPL-3.0-only, needs the customer's decision before the plan uses the model.
  State the license and what its text restricts, such as AGPL-3.0's terms for software that is
  distributed or offered over a network. Do not judge whether the customer's use complies,
  such as calling it fine for internal use: the customer decides with the license text.
  `no download` means that sima-cli cannot download the model.
- Each rate and latency comes from the registry's benchmark workload for that row. The
  workload column tags it, and `--json` gives its full text. The registry records no MLA
  clock. The plan keeps a margin below these numbers, as [Plan](plan.md) says. The tags are:
  - `one still image in 1280x720`: the same image in a 1280x720 RGB frame, with no video
    decoding.
  - `one still image pair`: the same pair of images, for a model that matches two images.
  - `some CPU work excluded`: the numbers leave some CPU work out, such as tokenization or
    image preparation.
  - `CPU work included`: the numbers include CPU stages, such as RF-DETR's query selection.
  - `separate accuracy route`: the accuracy was measured through another route than the
    rate.
  - `<n> in flight`: how many items, such as frames, image pairs, or sentences, the rate keeps
    in flight. The workload's own depth, such as "pipelined 4 frames deep", comes first.
    Otherwise it is the rate times the latency, divided by 1000, when that is above 1.5. An
    application that pushes one item and waits for its result gets about 1000 / latency.
  - `latency unloaded`: the latency was taken one item at a time, and the rate under another
    load, such as asynchronous pushes or several threads. The two do not combine into a
    count.
  - `see --json`: none of the above applies. Read the full text.
- A model with several parts, such as an image encoder and a text encoder, gets one row per
  part when the registry measured each part. Each row has its own numbers.
- The rate is in the workload's units, such as frames for an image model and sentences for a
  text-to-speech (TTS) model. For an LLM or VLM, the script prints the time to first token
  and the decode and prefill rates of each workload. For speech recognition (ASR) models, see
  [GenAI](genai.md).
- The accuracy column shows the task's main metric. A metric where lower is better is marked
  so. `n=evaluated/available` means that the accuracy run covered only part of the dataset.

### Download it

- `SIMA_CLI_CHECK_FOR_UPDATE=0 sima-cli models download --id <model-id> --variant <variant>`
  reads the `main` branch. It writes
  `models/<model-id>/<variant>/<model-id>_<variant>_default.zip`.
- Unpack it with `unzip -o <zip> -d models/<model-id>/<variant>` and load the
  `<model-id>_<variant>_mpk.tar.gz` inside, not the ZIP.
- `SIMA_CLI_CHECK_FOR_UPDATE=0 sima-cli models list --branch main --json` lists what `main`
  publishes. Use only the variants the Model Browser offers. A model missing from `main` has
  not been promoted yet.
- `SIMA_CLI_CHECK_FOR_UPDATE=0` keeps sima-cli from stopping at an update prompt that an
  agent cannot answer.

### Match the measured route

`--json` shows the Preproc and SimaBoxDecode settings of the route the registry measured for
performance. Most workloads use that route for accuracy too. Then set the same preprocessing
in `Model::Options`, and the application feeds the model the way the registry did.

Some workloads say that accuracy uses a separate route, such as CLIP's resize and crop. The
table tags them `separate accuracy route`. For those, the performance settings reproduce the
speed, not the accuracy. Use the model's own training preprocessing, as "Construct and
configure" says, and check the accuracy on the DevKit.

| Registry setting | `Model::Options` |
|---|---|
| `normalize` `false` | `preprocess.normalize.enable = AutoFlag::Off` |
| `channel_mean` `[0, 0, 0]` and `channel_stddev` `[1, 1, 1]`, with `aspect_ratio` `true` and `pad_value` `114` | `preprocess.preset = NormalizePreset::COCO_YOLO`, which also sets that letterbox |
| `channel_mean` `[0.485, 0.456, 0.406]` and `channel_stddev` `[0.229, 0.224, 0.225]` | `preprocess.preset = NormalizePreset::ImageNet` |
| Any other `channel_mean` and `channel_stddev`, including `[0, 0, 0]` and `[1, 1, 1]` with `aspect_ratio` `false`, as on SuperPoint's GRAY8 route | `preprocess.normalize.mean` and `preprocess.normalize.stddev` with the same values, `normalize.enable = On`, and `normalize.has_explicit_stats = true`, as "Construct and configure" says. The registry fed SuperPoint RGB and kept the red channel. This skill feeds it the NV12 Y plane, so its accuracy can differ from the Model Browser's |
| `aspect_ratio` | `true` is `preprocess.resize.mode = ResizeMode::Letterbox`, and `false` is `Stretch`. Set `resize.enable = On` with it, as "Construct and configure" says |
| `pad_value` | `preprocess.resize.pad_value` |
| `padding_type` `CENTER` | The default placement, `LetterboxPlacement::Center` |
| `output_img_type` | `preprocess.color_convert.output_format` when it is not `RGB`, such as `BGR` for YOLOX |
| `scaled_width` and `scaled_height` | Nothing. Leave `resize.width` and `resize.height` at `0`, so the size comes from the model |
| `input_img_type` | Nothing. It is the benchmark's input. Set `color_convert.input_format` to your frames' format, such as `NV12` |
| `decode_type` | `decode_type`, the `BoxDecodeType` of that family, such as `yolo26` as `YoloV26`, `yolov8` as `YoloV8`, and `yolox` as `YoloX` |
| `top_k`, `detection_threshold`, and `nms_iou_threshold` | The performance workload's filter. The accuracy run's thresholds are not published. Set `top_k`, `score_threshold`, and `nms_iou_threshold` for the application, as "Detection settings" says |

To compare the application's mAP with the Model Browser's, match the preprocessing above, and
use a low `score_threshold` and a high `top_k`. A high threshold or a small `top_k` drops
boxes that the mAP counts.

## Construct and configure

- Construct `Model(path, options)`. `input_specs()`, `output_specs()`, `metadata()`, and
  `info()` report the input and output contract.
- **Decoded camera or RTSP frames:** set `preprocess.kind = InputKind::Image`,
  `preprocess.color_convert.input_format = PreprocessColorFormat::NV12`, and the normalization
  `preprocess.preset` the model was trained with (`COCO_YOLO` for YOLO, `ImageNet` for RF-DETR).
  Leave `preprocess.enable` and the color and normalize `enable` flags at `Auto`. These
  settings turn the color and normalize steps on. `COCO_YOLO` also turns the resize on.
  The model's preprocessing then converts each NV12 frame on the EV74, so the decoder can hand
  it frames at the stream's own size.
- **Images the application decodes itself,** such as an OpenCV `cv::Mat` or a NumPy array:
  set `preprocess.kind = InputKind::Image` and `preprocess.color_convert.input_format` to the
  image's pixel order (`BGR` for OpenCV). Set the normalization the model was trained with in
  `preprocess.preset`: `COCO_YOLO` for YOLO detection and pose models, `ImageNet` for
  ImageNet-trained models. Or set explicit values: `normalize.mean`, `stddev`,
  `normalize.enable = On` and `normalize.has_explicit_stats = true`, as Core's
  `docs/reference/nodes/preproc.mdx` does. With `enable` at `Auto` and no flag, normalize
  stays off. Neat never takes normalization from the model package, so without either setting
  the MLA receives raw pixel values. That gives no error, only lower accuracy, so confirm that
  `resolved_preprocess_plan().effective.normalize.enable` is `On`.
- **A model with one gray input channel** (SuperPoint) takes no NV12: pull the NV12 frames and
  run their Y plane as `GRAY8` through a `Model::Runner`.
- When frames reach the model as NV12, do not set `ResizeMode::Crop`: the run fails with
  `[misconfig.kernel_request]`. Letterbox or stretch them.
- When frames reach a model through `VideoConvert`, or `SimaDecode` with `raw_output = false`,
  the model failed on a DevKit with `GstSimaMeta needs nonnegative frame-id and timestamp`.
  Convert on the host and run a `Model::Runner`.
- When you set `resize.mode` or `resize.pad_value`, also set `resize.enable = On`. Without it,
  on Neat Core 0.6.2, the image is letterboxed with black padding. Leave `resize.width` and
  `resize.height` at `0`, so the size comes from the model. `Crop` turns the resize on by
  itself. `COCO_YOLO` turns it on too, but forces `Letterbox` with pad 114.
- **Tensors that already match `input_specs()`:** leave preprocessing unset. The archive's
  Cast, Quant, and Tess adapters stay automatic, and `preprocess.enable = Off` does not select
  MLA-only execution. Core's `model.mdx` covers raw tensor input.
- Before adding your own preprocessing or postprocessing, check what the route already runs
  with `execution_plan(...)`. The `sima-application-optimizer` skill describes reading it.

## Detection settings

- Detection routes take `decode_type`, `score_threshold`, `nms_iou_threshold`, and `top_k` from
  `Model::Options`. Core's `docs/reference/boxdecode_decode_types.md` defines each value.
  - `score_threshold`: the lowest score a box needs. Zero keeps zero-score boxes. The
    high-density example uses `0.30`.
    - When a tracker consumes the decoded boxes, keep `score_threshold` at or below the
      lowest score at which that tracker still matches a detection to an existing track.
      ByteTrack-style matching has a second stage that continues a track from a detection
      below the class's high threshold, down to its low threshold. Boxes the model drops
      never reach that stage, so it becomes dead code: an object whose score dips goes
      unmatched and its track is marked lost. A lost track publishes nothing, survives the
      class's `max_missing_frames` frames and is then dropped, and only a detection at or
      above the high threshold recovers its ID, so the track breaks or disappears for as
      long as the object stays weak. Nothing reports the mismatch at runtime, so assert the
      ordering in a test.
  - `top_k`: the most boxes per frame. Zero builds only when the model package supplies a cap.
    The high-density example uses `50`.
  - `nms_iou_threshold`: zero keeps the value the model package carries. When the package
    carries none, `YoloV26` skips NMS and the other decoders suppress every overlapping box. The
    high-density example sets `0.60` for `YoloV26` explicitly. Set an explicit value, such as
    `0.45`, for any decoder that runs NMS.
- **Classes:** box decoding has no class filter and no class-agnostic NMS. Neither
  `Model::Options` nor `BoxDecodeOptions` (`pipeline/BoxDecodeOptions.h`) has an option for
  them.
  - To keep some classes, such as `person`, filter the decoded boxes by `class_id` in the
    application. `top_k` caps the boxes of all classes before that filter, so size it for every
    class.
  - With `YoloX` on Neat Core 0.6.2, NMS left one vehicle as both a `car` box and a `truck`
    box. Neat Core 0.6.2 does not document how NMS treats classes. A later Core build documents
    classwise NMS only for two SSD-Mobile decoders (`pipeline/BoxDecodeType.h`). Other decoders
    were not checked. When the application merges classes, such as car, truck, and bus into one
    vehicle class, suppress overlapping boxes again after the merge. Do it before a tracker or a
    counter sees them.
- `decode_type_option` (`BoxDecodeTypeOption` in `pipeline/BoxDecodeType.h`) sets how the head
  tensors are arranged and whether class scores are logits or probabilities. The default,
  `Auto`, decides the score form only when the package's tensor names or score activation
  declare it. When neither does, the scores can be read in the wrong form. The values (Python:
  `pyneat.BoxDecodeTypeOption.<name>`):

  | Value | Head layout and score form it forces |
  |---|---|
  | `Auto` | Taken from the package's tensor contract (default) |
  | `PackedPerHead` | One tensor per head holds box, objectness, and classes |
  | `InterleavedByHead` | Tensors alternate by head: box and class of head 1, then head 2 |
  | `GroupedByRole` | All box tensors, then all class tensors |
  | `Split3Interleaved` | Three split tensors, alternating by head |
  | `Split3Grouped` | Three split tensors, grouped by role |
  | `InterleavedByHeadProbability` | `InterleavedByHead`, class scores already probabilities |
  | `InterleavedByHeadLogit` | `InterleavedByHead`, class scores as logits (before sigmoid) |
  | `GroupedByRoleProbability` | `GroupedByRole`, class scores already probabilities |
  | `GroupedByRoleLogit` | `GroupedByRole`, class scores as logits (before sigmoid) |

  - A decoded score above 1 means the decoder read logits as probabilities. Set the matching
    `...Logit` option, for example `GroupedByRoleLogit` for a YOLOv8 pose package with separate
    box, score, and keypoint heads.
  - Do not clamp scores into [0, 1]. The score threshold is still compared with logits, so a
    clamp only hides the wrong option and drops correct detections.
- Pose decoders: choose by the box heads in `output_specs()`. 64-channel DFL box heads mean
  `YoloV8Pose`, and 4-channel l/t/r/b box heads mean `YoloV26Pose`. `YoloV26Pose` on a YOLOv8
  package returns valid-looking scores and wrong boxes.
- Oriented boxes: `YoloV26Obb` requires `nms_iou_threshold = 0` and a positive `top_k`. A
  nonzero threshold fails the build with `YOLO26-OBB does not support per-tile NMS`.
  `YoloV8Obb`, used for YOLOv8 and YOLO11 oriented boxes, runs NMS and needs a nonzero
  threshold. When one application serves both families, pick the decoder from the model family
  and set the threshold only for `YoloV8Obb`.
- Oriented boxes need one scale on both axes. They work when the stream, scaled to the model
  input, has whole-pixel sides, as 16:9 sizes do. With a 1024x1024 model input, such as
  yolo26n_obb's, a 640x512 stream scales to 1024x819.2 and fails with
  `oriented boxes require equal authoritative affine scales`.
- `BoxDecodeType::Ssd` selects the supported prepared SSD recipes. It does not infer a decoder
  from tensor shapes.

## Read outputs

- Outputs carry the model package's logical shape (for example `[1, 1000]` for a classifier).
  A Float32 output's format tag may be `EVXX_FLOAT32` instead of `FP32`, so decode by dtype and
  shape.
- A detection result is a `Sample` of kind `TensorSet` whose first tensor is the `BBOX`
  payload. The reference examples also accept a `Sample` of kind `Tensor`. Decode it with
  `decode_bbox_tensor(tensor, width, height, top_k, strict)`
  (`pyneat.detections.decode_bbox_tensor` in Python). Each `Box` has `x1`, `y1`, `x2`, `y2`,
  `score`, and `class_id`.
  - The boxes are already in the pixels of the frame the model received. `width` and `height`
    are that frame's size, and `decode_bbox_tensor` clamps boxes to it.
  - With `strict = true`, a malformed payload or more boxes than `top_k` raises an error, and
    zero-area boxes are kept. With `false`, the box count is capped at `top_k` and zero-area
    boxes are dropped. The high-density example passes `true` with its `top_k`.
- Class labels come from a label file the application loads, one name per line, in class-ID
  order. `labels[box.class_id]` names a box. The high-density example loads the 80 COCO
  classes this way.
  - When a model scores class IDs with gaps, such as the 91 COCO class IDs DETR models score,
    give every ID a line and write a placeholder such as `N/A` for an ID that names no class.
    The IDs then still index the file.
- Oriented-box decoders emit `BBOX_OBB_V1`. [Application output](application-output.md)
  covers drawing them.
- On Neat Core 0.6.2, `decode_superpoint` returns keypoints in model-input pixels. Scale them
  to the source frame with the width and height of
  `Model::resolved_preprocess_plan().mla_contract`. This holds only after a `Stretch` resize
  that runs, which needs `resize.enable = On`, as above. A letterbox needs its padding removed
  first.
- **A centered letterbox rounds the other axis up.** When the host maps boxes back to the frame,
  or letterboxes images itself for the same model, it must place the image as Neat does. In Neat
  Core 0.6.2, the axis with the smaller scale fills the input, which is the long side for a square
  input. The other axis rounds up, computed in float32. The left or top padding is half the free
  space, rounded down, and the right or bottom padding takes the rest. A 1000x563 frame in a
  640x640 input fills 361 rows, with 139 rows above and 140 below.
- **One read per result:** in C++, copy float values with `copy_dense_bytes_tight_to(...)`.
  `data_ptr<T>()` requires mapped CPU storage and throws `tensor storage is not mappable` on
  some outputs, such as the RF-DETR transformer's `Owned` results. In Python,
  `to_numpy(copy=False)` reads a CPU result in place. `copy_payload_bytes()` makes another
  copy.
- **Keep a result, copy it:** a `to_numpy(copy=False)` view holds the output's zero-copy loan
  while any array sharing its memory lives, and `np.ascontiguousarray` of a matching array is
  the same memory. When an application keeps results, such as features collected over many
  images, read each with `to_numpy(copy=True)`, because the run stops delivering once its
  loan credits are used: `zero-copy output loan credits are exhausted`, after six
  `Model.run` results with the default options.
- `Tensor.from_numpy` rejects a read-only array, such as a NumPy view over the bytes from
  `copy_payload_bytes()`, with `BufferError: Cannot export readonly array`. Pass a writable
  array, for example a `.copy()` of only the plane you need.

## Run the model directly

- `model.run(inputs)` is the shortest synchronous path.
- `model.build(seed, Model::RouteOptions{}, run_options)` returns a `Model::Runner` for many
  pushes and pulls. In Python, call `model.build(seed, run_options=...)`. The `seed` holds
  tensors shaped by `input_specs()`, and the build runs it once. `push(...)` waits while the
  input queue is full. `pull(timeout_ms)` returns an empty `Sample` on a timeout or after the
  runner closes, which is false in Python. `close_input()` sends end-of-stream into the input
  and releases a push that is waiting. `close()` releases the runner.
- To use the model inside a larger `Graph`, add or connect `model.graph()` as one stage, as
  [graph topologies](graph-topologies.md) describes.
