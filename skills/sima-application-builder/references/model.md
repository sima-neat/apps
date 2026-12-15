# Model

`Model` loads a compiled model archive and assembles its route: preprocessing, inference, and
box decoding. Use that route as it is. A route rebuilt by hand loses the adapters the archive
requires. `include/model/Model.h` and Core's `docs/develop-apps/development-workflow/model.mdx`
define every option named here. [Python spellings](api-surface-map.md#python-spellings) converts the C++ names used here.

**Contents**

- [Choose a model](#choose-a-model)
- [Construct and configure](#construct-and-configure)
- [Detection settings](#detection-settings)
- [Read outputs](#read-outputs)
- [Run the model directly](#run-the-model-directly)

## Choose a model

This skill's `scripts/model_numbers.py` reads the public
[Model Browser](https://developer.sima.ai/models/) registry directly. It needs network access,
sima-cli 2.1.22 or newer and Python's standard library.

- `--tasks` lists the task names. `--task <task>` compares every model for that task, and
  `--model <model-id>`, repeated, compares the models you have in mind. `--variant w8a8`
  keeps one variant, and `--json` adds the measured route's settings.
- Run `--task` for the request's task before you choose. A model with a special input is
  listed under its task: a detector that takes the names to find as text, such as
  `yolo_world_l`, is under `object_detection`.
- Each row gives a variant's rate in inferences per second, latency in ms, estimated SoM
  power, accuracy, and license. Quote the rate as inferences or frames, never as detections,
  because one inference returns any number of objects. A model with several measured parts, such as an image and a text encoder, gets
  a row per part. An LLM or VLM gets its time to first token and token rates per workload.
  For speech recognition (ASR) models, see [GenAIModel](genai.md#genaimodel).
- The workload line under a row is the registry's own text for what it measured, such as one
  still image in a 1280x720 frame. It says which CPU work is in the numbers and whether
  accuracy used a separate route. The registry records no MLA clock.
- The rate may keep several items in flight. An application that pushes one item and waits
  for its result gets about 1000 / latency. The workload text tells which. When one loop runs
  two models in turn, add their latencies: a 22 ms and a 10 ms model give at most 31 results
  per second before the host work between them.
- The accuracy is the task's main metric. `n=evaluated/available` means that the run covered
  only part of the dataset.
- The license shows whether it allows redistribution. A `restricted` license, such as
  AGPL-3.0-only, needs the customer's decision before the plan uses the model. For every model
  you propose, name the license and say when it is restricted, so that the customer checks its
  terms. A model the customer already runs needs no license note. Do not paraphrase a license or judge whether the customer's use complies.
  `no download` means that sima-cli cannot download the model.
- `numbers withheld` means that the registry's benchmark did not measure a build that sima-cli
  lists. Measure that model on the DevKit.
- A speculative-decoding LLM, such as `qwen3_4b_dflash`, runs a draft model whose tokens its
  base model checks. Its numbers cover both models. Its benchmark also ran the base model alone.
- A compiled model's archive is named `<model-id>_<variant>_mpk.tar.gz`. Pass that model ID
  and variant to find its numbers.
- **The model's own page** is `models/<model-id>/README.md` in the public
  [models repository](https://github.com/sima-neat/models/tree/main/models). Read it with
  `curl -fsSL https://raw.githubusercontent.com/sima-neat/models/main/models/<model-id>/README.md`.
  It gives the inputs and outputs, the files the package adds, and the work the application
  does before and between the model's parts, such as tokenizing a prompt or filling the next
  model's inputs. `scripts/` beside it shows that work in code. Read the page for a model
  with several parts, and for one that no installed example runs.
- **Offer options in one table,** once the required rate is known. Each option carries its
  numbers. When the customer wants accuracy, recommend the most accurate model and variant
  that keeps the margin at the required rate. Compare the variants too, such as `w8a8`,
  `w8a16`, and `w16a16`, because each one trades accuracy for speed differently. Show the most
  accurate permissively licensed model that fits in the same table, or say that none fits.

### A model misses a KPI

When a model misses a KPI, by its numbers or on the DevKit, recommend an option that meets
every KPI. The options are a smaller model, a lower-precision variant, fewer streams or a
lower result rate per stream, a model graph changed with the `sima-model-optimization` skill,
or more DevKits. Give each option its numbers in that table, including the estimated streams one
DevKit carries at the model's rate and how many DevKits the full load needs. List keeping the model as a
trade-off, with the KPI it misses and by how much. Every option is an estimate until a DevKit
measures it, so never write that one works or delivers every frame. The customer chooses.

### A model the Model Browser lacks

- Tell the customer that the Model Browser lacks the model they named, or that sima-cli
  cannot download it, and show the closest models it has from `--task`. Use another model
  only after the customer agrees.
- Measure a compiled model with
  [Model::benchmark](../../sima-application-optimizer/references/measurement.md#modelbenchmark)
  on the DevKit.
- Compile a model that is not compiled yet in the Palette SDK first, after the customer
  consents to the steps you show, as the [skill's consent rule](../SKILL.md) says. This skill
  does not compile. Look at the skills you have before you name one. Take the steps from the
  `sima-model-surgery` and `sima-model-quantize-compile` skills when they are installed. When
  one is missing, say so, and take the steps from the Model Compiler documentation under
  [Software](https://developer.sima.ai/software), never from memory. An LLM or VLM goes to
  the `sima-llima-compile-run` skill when it is installed. Otherwise it goes to the LLiMa
  documentation, as an ASR model does.
- State the steps that remain. The model's speed, its accuracy, and which of its parts run on
  the accelerator are unknown until it is compiled and measured on the DevKit, so give no
  estimate of them.

### Download it

- `sima-cli models download --id <model-id> --variant <variant>` reads the `main` branch. It
  writes `models/<model-id>/<variant>/<model-id>_<variant>_default.zip`.
- Unpack it with `unzip -o <zip> -d models/<model-id>/<variant>` and load the
  `<model-id>_<variant>_mpk.tar.gz` inside, not the ZIP.
  A model with several parts holds one `<model-id>_<variant>_<part>_mpk.tar.gz` for each
  part, beside the files its page names.
- `sima-cli models list --branch main --json` lists what `main` publishes. Use only the
  variants the Model Browser offers. A model missing from `main` has not been promoted yet.

### Match the measured route

`--json` shows the Preproc and SimaBoxDecode settings of the route the registry measured for
performance. Most workloads use that route for accuracy too. Then set the same preprocessing
in `Model::Options`, and the application feeds the model the way the registry did.

Some workloads say that accuracy uses a separate route, such as CLIP's resize and crop. For
those, the performance settings reproduce the speed, not the accuracy. Use the model's own
training preprocessing, as [Construct and configure](#construct-and-configure) says, and check the
accuracy on the DevKit.

| Registry setting | `Model::Options` |
|---|---|
| `normalize` `false` | `preprocess.normalize.enable = AutoFlag::Off` |
| `channel_mean` `[0, 0, 0]` and `channel_stddev` `[1, 1, 1]`, with `aspect_ratio` `true` and `pad_value` `114` | `preprocess.preset = NormalizePreset::COCO_YOLO`, which also sets that letterbox |
| `channel_mean` `[0.485, 0.456, 0.406]` and `channel_stddev` `[0.229, 0.224, 0.225]` | `preprocess.preset = NormalizePreset::ImageNet` |
| Any other `channel_mean` and `channel_stddev`, including `[0, 0, 0]` and `[1, 1, 1]` with `aspect_ratio` `false`, as on SuperPoint's GRAY8 route | Explicit values, the same as the registry's, set as [Construct and configure](#construct-and-configure) says. The registry fed SuperPoint RGB and kept the red channel. This skill feeds it the NV12 Y plane, so its accuracy can differ from the Model Browser's |
| `aspect_ratio` | `true` is `preprocess.resize.mode = ResizeMode::Letterbox`, and `false` is `Stretch`. Set `resize.enable = On` with it, as [Construct and configure](#construct-and-configure) says |
| `pad_value` | `preprocess.resize.pad_value` |
| `padding_type` `CENTER` | The default placement, `LetterboxPlacement::Center` |
| `output_img_type` | `preprocess.color_convert.output_format` when it is not `RGB`, such as `BGR` for YOLOX |
| `scaled_width` and `scaled_height` | Nothing. Leave `resize.width` and `resize.height` at `0`, so the size comes from the model |
| `input_img_type` | Nothing. It is the benchmark's input. Set `color_convert.input_format` to your frames' format, such as `NV12` |
| `decode_type` | `decode_type`, the `BoxDecodeType` of that family, such as `yolo26` as `YoloV26`, `yolov8` as `YoloV8`, and `yolox` as `YoloX` |
| `top_k`, `detection_threshold`, and `nms_iou_threshold` | The performance workload's filter. The accuracy run's thresholds are not published. Set `top_k`, `score_threshold`, and `nms_iou_threshold` for the application, as [Detection settings](#detection-settings) says |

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
  Set no `preprocess.rescale_factor` with a preset. It selects a fixed FP32 arithmetic that
  rejects the default bilinear resize when the graph is built.
  The model's preprocessing then converts each NV12 frame on the DSP (EV74), so the decoder
  can hand it frames at the stream's own size. A USB webcam can deliver NV16 or YUYV instead,
  as [Cameras](cameras.md) says.
- **Images the application decodes itself,** such as an OpenCV `cv::Mat` or a NumPy array:
  set `preprocess.kind = InputKind::Image`, `preprocess.color_convert.input_format` to the
  image's pixel order (`BGR` for OpenCV), and the normalization the model was trained with.
  That is a `preprocess.preset`, or explicit `normalize.mean`, `stddev`, and
  `normalize.has_explicit_stats = true`. Without that flag, a preset replaces the values you
  set, and `enable` at `Auto` leaves normalize off. Neat never takes normalization from the
  model package. Without either setting, the MLA receives raw pixel values, which gives no
  error, only lower accuracy. Confirm that
  `resolved_preprocess_plan().effective.normalize.enable` is `On`.
- **A Python image:** an array's shape does not tell Core whether the pixels are RGB or BGR,
  and a bare NumPy array can fail at graph build because it lacks image format metadata. Pass
  a writable HWC array of bytes as an image tensor. The format names the bytes as they are.
  It does not reorder channels.

  ```python
  image = pyneat.Tensor.from_numpy(rgb, copy=True, image_format=pyneat.PixelFormat.RGB)
  outputs = model.run([image], timeout_ms=10000)
  ```

  `Tensor.from_numpy` rejects a read-only array, such as a NumPy view over the bytes from
  `copy_payload_bytes()`, with `BufferError: Cannot export readonly array`. Pass a writable
  array, for example a `.copy()` of only the plane you need.
- **A model with one gray input channel** (SuperPoint) takes no NV12: pull the NV12 frames and
  run their Y plane as `GRAY8` through a `Model::Runner`.
- When frames reach the model as NV12, do not set `ResizeMode::Crop`: the run fails with
  `[misconfig.kernel_request]`. Letterbox or stretch them.
- When frames reach a model through `VideoConvert`, or `SimaDecode` with `raw_output = false`,
  the model failed on a DevKit with `GstSimaMeta needs nonnegative frame-id and timestamp`.
  Convert on the host and run a `Model::Runner`.
- `Stretch` or `resize.pad_value` alone leaves the image letterboxed with black padding
  (sima-neat/core#1721). Set `resize.enable = On` unless another option such as `Crop` or a
  typed `resize.interpolation` enables resizing. Leave `resize.width` and `resize.height` at
  `0` to use the model size. `COCO_YOLO` forces `Letterbox` with pad 114.
- When the model was trained on BGR, set `preprocess.color_convert.output_format = BGR`, and give
  `preprocess.normalize` mean and stddev in RGB order. They apply to pixels scaled to 0-1, so
  divide 0-255 statistics by 255. A wrong order or scale gives no error, only lower accuracy, so
  compare the outputs with a reference.
- **Tensors that already match `input_specs()`:** leave preprocessing unset. The archive's
  Cast, Quant, and Tess adapters stay automatic, and `preprocess.enable = Off` does not select
  MLA-only execution. Core's `model.mdx` covers raw tensor input.

### Reproduce an evaluation

To reproduce published predictions or accuracy, confirm the resize and crop that the evaluation
used before you choose a resize mode. The speed benchmark can stretch the image while the
accuracy evaluation crops it, as [Match the measured route](#match-the-measured-route) says.

- For a center crop of RGB or BGR images, set `preprocess.resize.mode = ResizeMode::Crop`
  (Python `pyneat.ResizeMode.Crop`) and `preprocess.resize.shorter_side` to the shorter edge
  before the crop. The model input sets the final crop size.
- If the evaluation uses antialiased bilinear sampling, set `preprocess.resize.interpolation`
  to `ResizeInterpolation::BilinearAntialiased`.
- Apply the transform once, either in the model's preprocessing or in the application.
- Compare the prepared pixels of one larger and one smaller image with the original evaluation
  before you attribute a score difference to the model. Two libraries can use the same filter
  name and produce different pixels.

## Detection settings

- Detection routes take `decode_type`, `score_threshold`, `nms_iou_threshold`, and `top_k` from
  `Model::Options`. Core's `docs/reference/boxdecode_decode_types.md` defines each value.
  - `score_threshold`: the lowest score a box needs. Zero keeps zero-score boxes.
    - When a tracker consumes the decoded boxes, keep `score_threshold` at or below the
      lowest score at which that tracker still matches a detection to an existing track.
      ByteTrack-style matching continues a track from a detection between its low and its high
      threshold, so a higher `score_threshold` breaks a track whenever its object's score
      dips. Nothing reports the mismatch at runtime, so assert the ordering in a test.
  - `top_k`: the most boxes per frame. Zero builds only when the model package supplies a cap.
  - `nms_iou_threshold`: zero keeps the value the model package carries. When the package
    carries none, `YoloV26` skips NMS and the other decoders suppress every overlapping box.
    Set an explicit value for any decoder that runs NMS.
- **Classes:** NMS keeps boxes of different classes, so one vehicle can come back as both a
  `car` and a `truck` box. Nothing in `Model::Options` filters or merges classes. Filter the
  decoded boxes by `class_id` in the application, and size `top_k` for every class. After a
  merge, such as car, truck, and bus into one vehicle class, suppress overlapping boxes again.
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
- **Logits or probabilities:** for a classifier, read the output contract in the model
  documentation, the export graph, or a verified reference. Never infer it from a sample,
  because a vector of logits can be nonnegative and can even sum to one. Apply softmax once
  across the classes for logits, and use probabilities directly. If the contract is unknown,
  report raw scores and ask for it before you claim probabilities.
- A detection result is a `Sample` of kind `TensorSet` whose first tensor is the `BBOX`
  payload. The reference examples also accept a `Sample` of kind `Tensor`. Decode it with
  `decode_bbox_tensor(tensor, width, height, top_k, strict)`
  (`pyneat.detections.decode_bbox_tensor` in Python). The result's `boxes` holds the boxes.
  Each `Box` has `x1`, `y1`, `x2`, `y2`, `score`, and `class_id`.
  - The boxes are already in the pixels of the frame the model received. `width` and `height`
    are that frame's size, and `decode_bbox_tensor` clamps boxes to it.
  - With `strict = true`, a malformed payload or more boxes than `top_k` raises an error, and
    zero-area boxes are kept. With `false`, the box count is capped at `top_k` and zero-area
    boxes are dropped.
- Class labels come from a label file the application loads, one name per line, in class-ID
  order. `labels[box.class_id]` names a box.
  - When a model scores class IDs with gaps, such as the 91 COCO class IDs DETR models score,
    give every ID a line and write a placeholder such as `N/A` for an ID that names no class.
- Oriented-box decoders emit `BBOX_OBB_V1`, which the axis-aligned `SimaRender` rejects. Draw
  oriented boxes in application code or send them as metadata.
- Set the SuperPoint decode profile that the model's page names. On a DevKit, one
  application's SuperPoint stage took 91 ms a frame with `SuperPointProfile::LightGlueV1` and
  27 ms with `MagicLeapDemoV1`, the profile the `superpoint_open` page names, with about the
  same number of matches.
- `decode_superpoint` returns keypoints in model-input pixels until sima-neat/core#1328 is
  fixed. Scale them to the source frame with the width and height of
  `Model::resolved_preprocess_plan().mla_contract`. This holds only after a `Stretch` resize
  that runs, which needs `resize.enable = On`, as above. A letterbox needs its padding removed
  first.
- **A centered letterbox rounds the other axis up.** When the host maps boxes back to the frame,
  or letterboxes images itself for the same model, it must place the image as Neat does. The axis
  with the smaller scale fills the input, which is the long side for a square input. The other
  axis rounds up, computed in float32. The left or top padding is half the free space, rounded
  down, and the right or bottom padding takes the rest. A 1000x563 frame in a 640x640 input
  fills 361 rows, with 139 rows above and 140 below.
- **One read per result:** in C++, copy float values with `copy_dense_bytes_tight_to(...)`.
  `data_ptr<T>()` requires mapped CPU storage and throws `tensor storage is not mappable` on
  some outputs, such as the RF-DETR transformer's `Owned` results. In Python,
  `to_numpy(copy=False)` reads a CPU result in place. `copy_payload_bytes()` makes another copy.
- **Keep a result, copy it:** a `to_numpy(copy=False)` view holds the output's zero-copy loan
  while any array sharing its memory lives, and `np.ascontiguousarray` of a matching array is
  the same memory. When an application keeps results, such as features collected over many
  images, read each with `to_numpy(copy=True)`, because the run stops delivering once its
  loan credits are used: `zero-copy output loan credits are exhausted`, after six
  `Model.run` results with the default options.

## Run the model directly

- `model.run(inputs)` reuses the first call's runner. A plain tensor that changes shape can
  fail with `tensor changes are not supported`. Resize to one size before calling `run`, or
  keep a separate model per shape. Tagged images can vary in size when dynamic preprocessing
  is enabled and each image fits its configured limits.
- `model.build(seed, Model::RouteOptions{}, run_options)` returns a `Model::Runner` for many
  pushes and pulls. In Python, call `model.build(seed, run_options=...)`. The `seed` holds
  tensors shaped by `input_specs()`, and the build runs it once. `push(...)` waits while the
  input queue is full. `pull(timeout_ms)` returns an empty `Sample` on a timeout or after the
  runner closes. In Python the result is then `None` or an empty `Sample`, depending on the
  Core version, so test it with `if not sample`. `close_input()` sends end-of-stream into the input
  and releases a push that is waiting. `close()` releases the runner.
- To use the model inside a larger `Graph`, add or connect `model.graph()` as one stage, as
  [graph topologies](graph-topologies.md) describes.
