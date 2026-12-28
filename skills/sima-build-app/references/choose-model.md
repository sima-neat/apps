# Choose the model

Decide which model and variant the application uses, and get its files.

**Contents**

- [Choose a model](#choose-a-model)
- [A model misses a KPI](#a-model-misses-a-kpi)
- [A model the Model Browser lacks](#a-model-the-model-browser-lacks)
- [Download it](#download-it)
- [Match the measured route](#match-the-measured-route)
- [Reproduce an evaluation](#reproduce-an-evaluation)
- [Know what the model returns](#know-what-the-model-returns)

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
- An error or an empty listing is not an answer. Run the command again, or name each size of
  the model's family with repeated `--model`, because the plan lists the alternatives.
- Each row gives a variant's rate in inferences per second, latency in ms, estimated SoM
  power, accuracy, and license. Quote the rate as inferences or frames, never as detections,
  because one inference returns any number of objects. A model with several measured parts, such as an image and a text encoder, gets
  a row per part. An LLM or VLM gets its time to first token and token rates per workload.
  A speech recognition (ASR) model gets the latency of one step and its power, with no rate
  and no accuracy. Its workload line says what one step is.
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
  When you set a restricted model against an allowed one, compare the models the plan can
  deliver, each with its published accuracy.
- **A model that takes another model's outputs** is published for one upstream model, such as
  a matcher for one keypoint extractor. Choose the variant whose page names the upstream model
  you use, because the published accuracy does not carry over to another pair, and a
  mismatched pair can fail outright.

## A model misses a KPI

When a model misses a KPI, by its numbers or on the DevKit, recommend an option that meets
every KPI. The options are a smaller model, a lower-precision variant, fewer streams or a
lower result rate per stream, a model graph changed with the `sima-model-optimization` skill,
or more DevKits. Give each option its numbers in that table, including the estimated streams one
DevKit carries at the model's rate and how many DevKits the full load needs. List keeping the model as a
trade-off, with the KPI it misses and by how much. Every option is an estimate until a DevKit
measures it, so never write that one works or delivers every frame. The customer chooses.

## A model the Model Browser lacks

- Tell the customer that the Model Browser lacks the model they named, or that sima-cli
  cannot download it, and show the closest models it has from `--task`. Use another model
  only after the customer agrees.
- Measure a compiled model with [Model::benchmark](core-api/model/benchmark.md#minimal-example)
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

## Download it

- `sima-cli models download --id <model-id> --variant <variant>` reads the `main` branch. It
  writes `models/<model-id>/<variant>/<model-id>_<variant>_default.zip` for compiled model
  packages. A LLiMa model comes as a folder instead, named after the model's display name, such
  as `models/Whisper Small` for `whisper_small`.
- Unpack a ZIP with `unzip -o <zip> -d models/<model-id>/<variant>` and load the
  `<model-id>_<variant>_mpk.tar.gz` inside, not the ZIP.
  A model with several parts holds one `<model-id>_<variant>_<part>_mpk.tar.gz` for each
  part, beside the files its page names.
- `sima-cli models list --branch main --json` lists what `main` publishes. Use only the
  variants the Model Browser offers. A model missing from `main` has not been promoted yet.

## Match the measured route

`--json` shows the Preproc and SimaBoxDecode settings of the route the registry measured for
performance. Most workloads use that route for accuracy too. Then set the same preprocessing
in `Model::Options`, and the application feeds the model the way the registry did.

Some workloads say that accuracy uses a separate route, such as CLIP's resize and crop. For
those, the performance settings reproduce the speed, not the accuracy. Use the model's own
training preprocessing, as [PreprocessOptions](core-api/model/preprocessing.md#options) says,
and check the accuracy on the DevKit.

| Registry setting | `Model::Options` |
|---|---|
| `normalize` `false` | `preprocess.normalize.enable = AutoFlag::Off` |
| `channel_mean` `[0, 0, 0]` and `channel_stddev` `[1, 1, 1]`, with `aspect_ratio` `true` and `pad_value` `114` | `preprocess.preset = NormalizePreset::COCO_YOLO`, which also sets that letterbox |
| `channel_mean` `[0.485, 0.456, 0.406]` and `channel_stddev` `[0.229, 0.224, 0.225]` | `preprocess.preset = NormalizePreset::ImageNet` |
| Any other `channel_mean` and `channel_stddev`, including `[0, 0, 0]` and `[1, 1, 1]` with `aspect_ratio` `false`, as on SuperPoint's GRAY8 route | Explicit values, the same as the registry's, set as [NormalizeSpec](core-api/model/preprocessing.md#normalize-normalizespec) says. The registry fed SuperPoint RGB and kept the red channel. This skill feeds it the NV12 Y plane, so its accuracy can differ from the Model Browser's |
| `aspect_ratio` | `true` is `preprocess.resize.mode = ResizeMode::Letterbox`, and `false` is `Stretch`. Set `resize.enable = On` with it, as [ResizeSpec](core-api/model/preprocessing.md#resize-resizespec) says |
| `pad_value` | `preprocess.resize.pad_value` |
| `padding_type` `CENTER` | The default placement, `LetterboxPlacement::Center` |
| `output_img_type` | `preprocess.color_convert.output_format` when it is not `RGB`, such as `BGR` for YOLOX |
| `scaled_width` and `scaled_height` | Nothing. Leave `resize.width` and `resize.height` at `0`, so the size comes from the model |
| `input_img_type` | Nothing. It is the benchmark's input. Set `color_convert.input_format` to your frames' format, such as `NV12` |
| `decode_type` | `decode_type`, the `BoxDecodeType` of that family, such as `yolo26` as `YoloV26`, `yolov8` as `YoloV8`, and `yolox` as `YoloX` |
| `top_k`, `detection_threshold`, and `nms_iou_threshold` | The performance workload's filter. The accuracy run's thresholds are not published. Set `top_k`, `score_threshold`, and `nms_iou_threshold` for the application, as [BoxDecodeType](core-api/model/decoding.md#options) says |

To compare the application's mAP with the Model Browser's, match the preprocessing above, and
use a low `score_threshold` and a high `top_k`. A high threshold or a small `top_k` drops
boxes that the mAP counts.

## Reproduce an evaluation

To reproduce published predictions or accuracy, confirm the resize and crop that the evaluation
used before you choose a resize mode. The speed benchmark can stretch the image while the
accuracy evaluation crops it, as [Match the measured route](#match-the-measured-route) says.

- For a center crop of RGB or BGR images, set `preprocess.resize.mode = ResizeMode::Crop`
  (Python `pyneat.ResizeMode.Crop`) and `preprocess.resize.shorter_side` to the shorter edge
  before the crop, as [ResizeSpec](core-api/model/preprocessing.md#resize-resizespec) says.
  The model input sets the final crop size.
- If the evaluation uses antialiased bilinear sampling, set `preprocess.resize.interpolation`
  to `ResizeInterpolation::BilinearAntialiased`.
- Apply the transform once, either in the model's preprocessing or in the application.
- Compare the prepared pixels of one larger and one smaller image with the original evaluation
  before you attribute a score difference to the model. Two libraries can use the same filter
  name and produce different pixels.

## Know what the model returns

- **Logits or probabilities:** for a classifier, read the output contract in the model
  documentation, the export graph, or a verified reference. Never infer it from a sample,
  because a vector of logits can be nonnegative and can even sum to one. Apply softmax once
  across the classes for logits, and use probabilities directly. If the contract is unknown,
  report raw scores and ask for it before you claim probabilities.
- **Class labels** come from a label file the application loads, one name per line, in class-ID
  order. `labels[box.class_id]` names a box.
  - When the model package ships no label file, copy the class list that the model's page or
    its source model publishes for the training dataset. Never type class IDs from memory, and
    check a few classes against a DevKit result.
  - When a model scores class IDs with gaps, such as the 91 COCO class IDs DETR models score,
    give every ID a line and write a placeholder such as `N/A` for an ID that names no class.
- **Detections:** choose the decoder and its thresholds as
  [BoxDecodeType](core-api/model/decoding.md#options) says, and read the boxes as
  [Reading the result](core-api/model/decoding.md#reading-the-result-the-decode-helpers)
  says. The page's Pitfalls cover a tracker behind the decoder, classes, pose, and oriented
  boxes.
- **Any other output:** read it as [Tensor](core-api/run/tensors.md#reading-and-writing) says.
  Take the outputs' number and order from the model's page, and check the number before you read
  one by position. The Model Zoo and the model browser can ship a package of the same name with
  different outputs.
