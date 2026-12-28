# ColorConvert

This page describes the newest Neat Core. The installed headers and Python binding decide: check each name as SKILL.md says. Reading order: Pitfalls first, then Options for the options you set.

Contents: [What it is](#what-it-is), [When to use it](#when-to-use-it), [Minimal example](#minimal-example), [Options](#options), [Language differences](#language-differences), [Pitfalls](#pitfalls), [Used in](#used-in), [Source](#source)

## What it is

`nodes::ColorConvert` is a node that converts raw frames from one pixel format
to another on the DSP (EV74), the board's vision processor, without a CPU copy. It
keeps the frame size. `ImageColorOptions` tells it which YUV color matrix,
range and chroma siting the frames use. Chroma siting is where each color
sample sits relative to the brightness samples.

This page covers only `ColorConvert`. `Resize` and `Normalization`, declared in
the same header, are not covered.

## When to use it

Use `ColorConvert` when the next node needs another pixel format or memory
layout than the frames have, for example to turn a USB camera's YUYV frames
into NV12 in the encoder's layout for a strict H.264
[VideoSender](../outputs/video-sender.md).

In front of a model, set the model's input format instead, because the
model's own preprocessing converts the color
([PreprocessOptions](../model/preprocessing.md)). To decode JPEG, H.264 or
H.265 frames, use `SimaDecode` ([decode-and-caps](decode-and-caps.md)).

## Minimal example

From `yuyv_video_graph` in `single-stream-object-detector`. `camera` is the
`UsbCameraInfo` that `usb_camera_info()` returned ([cameras](cameras.md)).
`options` is a `FromRaw` `VideoSenderOptions` whose
`SimaEncodeOptions::input_policy` is `EncoderInputPolicy::RequireDirect`
([VideoSender](../outputs/video-sender.md)).

C++

```cpp
neat::ColorConvertOptions convert;
convert.output_format = neat::ImageFormat::NV12;
convert.surface = neat::ImageSurfaceLayout::EncoderNv12;
convert.color = camera.color;
convert.color.output_siting = {neat::ImageChromaSiting::Cosited,
                               neat::ImageChromaSiting::Centered};
convert.input_colorimetry = camera.colorimetry;
neat::Graph graph("video");
graph.add(neat::nodes::ColorConvert(convert));
graph.add(groups::VideoSender(options));
```

Python

```python
convert = pyneat.ColorConvertOptions()
convert.output_format = pyneat.ImageFormat.NV12
convert.surface = pyneat.ImageSurfaceLayout.EncoderNv12
convert.color = camera.color
convert.color.output_siting = [pyneat.ImageChromaSiting.Cosited, pyneat.ImageChromaSiting.Centered]
convert.input_colorimetry = camera.colorimetry
graph = pyneat.Graph("video")
graph.add(pyneat.nodes.color_convert(convert))
graph.add(pyneat.groups.video_sender(options))
```

Complete flow: `single-stream-object-detector` in the installed examples

## Options

`ColorConvertOptions`

| Option | C++ | Python | Default | What it does | Why and when to change it |
|---|---|---|---|---|---|
| Output format | `output_format` | `output_format` | `ImageFormat::RGB` | Pixel format of the output frames | The next node reads another format. `single-stream-object-detector` sets `NV12` for the H.264 encoder |
| Color | `color` | `color` | `ImageColorOptions{}` | Matrix, range and chroma siting of the YUV input and output. See `ImageColorOptions` below | YUV input whose color is known, such as `usb_camera_info(...).color` for a YUYV camera |
| Surface | `surface` | `surface` | `ImageSurfaceLayout::Native` | Memory layout of the output rows | `EncoderNv12` for NV12 that a strict `VideoSender` encodes in place |
| Element name | `element_name` | `element_name` | `""` | GStreamer element name | A fixed name you want to find in `describe_backend()` output and error messages. Not changed in any shipped example |
| Input colorimetry | `input_colorimetry` | `input_colorimetry` | `""` | GStreamer colorimetry string of the source, whose primaries and transfer YUV output keeps. Empty describes the output from `color` alone | Set it to `usb_camera_info(...).colorimetry`, so a `RequireDirect` encoder signals the camera's colorimetry in the H.264 stream |

`ImageColorOptions`

| Option | C++ | Python | Default | What it does | Why and when to change it |
|---|---|---|---|---|---|
| Matrix | `matrix` | `matrix` | `ImageColorMatrix::Bt601` | YUV color matrix family | The source uses BT.709. Take it from `usb_camera_info(...).color` for a USB camera |
| Range | `range` | `range` | `ImageYuvRange::Full` | Full or limited YUV range | The source uses limited range. Take it from the camera's info |
| Input siting | `input_siting` | `input_siting` | `{Centered, Centered}` | Chroma siting of the input | The source's chroma is cosited |
| Output siting | `output_siting` | `output_siting` | `{Centered, Centered}` | Chroma siting of the output | The consumer expects another siting. `single-stream-object-detector` sets `{Cosited, Centered}` for the H.264 encoder, as Core's USB camera guide does |

`ImageFormat`

| Value | C++ | Python | What it does |
|---|---|---|---|
| RGB | `ImageFormat::RGB` | `pyneat.ImageFormat.RGB` | Packed 8-bit RGB |
| BGR | `ImageFormat::BGR` | `pyneat.ImageFormat.BGR` | Packed 8-bit BGR |
| Gray | `ImageFormat::GRAY8` | `pyneat.ImageFormat.GRAY8` | One 8-bit luma plane |
| NV12 | `ImageFormat::NV12` | `pyneat.ImageFormat.NV12` | 4:2:0 YUV, a luma plane and an interleaved chroma plane |
| I420 | `ImageFormat::I420` | `pyneat.ImageFormat.I420` | 4:2:0 YUV in three planes |
| NV16 | `ImageFormat::NV16` | `pyneat.ImageFormat.NV16` | 4:2:2 YUV, a luma plane and an interleaved chroma plane |

`ImageSurfaceLayout`

| Value | C++ | Python | What it does |
|---|---|---|---|
| Native | `ImageSurfaceLayout::Native` | `pyneat.ImageSurfaceLayout.Native` | Tightly packed RGB and GRAY rows, YUV pitches aligned to 16 bytes |
| Encoder NV12 | `ImageSurfaceLayout::EncoderNv12` | `pyneat.ImageSurfaceLayout.EncoderNv12` | The encoder's NV12 layout: a 64-byte-aligned pitch and the luma storage height rounded to eight rows. Valid only for NV12 |

`ImageColorMatrix`

| Value | C++ | Python | What it does |
|---|---|---|---|
| BT.601 | `ImageColorMatrix::Bt601` | `pyneat.ImageColorMatrix.Bt601` | The BT.601 YUV matrix, used by SD video |
| BT.709 | `ImageColorMatrix::Bt709` | `pyneat.ImageColorMatrix.Bt709` | The BT.709 YUV matrix, used by HD video |

`ImageYuvRange`

| Value | C++ | Python | What it does |
|---|---|---|---|
| Full | `ImageYuvRange::Full` | `pyneat.ImageYuvRange.Full` | YUV values use 0 to 255 |
| Limited | `ImageYuvRange::Limited` | `pyneat.ImageYuvRange.Limited` | Luma uses 16 to 235 and chroma 16 to 240 |

`ImageChromaSiting`

| Value | C++ | Python | What it does |
|---|---|---|---|
| Centered | `ImageChromaSiting::Centered` | `pyneat.ImageChromaSiting.Centered` | Each chroma sample sits between the luma samples it covers |
| Cosited | `ImageChromaSiting::Cosited` | `pyneat.ImageChromaSiting.Cosited` | Each chroma sample sits on its first luma sample |

## Language differences

- Python sets a siting pair from a list of two values, such as
  `[pyneat.ImageChromaSiting.Cosited, pyneat.ImageChromaSiting.Centered]`.

## Pitfalls

Read in the source, not verified on a device.

- **YUYV input converts only to RGB, BGR or NV12.** It also needs an even
  width and centered input chroma. Fix: pick one of those outputs and keep
  `input_siting` at its default.
- **`input_colorimetry` must agree with `color`.** It must name the primaries
  and the transfer function and match the matrix and range in `color`, and
  the node then rejects input caps with other colorimetry. Fix: take both from
  the same `usb_camera_info()` result.
- **`Graph::save` cannot store the camera's color.** A graph that carries
  `input_colorimetry` or `PreprocOptions::input_color` fails to save with
  `Graph JSON does not store PreprocOptions::input_color or ColorConvertOptions::input_colorimetry`.
  Fix: build such a graph in code.
- **The input size and format are fixed when the node first runs.** Building
  the same graph again does not reset them. Fix: construct a new node and
  graph to change them.

## Used in

- `single-stream-object-detector` in the installed examples: a USB camera's YUYV frames to NV12 in the encoder's layout for a strict H.264 `VideoSender`

## Source

- C++ header: `include/nodes/sima/ImageTransform.h`, `ColorConvertOptions`, `ImageColorOptions`, `ImageFormat`, `ImageSurfaceLayout`, `ImageColorMatrix`, `ImageYuvRange`, `ImageChromaSiting`, `nodes::ColorConvert`
- Python binding: `python/src/module.cpp`, `ColorConvertOptions`, `ImageColorOptions`, `ImageFormat`, `ImageSurfaceLayout`, `ImageColorMatrix`, `ImageYuvRange`, `ImageChromaSiting`, `nodes.color_convert`
- Core guide: `docs/develop-apps/advanced-concepts/data-model-contracts/image-transforms.md`
