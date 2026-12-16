# Tensor

This page describes the newest Neat Core. The installed headers and Python binding decide: check each name as SKILL.md says. Reading order: Pitfalls first, then Options for the options you set.

Contents: [What it is](#what-it-is), [When to use it](#when-to-use-it), [Minimal example](#minimal-example), [Options](#options), [Language differences](#language-differences), [Pitfalls](#pitfalls), [Used in](#used-in), [Source](#source)

## What it is

A `Tensor` is a block of numbers plus everything needed to interpret it:
element type, shape, strides, where it lives, and what the numbers mean. It is
the payload inside a `Sample`, and `TensorList` is just
`std::vector<Tensor>` for the multi-input and multi-output cases.

A `Tensor` does not own its bytes directly. `storage` is a shared handle to a
`TensorBuffer`, and several tensors can view the same storage at different
offsets. That is what makes zero-copy possible, and it is also the source of
the one pitfall in this area that will stall your pipeline.

`TensorMemory` says where storage is allocated when you create a tensor.
`OutputMemory` — a `RunOptions` field — says whether tensors you pull share the
producer's storage or are copied. `Mapping` is the scoped window through which
C++ reads or writes the bytes.

## When to use it

Every application touches tensors: you build them to push, and you read them
after you pull.

To create one, pick the call that matches what you already hold:
`Tensor::from_cv_mat` in C++, `Tensor.from_numpy` or `Tensor.from_torch` in
Python. To read one, use a `Mapping` in C++ when you want to avoid a copy, or
`copy_dense_bytes_tight()` / `copy_payload_bytes()` when a copy is fine and
simpler. In Python there is no mapping — use `to_numpy()` or one of the copy
helpers.

Set `output_memory` on `RunOptions` rather than converting tensors after the
fact. `ZeroCopy` is the fast path and what the realtime examples use; `Owned`
is the one to pick when you need pulled tensors to outlive the frame they came
from.

## Minimal example

C++

```cpp
// Zero-copy read: the Mapping holds the producer's buffer loan.
if (tensor.is_contiguous() && tensor.dense_bytes_tight() > 0) {
  const auto mapping = tensor.map_read();
  const cv::Mat patches(rows, cols, CV_32F, mapping.data);
  return score(patches);  // Mapping releases the loan at end of scope.
}
return score_from_copy(tensor.copy_dense_bytes_tight());
```

Python

```python
tensor = pyneat.Tensor.from_numpy(
    frame, copy=True,
    image_format=pyneat.PixelFormat.BGR,
    memory=pyneat.TensorMemory.CPU,
)
run.push([tensor])
# Reading back: no Mapping in Python, so copy out.
arr = np.frombuffer(out_tensor.copy_dense_bytes_tight(), dtype=np.float32)
```

Complete flow: `high-density-multi-stream-object-detector` in the installed examples

## Options

### `Tensor` fields

| Field | C++ | Python | Default | What it does | Why and when to use it |
|---|---|---|---|---|---|
| Storage | `storage` | `storage` (read-only) | null | Shared handle to the `TensorBuffer` holding the bytes. | In C++ you map through it. Treat it as opaque otherwise; several tensors may share one. |
| Element type | `dtype` | `dtype` | `TensorDType::UInt8` | Element type. | Always check it before reinterpreting bytes. A model output is often `Float32` while an image input is `UInt8`. |
| Shape | `shape` | `shape` | empty | Per-dimension sizes. | The first thing to read on a model output. |
| Strides | `strides_bytes` | `strides_bytes` | empty | Per-dimension strides in bytes. **Empty means compact row-major derived from shape and dtype**, not "no strides". | Only set it when you are describing a padded or non-contiguous buffer. |
| Byte offset | `byte_offset` | `byte_offset` | `0` | Offset from the start of `storage` to this tensor's first element. | How two tensors view one buffer. The mapping applies it for you, once. |
| Axis roles | `axis_semantics` | `axis_semantics` | empty | Per-axis role tags (N/D/H/W/C/Unknown). | The modern way to say which axis is which. Prefer it over `layout`. |
| Legacy layout | `layout` | `layout` | `TensorLayout::Unknown` | Coarse layout token. Transitional. | Prefer `axis_semantics`. Still needed when a Python creation call wants a layout hint. |
| Device | `device` | `device` | default | Where the tensor lives. | Check it before assuming a CPU pointer is valid. |
| Semantic | `semantic` | `semantic` | default | What the numbers represent — image, audio, tessellated, and so on. | Distinguishing an image tensor from a plain feature tensor. |
| Planes | `planes` | `planes` | empty | Per-plane records for composite formats. Empty for dense tensors. | NV12 has Y + UV; I420 has Y + U + V. Use the plane helpers rather than assuming one block. |
| Read-only | `read_only` | `read_only` | `true` | When true the framework refuses mutable data access. | **Defaults to true.** Set it false deliberately if you intend to write into the tensor. |
| Route metadata | `route` | `route` | default | Output identity in multi-output models. | Matching a tensor to a model output. |

### `TensorMemory`

Placement for tensors you create that own their storage. C++ alias: `Memory`.

| Value | C++ | Python | What it does | Why and when to change it |
|---|---|---|---|---|
| DSP | `TensorMemory::DSP` | `pyneat.TensorMemory.DSP` | DDR from the SiMa allocator that the DSP (EV74) can address. The default for new owning creators. | The right default for data headed into the accelerator. |
| CPU | `TensorMemory::CPU` | `pyneat.TensorMemory.CPU` | Ordinary malloc-backed host memory. | A frame you are about to manipulate on the host, or a short-lived push buffer. |
| MLA | `TensorMemory::MLA` | `pyneat.TensorMemory.MLA` | DMS0-backed, when the runtime allocator is available. | Advanced placement for MLA-adjacent work. |
| Auto | `TensorMemory::Auto` | `pyneat.TensorMemory.Auto` | Let the runtime choose. | When you have no reason to care. |
| EV74 (deprecated) | `TensorMemory::EV74` | `pyneat.TensorMemory.EV74` | Deprecated alias of `DSP`, with the same value. | Never in new code. Use `DSP`. |
| A65 (deprecated) | `TensorMemory::A65` | `pyneat.TensorMemory.A65` | Deprecated alias of `CPU`. Core places it as it places `CPU`. | Never in new code. Use `CPU`. |

The enum order differs between the languages. In C++, `DSP` is first and has
the value zero. The Python binding lists `Auto` first. Do not rely on the
integer value.

### `OutputMemory` (a `RunOptions` field)

| Value | C++ | Python | Default | What it does | Why and when to change it |
|---|---|---|---|---|---|
| Auto | `OutputMemory::Auto` | `pyneat.OutputMemory.Auto` | the default | Retains standard DMA-BUF output storage and certified CPU-only terminal pools; other storage follows the preset's policy. | Leave it unless you know which of the two you want. The preset decides: `Realtime` and `Balanced` default to sharing storage, `Reliable` does not. |
| ZeroCopy | `OutputMemory::ZeroCopy` | `pyneat.OutputMemory.ZeroCopy` | — | Pulled tensors share the producer's storage. Retained tensors and their mappings hold producer-buffer loans. It does not make the storage DSP-accessible: that takes `OutputOptions::placement`. | The fast path. Choose it when you consume each frame promptly and release it. With `OutputPlacement::DSP`, leave the default `Auto`, which delivers the same way. |
| Owned | `OutputMemory::Owned` | `pyneat.OutputMemory.Owned` | — | Copies into independent framework-owned system memory, holding no producer loan and using no device (CMA) memory. The build rejects it for an output with `OutputPlacement::DSP`. | Choose it when a pulled tensor must outlive its frame — buffering results, handing them to another thread, or keeping a history. Pay one copy to stop worrying about loans. |

### Reading and writing

| Call | C++ | Python | Default | What it does | Why and when to use it |
|---|---|---|---|---|---|
| Map for access | `map(MapMode)` | not available | — | Opens a scoped CPU window over the bytes. | The zero-copy read path in C++. |
| Map for reading | `map_read()` | not available | — | `map(MapMode::Read)`. | The common case; the framework may skip cache invalidation when the buffer is known clean. |
| View | `view(MapMode = Read)` | not available | `Read` | Mapping variant respecting named-segment view bounds. | Segmented buffers. |
| Copy dense bytes | `copy_dense_bytes_tight()` | `copy_dense_bytes_tight()` | — | Returns a tight copy of a dense tensor's bytes. | The simple read path, and the only one in Python. Pair with `dense_bytes_tight()` to size a buffer. |
| Copy payload bytes | `copy_payload_bytes()` | `copy_payload_bytes()` | — | Copies the payload including composite planes. | NV12 or I420 output you want as one block. |
| Copy into your buffer | `copy_dense_bytes_tight_to(dst, n)`, `copy_payload_bytes_to(dst, n)` | not available | — | Same, into memory you own. | Avoiding an allocation per frame in C++. |
| To numpy | not available | `to_numpy(copy=False)` | `copy=False` | Views the tensor as a numpy array through DLPack. A `BFloat16` tensor comes back as an independent `float32` copy, which holds no loan. The view holds the tensor's zero-copy loan for as long as any array sharing its memory lives, and `np.ascontiguousarray` or `astype(copy=False)` of an array that already has the layout and dtype returns that memory. | The idiomatic Python read. Pass `copy=True` when the array must outlive the tensor: a run whose outputs are still viewed stops delivering once its loan credits are used, with `zero-copy output loan credits are exhausted`, after six `Model.run` results with the default options. |
| From numpy | not available | `Tensor.from_numpy(array, copy=False, layout=None, image_format=None, memory=None, byte_format=None)` | `copy=False` | Builds a tensor from an array. | The idiomatic Python push path. `copy=True` with `memory=CPU` when the array is transient. `copy` matters only for `CPU`: `DSP`, the default for `memory=None`, and `MLA` always copy. |
| From torch | not available | `Tensor.from_torch(...)` / `from_pytorch(...)`, `to_torch(...)` | `copy=False` | PyTorch interop through DLPack; a non-CPU torch tensor is moved to CPU first. | Feeding a model from an existing torch pipeline. |
| From a Python list | not available | `Tensor.from_list(data, shape=None, dtype=None, ...)` | copies | Builds from a sequence, routed through `from_numpy`. Int lists become `int32`, since `int64` is not a device dtype. | Small hand-written inputs and tests. |
| From a `cv::Mat` | `Tensor::from_cv_mat(mat, fmt, memory)` | not available | `fmt = BGR`, `memory = DSP` | Copies the matrix into `memory`. `from_cv_mat_view(mat, fmt)` wraps it on the CPU without a copy. | The C++ push path in the shipped examples. |
| From a vector | `Tensor::from_vector(data, shape, memory)` | not available | `memory = DSP` | Copies a `std::vector` of `float`, `uint8_t`, `int8_t`, `uint16_t`, `int16_t` or `int32_t` into `memory`. | Model inputs you fill yourself. There is no BF16 overload: pass `uint16_t` bits and set `dtype` to `TensorDType::BFloat16` afterwards. |
| `cv::Mat` views | `map_cv_mat_view(fmt)`, `to_cv_mat_copy(fmt)` | not available | — | Mapping bundled with a non-owning `cv::Mat`, or a copy. | C++ post-processing with OpenCV. |
| Move across devices | `to(Device)`, `cpu()`, `dsp()`, `mla(force)`, `to_cpu_if_needed()` | `cpu()`, `dsp()`, `mla(force=False)`, `to_cpu_if_needed()` | `force=False` | Returns the tensor on another device. `dsp()` returns a tensor already in DSP-accessible memory unchanged and copies any other into it. `cvu()` is its deprecated alias. | `cpu()` is the explicit conversion out of device storage. `to(Device)` is C++ only. For a tensor pulled from another graph's `Output` and pushed into a separately built graph or `Model::Runner` whose input stage runs on the DSP, which `AUTO` picks whenever the DSP can run it, set that output's `placement` to `OutputPlacement::DSP` instead of calling `dsp()`. That saves the copy when Core allocates the output, see [Output](../outputs/output-node.md). |
| Normalise layout | `contiguous()`, `clone()` | `contiguous()`, `clone()` | — | Compact copy, or an independent copy. | `contiguous()` before handing bytes to code that assumes row-major; `clone()` to break a loan. |
| Shape questions | `is_dense()`, `is_composite()`, `is_contiguous()`, `has_axis_semantics()`, `axis_semantics_match_shape()` | same | — | Predicates on the layout. | Guard a mapping with `is_contiguous()`, as the examples do. |
| Image questions | `width()`, `height()`, `channels()`, `image_format()`, `is_nv12()`, `is_i420()` | same | — | Image-specific accessors. | Deciding how to convert a decoded frame. |
| Plane access | `plane(role)`, `try_plane(role)`, `has_plane(role)` | `has_plane(role)` | — | Per-plane records for composite formats. | NV12 and I420 handling. `plane()` throws when absent; `try_plane()` returns null. |
| NV12 / I420 helpers | `map_nv12_read()`, `nv12_required_bytes()`, `copy_nv12_contiguous[_to]()`, and the I420 equivalents | not available | — | Format-specific read helpers. | Converting a decoded frame without writing the plane arithmetic yourself. |
| Validate | `validate(std::string*)` | `validate()` | — | Checks internal consistency. | Debugging a tensor you built by hand. |
| Debug | `debug_string()`, `to_text()`, `from_text()` | `debug_string()`, `to_text()`, `from_text()`, `__repr__` | — | Human-readable forms. | Logging what you actually received. |

### `MapMode`

| Value | C++ | Python | What it does | Why and when to change it |
|---|---|---|---|---|
| Read | `MapMode::Read` | not available | Read-only; the framework may skip cache invalidation when the buffer is known clean. | The default for consuming output. |
| Write | `MapMode::Write` | not available | Write-only; skips read-back and flushes cache on unmap. | Filling a tensor you created. |
| ReadWrite | `MapMode::ReadWrite` | not available | Both; treated as full ownership for the mapping's lifetime. | In-place modification. |

### `Mapping`

| Field | C++ | Python | Default | What it does |
|---|---|---|---|---|
| Data pointer | `data` | not available | null | CPU-readable pointer, valid for the `Mapping`'s lifetime. |
| Size | `size_bytes` | not available | `0` | Size of the mapped region. May include trailing backing bytes, so compare against `dense_bytes_tight()` rather than trusting it as the payload size. |
| Unmap callback | `unmap` | not available | unset | Runs in the destructor: cache flush and refcount decrement. |
| Keepalive | `keepalive` | not available | unset | Lifetime guard ensuring the storage outlives the mapping. |

`Mapping` is move-only; copying is deleted, and the destructor releases the
mapping. There is no Python equivalent — Python reads through DLPack or the
copy helpers.

## Language differences

**There is no `Mapping` or `MapMode` in Python.** Zero-copy reads are a C++
capability. Python reads either through DLPack (`to_numpy`, `to_torch`,
`__dlpack__`) or by copying (`copy_dense_bytes_tight`, `copy_payload_bytes`).

**`__dlpack__` only supports dense tensors** and raises for composite ones, so
an NV12 output cannot go straight to numpy. Use `copy_payload_bytes()` and do
the plane arithmetic, as the superpoint example does.

**Python's `copy_payload_bytes()` copies the frame twice.** The binding
copies the payload into a C++ buffer with the C++
`copy_payload_bytes()`, then copies that buffer into the `bytes` it returns.
C++ reads the same planes with no copy through `map_nv12_read()`.

**`__dlpack_device__` always reports CPU**, whatever `device` says. Call
`cpu()` or `to_cpu_if_needed()` before handing a device tensor to numpy or
torch rather than trusting the DLPack device.

**Python adds framework interop that C++ does not have**: `from_numpy`,
`to_numpy`, `from_torch`/`from_pytorch`, `to_torch`/`to_pytorch`,
`from_dlpack` and `from_list`, all defined in `python/pyneat/_wrappers.py` on
top of the bound `_from_dlpack_capsule`.

**C++ has OpenCV and format helpers that Python does not**: `from_cv_mat`,
`map_cv_mat_view`, `to_cv_mat_copy`, the NV12/I420 map and copy helpers, the
`_to(dst, n)` copy-into-your-buffer variants, and `to(Device)`.

**Python's creation calls take a `layout` hint** and infer one when you omit
it; passing `byte_format` forces `TensorLayout::Unknown`. C++ sets the field
directly.

## Pitfalls

**A retained zero-copy tensor stalls the pipeline.** Under
`OutputMemory::ZeroCopy`, a pulled tensor and any `Mapping` over it hold a loan
on the producer's buffer pool. Hold several frames' worth and the pool runs
out and the producer blocks. Symptom: no output arrives, and after 5 seconds
`Run::pull` logs `zero-copy output loan credits are exhausted` with the credit
limit, six for `Model.run` with the default options. A Python
`to_numpy(copy=False)` view holds the loan the same way. Fix: scope the
mapping tightly and copy out what you need to keep. If you must keep tensors,
use `OutputMemory::Owned`, `clone()` them, or in Python `to_numpy(copy=True)`.
`Owned` is rejected for an output with `OutputPlacement::DSP`.

**A Python loop variable holds the previous sample across the next `pull`.**
`sample = run.pull(...)` rebinds `sample` only after `pull` returns, so under
`ZeroCopy` the previous sample's buffers stay loaned while the loop waits. A
sample that carries a camera frame then slows the camera: on a Modalix DevKit,
MLA 1 GHz, a 1920 × 1080 camera at 30 fps on a `RealtimeLatestByStream` link
gave 20 results per second. Fix: `del sample` at the end of each iteration,
which gave 30.

**`strides_bytes` being empty does not mean "contiguous unknown".** It means
compact row-major derived from `shape` and `dtype`. Code that checks
`strides_bytes.empty()` to decide whether strides matter will read a padded
tensor wrongly in the other direction. Use `is_contiguous()`, which handles
both cases.

**`mapping.size_bytes` can be larger than the payload.** The mapped extent may
include trailing backing bytes. Both examples guard with
`mapping.size_bytes >= tensor.dense_bytes_tight()` and then use the tight size.
Symptom: garbage at the end of a buffer you sized from `size_bytes`.

**`read_only` defaults to `true`.** A tensor you construct and expect to fill
will refuse mutable access until you clear it. Symptom: a write path that
fails on a tensor that looks fine.

**Mapping a non-contiguous tensor and treating it as a flat block is wrong.**
Both examples check `is_contiguous()` first and fall back to a copy otherwise.
`contiguous()` gives you a compact copy when you need one.

**`Tensor.from_numpy` rejects a read-only array.** A NumPy view over
`bytes`, such as one over `copy_payload_bytes()`, fails with
`BufferError: Cannot export readonly array ...`, because pyneat exports
through `__dlpack__()` without `max_version`. Fix: pass a writable array, for
example a `.copy()` of only the plane you need.

**A tensor list may use at most 16 allocations.** Core sends one list as one
GStreamer buffer, which holds at most 16 memories, and each separately
allocated tensor takes one. Tensors that share storage take one together.
Symptom: `run` fails with `tensor-set envelope exceeds GStreamer's memory-slot
limit`, as a speech encoder with 74 state inputs did on a DevKit. Fix: make the
tensors views of one allocation. Python has no view call: assign the
allocation to a `pyneat.Sample`'s `tensor`, read `sample.tensor` back, and set
its `dtype`, `shape`, `strides_bytes = []`, and `byte_offset`. A run's own
outputs, fed back as the next call's inputs, already share a few allocations.

**`Tensor.from_numpy` sets no NV12 planes.** A tensor
from `Tensor.from_numpy(..., image_format=PixelFormat.NV12)` carries no Y and
UV planes. Passed to `Model::benchmark` on a DevKit with Neat Core 0.6.2, it
failed with `map_nv12_read: missing Y/UV planes`. Fix: set `planes` yourself:
a Y plane of `h` rows, then an interleaved UV plane of `h / 2` rows, each `w`
bytes.

```python
buf = np.empty((h * 3 // 2, w), np.uint8)  # fill: Y rows, then UV rows
tensor = pyneat.Tensor.from_numpy(buf)  # copied into DSP memory
image = pyneat.ImageSpec()
image.format = pyneat.PixelFormat.NV12
semantic = tensor.semantic
semantic.image = image
tensor.semantic = semantic
y, uv = pyneat.Plane(), pyneat.Plane()
y.role, y.shape, y.strides_bytes, y.byte_offset = pyneat.PlaneRole.Y, [h, w], [w, 1], 0
uv.role, uv.shape, uv.strides_bytes = pyneat.PlaneRole.UV, [h // 2, w], [w, 1]
uv.byte_offset = w * h
tensor.shape, tensor.planes = [h, w], [y, uv]
options = pyneat.BenchmarkOptions()
options.inputs = [tensor]
report = model.benchmark(options)
```

**`int64` numpy arrays are not a device dtype.** `from_list` maps Python int
lists to `int32` for you, but `from_numpy` on an explicitly `int64` array does
not. Cast before pushing.

**The old placement names warn.** `TensorMemory::EV74`, `TensorMemory::A65`
and `Tensor::cvu()` give a C++ deprecation warning at compile time. Python
warns (`DeprecationWarning`) for `TensorMemory.EV74`, `TensorMemory.A65` and
`Tensor.cvu()`. Use `DSP`, `CPU` and `dsp()`.

**`data_ptr<T>()` throws on storage that is not mapped.** It requires mapped
CPU storage and throws `tensor storage is not mappable` on some outputs, such
as the RF-DETR transformer's `Owned` results. Fix: copy float values with
`copy_dense_bytes_tight_to(...)`.

**A decoded frame read on the host has decoder padding.** A 1080p NV12 frame
has 2048-byte rows, and its UV plane starts after 1088 rows. A slice of
`copy_payload_bytes()` to `width * height * 3 / 2` bytes corrupts the image.
Fix: pack the frame with `tensor.contiguous().copy_payload_bytes()`, or read
each plane at its `byte_offset` and `strides_bytes`. Test host-side frames at
1080p, because 720p rows are unpadded and only the colors shift there. In C++,
`map_nv12_read()` gives views of the Y and UV planes with no copy, and
`cv::cvtColorTwoPlane` converts from them. In Python the planes are strided
views of the copied bytes.

**Python reads a three-axis array as an image.** Without a `layout`,
`Tensor.from_numpy` infers one from the shape: a first axis of 1, 3 or 4 gives
`CHW`, so the last axis becomes the width. On a DevKit, a `[1, 64, 768]` text
embedding failed with `input width 768 exceeds configured capacity 64`, and a
`[1, 80, 512]` input with `input width 512 exceeds configured capacity 80`.
Fix: pass the layout, `Tensor.from_numpy(array, layout=pyneat.TensorLayout.HWC)`
for these arrays, or add a leading axis of 1, which leaves the layout
`Unknown`. Both ran on a DevKit. The inference is in Core's
`python/pyneat/_wrappers.py`, `_infer_layout`.

## Used in

- `patchcore-anomaly-detector` in the installed examples — `to_numpy(copy=True)` on `Model::run` outputs it keeps, C++ `copy_dense_bytes_tight_to`
- `high-density-multi-stream-object-detector` in the installed examples — `map_read()` with a copy fallback, `ZeroCopy` output
- `superpoint-feature-extractor` in the installed examples — the Y plane of a pulled NV12 frame (C++ a `cv::Mat` view over `map_nv12_read()`, Python `planes` and `copy_payload_bytes`) as a `GRAY8` tensor in the default `TensorMemory::DSP`
- `face-recognizer` in the installed examples — an NV12 frame converted to RGB from a `map_nv12_read()` view in C++ and from strided views of `copy_payload_bytes()` in Python, and C++ `copy_dense_bytes_tight_to` on the model outputs
- `tracked-object-describer` in the installed examples: an NV16 frame's two planes read as strided views of `copy_payload_bytes()` and converted to RGB, Python
- `pointpillars-lidar-detector` in the installed examples: C++ `from_vector` of `uint16_t` bits relabelled `BFloat16`, and BF16 model outputs read by `strides_bytes`
- `image-classification-explorer` in the installed examples — Python `to_numpy(copy=True)` and C++ `copy_dense_bytes_tight_to` (through `sima_examples::tensor_to_floats`) on the class scores `Model::run` returns

## Source

- C++ header: `include/pipeline/Tensor.h` (`TensorList`),
  `include/pipeline/TensorCore.h` (`Tensor`, `TensorMemory`, `Memory`,
  `MapMode`, `Mapping`, `PlaneRole`, `TensorBuffer`),
  `include/pipeline/TensorTypes.h` (`TensorDType`, `TensorLayout`,
  `TensorAxisSemantic`), `include/pipeline/Run.h` (`OutputMemory`)
- Python binding: `python/src/module.cpp`, `nb::class_<Tensor>`,
  `nb::enum_<TensorMemory>`, `nb::enum_<OutputMemory>`;
  `python/pyneat/_wrappers.py` for `from_numpy`, `to_numpy`, `from_torch`,
  `to_torch`, `from_dlpack`, `from_list`
- Core docs: `docs/develop-apps/development-workflow/core_types.mdx`, and
  `data_formats.md` and `memory_model.md` (memory placement between stages) under
  `docs/develop-apps/advanced-concepts/data-model-contracts/`.
  `include/pipeline/TensorSpec.h` holds `TensorSpec`
