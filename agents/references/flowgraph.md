# Drawing an Example's Graph Topology

An example's graph topology shows the parts `main.py` and `main.cpp` connect, at that altitude
only, and answers one question: "How does a frame move through `<example>`?". "Parts" below
says what it shows. Two readers see it in two forms:

- The README and the Apps Portal show it as an image, drawn from the example's
  `topology.json` with [`apps-draw-topology-image`](../skills/apps-draw-topology-image/SKILL.md).
  The README draws no text flowgraph beside the image.
- A pull request description draws it as a text flowgraph with change markers, as
  "Characters and layout" says, from the example's `topology.json` or its code.

## Parts

- One box per Neat part the entrypoint creates or connects: the input group
  (`RtspEncodedInput`, `ImageInput`), `SimaDecode`, each `Model` graph, each `Output`, and each
  sender (`VideoSender`, `MetadataSender`). Host code between models, such as postprocessing in
  `utils/`, is one box.
- Name each box as the code names it. Fold the parts inside a Neat group into the group.
- Label every arrow with what moves, in two to four words: "encoded frames", "NV12 frames",
  "BBOX tensor", "boxes as JSON". Label a link with its policy when it has one:
  "latest per stream". Label the plain link to a `VideoSender` "every frame", so the reader
  sees that it drops no frame.
- For many identical streams, draw one stream and write the count on its input box:
  `RtspEncodedInput × N`.
- In a pull request description, the input box also names in brackets the codecs the example
  accepts on that input, such as `RtspEncodedInput (H.264, H.265, MJPEG)`, and the line under
  the graph names each other input type the config can select.
- Draw a boundary, `╭┄╮ ┆ ╰┄╯`, around what runs inside one `Run`, and leave host code and
  Insight outside it.

## Characters and layout

These rules apply to the text flowgraph in a pull request description.

- Put the graph in a fenced `text` code block, with the question as its first line.
- Boxes use `┌ ┐ └ ┘ ─ │`, lines use `─ │`, joins use `┬ ┴ ├ ┤ ┼`, and arrowheads `► ◄ ▼ ▲`
  touch the box they point into. Use spaces only, no tabs, emoji, or ASCII `+-|` boxes.
- Keep the graph at most 100 columns wide. Run top to bottom, inputs first.
- Put change markers after the name: `VideoSender (new)`. On a changed link, put the marker
  after the link's label: "every frame (changed)".
- Draw graphs of more than four boxes with a short script that places boxes by row and column,
  then check that every line has the same width inside each box.

Under the graph, write one line per part or path worth the reviewer's attention, using the
graph's names.

## Example

```text
How does a frame move through high-density-multi-stream-object-detector?

╭┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄╮
┆ RUN                                                             ┆
┆  ┌──────────────────────┐  encoded frames  ┌──────────────────┐ ┆
┆  │ RtspEncodedInput × N │─────────────────►│ VideoSender × N  │──────┐
┆  └──────────────────────┘  every frame     └──────────────────┘ ┆    │
┆             │ encoded frames                                    ┆    │ video
┆             ▼                                                   ┆    │
┆  ┌──────────────────────┐                                       ┆    │
┆  │ SimaDecode × N       │                                       ┆    │
┆  └──────────────────────┘                                       ┆    │
┆             │ NV12, latest/stream                               ┆    │
┆             ▼                                                   ┆    │
┆  ┌──────────────────────┐                                       ┆    │
┆  │ YOLO26 Model         │                                       ┆    │
┆  └──────────────────────┘                                       ┆    │
┆             │ BBOX tensor                                       ┆    │
┆             ▼                                                   ┆    │
┆  ┌──────────────────────┐                                       ┆    │
┆  │ Output "detections"  │                                       ┆    │
┆  └──────────────────────┘                                       ┆    │
╰┄┄┄┄┄┄┄┄┄┄┄┄┄│┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄╯    │
              ▼ pull                                                   ▼
   ┌──────────────────────┐   boxes as JSON                     ┌──────────────┐
   │ MetadataSender × N   │────────────────────────────────────►│ Insight      │
   └──────────────────────┘                                     └──────────────┘
```

- `RtspEncodedInput` feeds both `VideoSender`, which passes the encoded video to Insight
  unchanged, and `SimaDecode`, whose frames reach the one shared YOLO26 model.
- The link into the model keeps only the latest frame per stream, so a slow stream cannot
  block the others. The link to `VideoSender` is plain. Core drops no frame before the sender,
  so each metadata message has its frame in Insight unless the network loses the RTP packets.
- The application pulls `detections` and sends each stream's boxes on its own `MetadataSender`.
