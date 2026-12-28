---
name: apps-draw-topology-image
description: Review, draw, or update the graph topology image that an example's README, the Apps Portal, and pull request descriptions show. Use when adding or converting an example, when the parts or links its main connects change, and when reviewing a pull request that changes either.
---

# Draw an Example's Topology Image

An example's README shows its graph topology as one image in `Concept`, the Apps Portal shows
the same image on the example's page, and a pull request description embeds it. The image
shows how a frame moves through the example and which Neat APIs move it.

The renderer reads the graph from `topology.json`. An agent writes it from the
parts and links `main.py` and `main.cpp` connect, as [Parts](#parts) and [Words](#words) say.
The script `scripts/render_topology.py` draws the SVG from the spec. The script decides every
position, size, color, and font, so the same spec always gives the same image, and every
example's image has the same style.

## Review an image

Compare the spec and image for each input mode with the entrypoints, config, and README.
Run `python3 scripts/render_topology.py --check <spec>` for each spec. A matching SVG
proves that the renderer reproduced the spec. Check the actual links against the code too.
Report discrepancies and stop. Leave the spec, SVG, README, and Git index unchanged.

## Draw or update an image

1. Read the example's `main.py`, `main.cpp`, and `src/common/config.yaml`, and list the parts
   and links they connect, as [Parts](#parts) says. When the example already has a
   `topology.json`, start from it. Correct any labels that misrepresent the calls.
2. Write `portal/assets/examples/<category>/<example>/topology.json` as [Spec](#spec) says,
   with the labels [Words](#words) gives.
3. Run `python3 scripts/render_topology.py portal/assets/examples/<category>/<example>/topology.json`.
   It writes `topology.svg` next to the spec. If it reports that an edge or an edge label has
   no clear place, move a box to another row or column and run it again.
4. Open the SVG and compare it with the code: every part, link, label, and count appears once,
   and no label covers a line or a box.
5. Read the README `Concept` text under the image, and correct each sentence the image
   contradicts.
6. Reference the image in the README `Concept`, right after the portal summary, and draw no
   text flowgraph there:

   ```markdown
   ![<example> graph topology](../../../portal/assets/examples/<category>/<example>/topology.svg)
   ```

   The Apps Portal hides `Concept`, so it shows the image under the example's title from the
   catalog's `topologies` list (and `topology_path`), which `scripts/generate_catalog.py` builds
   from `topology.svg` and any `topology-<mode>.svg` variants. When an example builds different
   graphs for different input modes (such as `rtsp`, `http`, `usb` MJPEG, `usb` YUYV, or
   `image_dir`), write `topology.json` for the default mode and `topology-<mode>.json` for each
   alternate mode, set `"mode"` on every spec for the portal's mode tabs, and reference every
   rendered SVG in `Concept`.
7. When committing, include `topology.json` and `topology.svg` together.
   `python3 scripts/render_topology.py --check <spec>` fails when the SVG does not match its
   spec.

The step is done when the image shows every part and link on the selected path, the README
shows it, and `--check` and `tests/scripts/test_topology_images.py` pass.
`scripts/validate_readmes.py` requires the spec, the image, and its `Concept` link for every
example, and fails a `Concept` that draws a text flowgraph.

## Parts

Draw one run. Trace the selected configuration through the code before drawing a fork.
Show parallel branches only when the same run sends data down both. If the diagram
covers one of several mutually exclusive model paths, name the operation in the title
and show only that path. For a model-independent diagram, use the role, such as
"Encoder on the MLA", in the `Model` detail.

- **Neat API** (`kind: neat`): one box per Neat part the entrypoint, or a model's class under the
  exception to `agents/rules.md` "Where code goes" #1, creates or connects, named
  as the API names it: the input (`RtspEncodedInput`, `ImageInput`, `UsbCameraInput`,
  `PCIeSrc`), `SimaDecode`, `Model`, `Output`, `Branch`, `Combine`, `VideoSender`, and
  `MetadataSender`. Fold the nodes inside a Neat group into the group's box. A Neat helper
  function that application code calls, such as `decode_bbox_tensor`, stays inside that
  application code's box.
- **Application code** (`kind: app`): one box per step of the example's own code between two
  Neat parts, such as converting a frame, decoding a tensor, or tracking. Name it with what
  it does in two to five plain words, such as "Y plane as gray frame" or "Boxes from the
  tensor", never with a function, class, or module name. A node the example writes itself,
  such as a custom result sink, and a host program built from GStreamer elements, are
  application code.
- **External** (`kind: external`): what is outside the application, such as Insight, an image
  folder the example reads, or the files it writes.
- For many identical streams, draw one stream and put the count on every box that runs once
  per stream: `"count": "N"`.
- **Builds:** Trace each call to the class that owns it, including calls inside model
  wrappers. Draw one outline around the parts the call starts. Use `graph.build()` for a
  graph. When the diagram shows more than one model API, qualify calls by class so a
  shared variable name cannot hide the difference. For example, `ASRModel.stream()`
  returns text pieces for an audio request. `Model.build()` creates a runner. If the
  code calls `runner.run()`, name it in the note and say when the runner is built. A direct
  `model.run()` needs no separate build.
  A `Model` added with `model.graph()` sits inside `graph.build()`, as does a node the app writes and
  adds to the graph, such as a custom result sink. A `MetadataSender` the code creates on its
  own, and application code that pulls from the graph, sit outside every outline.

- **An example without one Neat `Graph`** still has an image:
  - A multi-process service example, such as `genai/neat-genai-studio`, draws how requests
    move between external clients (such as Insight), its backend and worker processes, and the
    Neat APIs they call (such as `GenAIServer` with `server.start()` and `Model` with
    `model.build()`). The test checks its Neat parts against its Python files under `src/`.
  - An example that runs other examples, such as `docker/parallel-apps`, has no `main` and
    no graph of its own. Its image shows how it deploys them instead: what builds and ships
    them, one box for the deployed unit with its count, and the arrows that give it what it
    uses from the DevKit, such as the installed Neat it mounts and the devices it opens, and
    where it sends its results. The installed Neat is a Neat API box, and the test looks for
    each Neat label in the files under `src/common` that do the deployment.

## Words

Labels say what a reader needs to follow a frame, in the same words in every example.

| Where | Write |
|---|---|
| `Model` `detail` | The model name as the README calls it, such as `YOLO26` or `SuperPoint`. Put `"count": "N"` on the `Model` when each stream has its own, and none when one model serves every stream |
| `Output`, `Branch`, `Combine` `detail` | The name the code passes, such as `frames` or `detections`. The box shows it in quotes |
| Edge between two Neat parts | What moves: "encoded frames", "NV12 frames", "box tensors", "video" |
| Edge from Neat to application code | Use `pull, <what moves>` for an explicit `pull`. For a return value or an iterator, name the data alone, such as "text pieces" |
| Edge from application code to Neat | Use `push, <what moves>` for an explicit `push`. For a request or a runner input, name the data alone, such as "audio request" |
| Edge into Insight | "video", or what the metadata holds: "boxes as JSON" |

- Name data in plain words. Pixel formats and codecs (`NV12`, `RGB`, `H.264`) are fine. Core
  enum names (`BBOX`, `FEATURE_POINTS_V1`), function names, and config keys are not. Keep calls on build
  outlines or in the note that distinguishes setup from execution.
- Leave link policies, queue sizes, and frame-dropping behavior out of the image, such as
  "latest", "every frame", or "holds 8". The README `Concept` text explains each one that
  matters.

## Spec

```json
{
  "title": "How does a frame move through <example>?",
  "note": "Drawn for input.type rtsp, the default",
  "nodes": [
    {"id": "input", "label": "RtspEncodedInput", "count": "N", "kind": "neat", "row": 0, "col": 0},
    {"id": "decode", "label": "SimaDecode", "count": "N", "kind": "neat", "row": 1, "col": 0}
  ],
  "edges": [
    {"from": "input", "to": "decode", "label": "encoded frames"}
  ],
  "builds": [
    {"call": "graph.build()", "nodes": ["input", "decode"]}
  ]
}
```

- `title` is the question the graph answers: "How does a frame move through `<example>`?",
  "How does an image move through `<example>`?" for an example that reads image files, or
  "How does audio move through `<example>`?" for one that reads audio.
- `mode` is optional on a single-graph example and required on every spec of an example with
  multiple topology files (`topology.json` plus `topology-<mode>.json`): a short tab label for
  the Apps Portal, such as `"RTSP"`, `"USB MJPEG"`, `"USB YUYV"`, or `"Image folder"`.
- `note` is optional, one short line drawn under the title for what applies to the whole
  image: the config choice drawn when the config selects among several, such as `input.type`
  or `model.id`, with the others named in the README, or which program runs which part when
  the example runs two.
- Each node is one part. `label` is the box's name without the count, `count` is how many of
  it run, and `detail` is one string the box shows under the name: in quotes for a part the
  code names, and as written for a `Model`. Any other box has no `detail`, because its
  label says what it is.
- `builds` lists the outlines, each a `call` and the `nodes` it starts, as [Parts](#parts)
  says. An outline holds only its own boxes, so place a build's boxes next to each other.
- `kind` is `neat`, `app`, or `external`, and picks the color, as [Colors](#colors) lists.
- `row` and `col` start at 0, top left. The graph runs top to bottom, inputs first. Keep the
  path a frame takes in column 0 as one straight line, and put a branch, such as a
  `VideoSender`, in the next column on the row where it starts.
- Each edge is one arrow, labelled as [Words](#words) says.

The script rejects any other key. It places each edge label beside the edge's longest segment
where it touches no other line, box, or label, and sizes the image to hold the title, the
note, every label, and the key. When no place is clear, it stops with an error instead of
drawing the label over a box. Move a box, not the label.

## Colors

The images use only the SiMa brand colors, from `artifact-browser/brand.css` in
sima-neat/models, and the Apps Portal's own neutrals, from `portal/src/styles.css`. The
script holds both, so this repository does not depend on the Models source.

| `kind` | Key | Color |
|---|---|---|
| `neat` | Neat API | lime `#A4CC2D` |
| `app` | Application code | purple `#D1CEE6` |
| `external` | External | orange `#D26728` |

A build outline is a dashed blue `#5998DD` line, and its call is bold blue.

Every box in an image has the same size, with the name in semibold sans and the detail
smaller under it. The key, centered at the foot of the card, lists the kinds the image uses.
Text is ink `#0b1220`, and lines and edge labels are grey `#5f6972`, on a white card with a
`#dfe3e6` border, so the image reads the same in the portal's light and dark themes.

To change the style, change `scripts/render_topology.py` and this section together, then
render every spec again: `python3 scripts/render_topology.py portal/assets/examples/*/*/topology*.json`.
