---
name: apps-draw-topology-image
description: Draw or update the graph topology image that an example's README and the Apps Portal show. Use when adding or converting an example, when the parts or links its main connects change, and when reviewing a pull request that changes either.
---

# Draw an Example's Topology Image

An example's README shows its graph topology as one image in `Concept`, and the Apps Portal
shows the same image on the example's page. The image is the only drawing of the graph in the
README: no text flowgraph sits beside it.

The spec, `topology.json`, is the source of truth for the graph. An agent writes it from the
parts and links `main.py` and `main.cpp` connect, at the altitude and with the labels
[flowgraph.md](../../references/flowgraph.md) "Parts" sets. The script
`scripts/render_topology.py` draws the SVG from the spec. The script decides every position,
color, and font, so the same spec always gives the same image, and every example's image has
the same style.

## Steps

1. Read the example's `main.py` and `main.cpp`, and list the parts and links they connect, as
   [flowgraph.md](../../references/flowgraph.md) "Parts" says. When the example already has a
   `topology.json`, start from it and change only what the code changed.
2. Write `portal/assets/examples/<category>/<example>/topology.json` as [Spec](#spec) says.
3. Run `python3 scripts/render_topology.py portal/assets/examples/<category>/<example>/topology.json`.
   It writes `topology.svg` next to the spec. If it reports that an edge or an edge label has
   no clear place, move a box to another row or column and run it again.
4. Open the SVG and compare it with the code: every part, link, label, count, and `Run`
   boundary appears once, and no label covers a line or a box.
5. Reference the image in the README `Concept`, right after the portal summary, and draw no
   text flowgraph there:

   ```markdown
   ![<example> graph topology](../../../portal/assets/examples/<category>/<example>/topology.svg)
   ```

   The Apps Portal hides `Concept`, so it shows the image under the example's title from the
   catalog's `topology_path`, which `scripts/generate_catalog.py` sets when `topology.svg`
   exists.
6. Commit `topology.json` and `topology.svg` together.
   `python3 scripts/render_topology.py --check <spec>` fails when the SVG does not match its
   spec.

The step is done when the image shows every part and link `main` connects, the README shows
it, and `--check` passes. `scripts/validate_readmes.py` fails a `Concept` that draws a text
flowgraph, and an example with a spec but no image in its README.

## Spec

```json
{
  "title": "How does a frame move through <example>?",
  "nodes": [
    {"id": "input", "label": "RtspEncodedInput", "count": "N", "kind": "input", "row": 0, "col": 0},
    {"id": "decode", "label": "SimaDecode", "count": "N", "kind": "decode", "row": 1, "col": 0}
  ],
  "edges": [
    {"from": "input", "to": "decode", "label": "encoded frames"}
  ],
  "groups": [
    {"label": "Run", "nodes": ["input", "decode"]}
  ]
}
```

- `title` is the question the graph answers: "How does a frame move through `<example>`?", or
  "an image" for an example that reads image files.
- Each node is one part. `label` is the box's name without the count, and
  `count` is how many of it run, such as `N` for one per stream. Put what else the reader
  needs about the part in `detail`, one string or a list of strings, drawn smaller under the
  name, such as the codecs an input accepts, `"detail": "H.264, H.265, MJPEG"`, or a note such
  as "one model for every stream".
- `kind` picks the color, as [Colors](#colors) lists.
- `row` and `col` start at 0, top left. The graph runs top to bottom, inputs first. Keep the
  main path in column 0, and put a branch, such as a `VideoSender`, in the next column on the
  row where it starts.
- Each edge is one arrow, labelled with what moves and its policy, as
  [flowgraph.md](../../references/flowgraph.md) "Parts" says. Join two labels with a comma,
  such as "encoded frames, every frame".
- When the config selects among several `input.type` values, draw the graph of the default
  one, name it in the group label, `"Run, input.type rtsp"`, and describe the others in the
  text under the image.
- Each group is one `Run`, with the parts inside it. Its label is `Run`, or the name the code
  gives it, with any note about the whole `Run`, such as
  `"Model Run, up to 3 frames at a time"`. A note about one part goes in that part's
  `detail`.

The script places each edge label beside the edge's longest segment where it touches no other
line, box, or boundary, and sizes the image to hold the title and every label. When no place
is clear, it stops with an error instead of drawing the label over a box. Move a box, not the
label.

## Colors

The images use only the SiMa brand colors, from `artifact-browser/brand.css` in
sima-neat/models, and the Apps Portal's own neutrals, from `portal/src/styles.css`. The
script holds both, so this repository does not depend on the Models source.

| `kind` | Parts | Color |
|---|---|---|
| `input` | `RtspEncodedInput`, `ImageInput`, camera and file inputs | blue `#5998DD` |
| `decode` | `SimaDecode` and other preprocessing groups | teal `#C0E8DB` |
| `model` | each `Model` graph | green `#2A9C4F` |
| `output` | each `Output` | lime `#A4CC2D` |
| `sender` | `VideoSender`, `MetadataSender` | purple `#D1CEE6` |
| `external` | what runs outside the application: Insight, a file, a display | orange `#D26728` |
| `host` | host code between models, such as postprocessing in `utils/` | white with a grey outline |

The `Run` boundary is a dashed blue line. Text is ink `#0b1220`, and lines and edge labels are
grey `#5f6972`, on a white card with a `#dfe3e6` border, so the image reads the same in the
portal's light and dark themes.

To change the style, change `scripts/render_topology.py` and this table together, then
render every spec again: `python3 scripts/render_topology.py portal/assets/examples/*/*/topology.json`.
