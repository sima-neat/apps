---
name: apps-draw-topology-image
description: Generate or update the graph topology image that an example's README and the Apps Portal show. Use when adding or converting an example, when its README flowgraph changes, and when reviewing a pull request that changes either.
---

# Draw an Example's Topology Image

The README flowgraph is the source of truth for an example's graph topology, drawn as
[flowgraph.md](../../references/flowgraph.md) says. This skill turns that flowgraph into an SVG
image in SiMa colors, so the Apps Portal shows the example's shape at a glance. The image
shows the same parts, links, and labels as the flowgraph, and nothing else.

An agent writes a small spec, `topology.json`, from the flowgraph. The script
`scripts/render_topology.py` draws the SVG from the spec. The script decides every position,
color, and font, so the same spec always gives the same image, and every example's image has
the same style.

## Steps

1. Read the flowgraph in the example's README `Concept`. If the README has none, draw it first
   with [flowgraph.md](../../references/flowgraph.md).
2. Write `portal/assets/examples/<category>/<example>/topology.json` as [Spec](#spec) says.
   Place the boxes in the rows and columns the flowgraph uses.
3. Run `python3 scripts/render_topology.py portal/assets/examples/<category>/<example>/topology.json`.
   It writes `topology.svg` next to the spec. If it reports that an edge or an edge label has
   no clear place, move a box to another row or column and run it again.
4. Open the SVG and compare it with the flowgraph: every box, link, label, count, and `Run`
   boundary appears once, and no label covers a line or a box.
5. Reference the image in the README `Concept`, right after the portal summary and before the
   flowgraph:

   ```markdown
   ![<example> graph topology](../../../portal/assets/examples/<category>/<example>/topology.svg)
   ```

   The Apps Portal hides `Concept`, so it shows the image under the example's title from the
   catalog's `topology_path`, which `scripts/generate_catalog.py` sets when `topology.svg`
   exists.
6. Commit `topology.json` and `topology.svg` together.
   `python3 scripts/render_topology.py --check <spec>` fails when the SVG does not match its
   spec.

The step is done when the image and the flowgraph show the same graph, and `--check` passes.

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

- `title` is the flowgraph's first line.
- Each node is one box of the flowgraph. `label` is the box's name without the count, and
  `count` is what follows `×`, such as `N`. Put the box's other lines in `detail`, one string
  or a list of strings, drawn smaller under the name, such as the codecs a pull request graph
  names: `"detail": "H.264, H.265, MJPEG"`. A note the flowgraph writes beside a box, such as
  "one model for every stream", also goes in that box's `detail`.
- `kind` picks the color, as [Colors](#colors) lists.
- `row` and `col` start at 0, top left. The graph runs top to bottom, inputs first. Keep the
  main path in column 0, and put a branch, such as a `VideoSender`, in the next column on the
  row where it starts.
- Each edge is one arrow, with the flowgraph's label for it. When the flowgraph gives a link
  two labels, such as "encoded frames" and "every frame", join them with a comma.
- When the flowgraph also sketches another `input.type` under the main graph, draw the main
  graph only, and name its input in the group label: `"Run, input.type rtsp"`.
- Each group is one `Run` boundary of the flowgraph, with the boxes inside it, and its label
  as the flowgraph writes it, with any note the flowgraph puts on the boundary, such as
  `"Model Run, up to 3 frames at a time"`. A note beside a box goes in the box's `detail`, but
  a note on the boundary stays in the group label, because it describes the whole `Run`.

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
