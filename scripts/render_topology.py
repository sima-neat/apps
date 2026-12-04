#!/usr/bin/env python3
"""Render an example's graph topology spec as an SVG image in SiMa colors.

The spec is a JSON file that `agents/skills/apps-draw-topology-image` writes from
the parts and links the example's main connects. It is the source of the graph. The same spec always gives the same SVG:
the layout comes from the grid cells the spec names, text widths come from a
fixed per-character estimate, and every number is rounded the same way.

Usage:
    python3 scripts/render_topology.py <topology.json> [-o <topology.svg>]
    python3 scripts/render_topology.py --check <topology.json> [...]
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from xml.sax.saxutils import escape

# SiMa brand colors, as the Model Browser uses them (sima-neat/models
# artifact-browser/brand.css). Recorded here so Apps does not depend on Models.
SIMA_BLUE = "#5998DD"
SIMA_TEAL = "#C0E8DB"
SIMA_GREEN = "#2A9C4F"
SIMA_LIME = "#A4CC2D"
SIMA_PURPLE = "#D1CEE6"
SIMA_ORANGE = "#D26728"

# Neutrals from the Apps Portal light theme (portal/src/styles.css), for text,
# lines and the card the graph sits on.
INK = "#0b1220"
MUTED = "#5f6972"
LINE = "#c7cdd2"
PANEL = "#ffffff"
PANEL_LINE = "#dfe3e6"

# One color per kind of part. The kind, not the example, picks the color, so
# every image reads the same way.
KIND_FILL = {
    "input": SIMA_BLUE,      # RtspEncodedInput, ImageInput, camera and file inputs
    "decode": SIMA_TEAL,     # SimaDecode and other preprocessing groups
    "model": SIMA_GREEN,     # each Model graph
    "output": SIMA_LIME,     # each Output
    "sender": SIMA_PURPLE,   # VideoSender, MetadataSender
    "host": PANEL,           # host code between models, such as utils/ postprocessing
    "external": SIMA_ORANGE, # what runs outside the application: Insight, files, a display
}
KIND_STROKE = {"host": LINE}
GROUP_STROKE = SIMA_BLUE

FONT_MONO = "'IBM Plex Mono', SFMono-Regular, Menlo, Consolas, 'Liberation Mono', monospace"
FONT_SANS = "Roboto, 'Helvetica Neue', Arial, sans-serif"

NAME_SIZE = 13.0
DETAIL_SIZE = 11.0
EDGE_SIZE = 11.0
TITLE_SIZE = 14.0
MONO_ADVANCE = 0.6  # IBM Plex Mono and its fallbacks advance 0.6 em per character
SANS_ADVANCE = 0.55  # a generous average for Roboto and Helvetica

BOX_PAD_X = 16.0
BOX_H = 40.0
DETAIL_LINE_H = 14.0
BOX_MIN_W = 120.0
ROW_GAP = 64.0
COL_GAP = 88.0
MARGIN = 28.0
TITLE_H = 40.0
GROUP_PAD = 16.0
GROUP_LABEL_H = 22.0
GROUP_LABEL_SIZE = 11.0
RADIUS = 8.0
CLEARANCE = 6.0
PORT_STEP_TB = 28.0
PORT_STEP_LR = 16.0
PORT_INSET = RADIUS  # ports stay on the straight part of a side, off the rounded corners
LABEL_GAP = 6.0
LABEL_SLIDE = (0.5, 0.35, 0.65, 0.25, 0.75)
# Where none of those is clear on either side, the label tries every twentieth of the segment,
# nearest the middle first, so a label that just fits between a box and a boundary still finds
# its place.
LABEL_SLIDE_FINE = tuple(sorted((k / 20 for k in range(1, 20) if k / 20 not in LABEL_SLIDE),
                                key=lambda f: (abs(f - 0.5), f)))
ARROW_LEN = 8.0
ARROW_HALF = 4.5


class SpecError(ValueError):
    pass


def fmt(value: float) -> str:
    text = f"{value:.1f}"
    return text[:-2] if text.endswith(".0") else text


def mono_width(text: str, size: float) -> float:
    return len(text) * size * MONO_ADVANCE


def sans_width(text: str, size: float) -> float:
    return len(text) * size * SANS_ADVANCE


@dataclass
class Node:
    id: str
    label: str
    kind: str
    row: int
    col: int
    count: str | None = None
    detail: list[str] = field(default_factory=list)
    x: float = 0.0
    y: float = 0.0
    w: float = 0.0
    h: float = 0.0

    @property
    def name(self) -> str:
        return f"{self.label} × {self.count}" if self.count else self.label

    @property
    def cx(self) -> float:
        return self.x + self.w / 2

    @property
    def cy(self) -> float:
        return self.y + self.h / 2

    def natural_width(self) -> float:
        text = max([mono_width(self.name, NAME_SIZE)] + [sans_width(d, DETAIL_SIZE) for d in self.detail])
        return max(BOX_MIN_W, text + 2 * BOX_PAD_X)

    def natural_height(self) -> float:
        return BOX_H + DETAIL_LINE_H * len(self.detail)


@dataclass
class Edge:
    source: str
    target: str
    label: str = ""
    points: list[tuple[float, float]] = field(default_factory=list)


@dataclass
class Group:
    label: str
    nodes: list[str]


@dataclass
class Spec:
    title: str
    nodes: dict[str, Node]
    edges: list[Edge]
    groups: list[Group]


def detail_lines(value: object) -> list[str]:
    """`detail` is one line of text or a list of lines."""
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, list) and all(isinstance(v, str) for v in value):
        return list(value)
    raise SpecError(f"detail must be a string or a list of strings, not {value!r}")


def load_spec(path: Path) -> Spec:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SpecError(f"{path}: not valid JSON: {exc}") from exc

    nodes: dict[str, Node] = {}
    cells: dict[tuple[int, int], str] = {}
    for item in raw.get("nodes", []):
        kind = item.get("kind")
        if kind not in KIND_FILL:
            raise SpecError(f"node {item.get('id')!r}: kind must be one of {sorted(KIND_FILL)}")
        node = Node(
            id=str(item["id"]),
            label=str(item["label"]),
            kind=kind,
            row=int(item["row"]),
            col=int(item["col"]),
            count=item.get("count"),
            detail=detail_lines(item.get("detail")),
        )
        if node.id in nodes:
            raise SpecError(f"node {node.id!r} is defined twice")
        if (node.row, node.col) in cells:
            raise SpecError(f"nodes {cells[(node.row, node.col)]!r} and {node.id!r} share a cell")
        if node.row < 0 or node.col < 0:
            raise SpecError(f"node {node.id!r}: row and col start at 0")
        nodes[node.id] = node
        cells[(node.row, node.col)] = node.id
    if not nodes:
        raise SpecError("the spec has no nodes")

    edges = []
    for item in raw.get("edges", []):
        edge = Edge(source=str(item["from"]), target=str(item["to"]), label=str(item.get("label", "")))
        for end in (edge.source, edge.target):
            if end not in nodes:
                raise SpecError(f"edge {edge.source}->{edge.target}: unknown node {end!r}")
        if edge.source == edge.target:
            raise SpecError(f"edge {edge.source}->{edge.target} is a loop")
        edges.append(edge)

    groups = []
    for item in raw.get("groups", []):
        members = [str(n) for n in item.get("nodes", [])]
        for member in members:
            if member not in nodes:
                raise SpecError(f"group {item.get('label')!r}: unknown node {member!r}")
        if not members:
            raise SpecError(f"group {item.get('label')!r} has no nodes")
        groups.append(Group(label=str(item.get("label", "Run")), nodes=members))

    return Spec(title=str(raw.get("title", "")), nodes=nodes, edges=edges, groups=groups)


def layout(spec: Spec) -> tuple[float, float]:
    nodes = list(spec.nodes.values())
    n_rows = max(n.row for n in nodes) + 1
    n_cols = max(n.col for n in nodes) + 1

    col_w = [0.0] * n_cols
    row_h = [0.0] * n_rows
    for n in nodes:
        col_w[n.col] = max(col_w[n.col], n.natural_width())
        row_h[n.row] = max(row_h[n.row], n.natural_height())
    for c in range(n_cols):
        col_w[c] = col_w[c] or BOX_MIN_W
    for r in range(n_rows):
        row_h[r] = row_h[r] or BOX_H

    # A gap between two columns fits the widest label on an edge that crosses it.
    col_gap = [COL_GAP] * max(n_cols - 1, 0)
    for e in spec.edges:
        s, t = spec.nodes[e.source], spec.nodes[e.target]
        if s.row == t.row and e.label:
            need = sans_width(e.label, EDGE_SIZE) + 32
            lo, hi = sorted((s.col, t.col))
            if hi - lo == 1:
                need += group_overhang(spec, col_w, s if s.col == lo else t)
                col_gap[lo] = max(col_gap[lo], need)

    group_top_rows = {min(spec.nodes[m].row for m in g.nodes) for g in spec.groups}
    group_bottom_rows = {max(spec.nodes[m].row for m in g.nodes) for g in spec.groups}
    row_gap = [ROW_GAP] * max(n_rows - 1, 0)
    for r in range(n_rows - 1):
        extra = 0.0
        if r in group_bottom_rows:
            extra += GROUP_PAD
        if r + 1 in group_top_rows:
            extra += GROUP_PAD + GROUP_LABEL_H
        row_gap[r] += extra

    top = MARGIN + (TITLE_H if spec.title else 0.0)
    if 0 in group_top_rows:
        top += GROUP_PAD + GROUP_LABEL_H
    left = MARGIN + (GROUP_PAD if any(spec.nodes[m].col == 0 for g in spec.groups for m in g.nodes) else 0.0)

    col_x = []
    x = left
    for c in range(n_cols):
        col_x.append(x)
        x += col_w[c] + (col_gap[c] if c < n_cols - 1 else 0.0)
    row_y = []
    y = top
    for r in range(n_rows):
        row_y.append(y)
        y += row_h[r] + (row_gap[r] if r < n_rows - 1 else 0.0)

    for n in nodes:
        n.w = col_w[n.col]
        n.h = n.natural_height()
        n.x = col_x[n.col]
        n.y = row_y[n.row] + (row_h[n.row] - n.h) / 2

    right = max(n.x + n.w for n in nodes)
    bottom = max(n.y + n.h for n in nodes)
    if spec.groups:
        right += GROUP_PAD
        bottom += GROUP_PAD
    return right + MARGIN, bottom + MARGIN


def group_box(spec: Spec, group: Group) -> tuple[float, float, float, float]:
    members = [spec.nodes[m] for m in group.nodes]
    x0 = min(n.x for n in members) - GROUP_PAD
    y0 = min(n.y for n in members) - GROUP_PAD - GROUP_LABEL_H
    x1 = max(n.x + n.w for n in members) + GROUP_PAD
    y1 = max(n.y + n.h for n in members) + GROUP_PAD
    # The boundary is at least as wide as its label.
    x1 = max(x1, x0 + group_label_width(group) + 24)
    return x0, y0, x1, y1


def group_overhang(spec: Spec, col_w: list[float], node: Node) -> float:
    """Return how far a long group label pushes the node's boundary into the next gap.

    A boundary reaches GROUP_PAD past its last column, and further when its label is wider
    than its columns. Only that extra reach counts, so a gap grows just for a long label.
    """
    reach = 0.0
    for g in spec.groups:
        cols = [spec.nodes[m].col for m in g.nodes]
        if node.id not in g.nodes or max(cols) != node.col:
            continue
        span = sum(col_w[min(cols):node.col + 1]) + COL_GAP * (node.col - min(cols))
        reach = max(reach, group_label_width(g) + 24 - span - 2 * GROUP_PAD)
    return reach


def group_label_width(group: Group) -> float:
    return len(group.label) * GROUP_LABEL_SIZE * SANS_ADVANCE * 1.1


def segment_hits_box(p: tuple[float, float], q: tuple[float, float], n: Node) -> bool:
    x0, y0 = min(p[0], q[0]), min(p[1], q[1])
    x1, y1 = max(p[0], q[0]), max(p[1], q[1])
    return not (
        x1 <= n.x - CLEARANCE
        or x0 >= n.x + n.w + CLEARANCE
        or y1 <= n.y - CLEARANCE
        or y0 >= n.y + n.h + CLEARANCE
    )


def path_is_clear(points: list[tuple[float, float]], spec: Spec, ends: tuple[str, str]) -> bool:
    others = [n for n in spec.nodes.values() if n.id not in ends]
    for p, q in zip(points, points[1:]):
        if any(segment_hits_box(p, q, n) for n in others):
            return False
    return True


def side_point(n: Node, side: str, offset: float = 0.0) -> tuple[float, float]:
    if side == "top":
        return n.cx + offset, n.y
    if side == "bottom":
        return n.cx + offset, n.y + n.h
    if side == "left":
        return n.x, n.cy + offset
    return n.x + n.w, n.cy + offset


def candidate_routes(s: Node, t: Node) -> list[tuple[str, str, str]]:
    """Return (shape, source side, target side) options, best first."""
    down = t.row > s.row
    right = t.col > s.col
    v_out, v_in = ("bottom", "top") if down else ("top", "bottom")
    h_out, h_in = ("right", "left") if right else ("left", "right")
    if s.col == t.col:
        return [("I", v_out, v_in)]
    if s.row == t.row:
        return [("I", h_out, h_in)]
    return [
        ("L-hv", h_out, v_in),   # across, then down into the target's top
        ("L-vh", v_out, h_in),   # down, then across into the target's side
        ("Z-v", v_out, v_in),    # down, across in the gap below the source, down
        ("Z-h", h_out, h_in),    # across, down in the gap beside the source, across
    ]


def assign_ports(spec: Spec, choice: dict[int, tuple[str, str, str]]) -> dict[tuple[int, str], float]:
    """Spread the edges that share one side of a box evenly along that side."""
    by_side: dict[tuple[str, str], list[tuple[float, int, str]]] = {}
    for i, e in enumerate(spec.edges):
        _, s_side, t_side = choice[i]
        s, t = spec.nodes[e.source], spec.nodes[e.target]
        s_key = t.cx if s_side in ("top", "bottom") else t.cy
        t_key = s.cx if t_side in ("top", "bottom") else s.cy
        by_side.setdefault((s.id, s_side), []).append((s_key, i, "s"))
        by_side.setdefault((t.id, t_side), []).append((t_key, i, "t"))

    offsets: dict[tuple[int, str], float] = {}
    for (node_id, side), items in by_side.items():
        n = spec.nodes[node_id]
        items.sort()
        k = len(items)
        # A fixed step, not a share of the side, so both ends of a straight link line up
        # even when the two boxes differ in height.
        step = PORT_STEP_TB if side in ("top", "bottom") else PORT_STEP_LR
        # Narrow the step only when the ports would not fit on the side, so every end stays
        # on its box.
        room = (n.w if side in ("top", "bottom") else n.h) - 2 * PORT_INSET
        if k > 1:
            step = min(step, room / (k - 1))
        for j, (_, i, end) in enumerate(items):
            offsets[(i, end)] = (j - (k - 1) / 2) * step
    return offsets


def route(spec: Spec) -> None:
    choice: dict[int, tuple[str, str, str]] = {}
    for i, e in enumerate(spec.edges):
        s, t = spec.nodes[e.source], spec.nodes[e.target]
        choice[i] = candidate_routes(s, t)[0]

    for attempt in range(2):
        offsets = assign_ports(spec, choice)
        failed = []
        for i, e in enumerate(spec.edges):
            s, t = spec.nodes[e.source], spec.nodes[e.target]
            options = candidate_routes(s, t)
            start = options.index(choice[i])
            for shape, s_side, t_side in options[start:] + options[:start]:
                trial = dict(choice)
                trial[i] = (shape, s_side, t_side)
                o = offsets if trial[i] == choice[i] else assign_ports(spec, trial)
                points = build_path(spec, e, shape, s_side, t_side, o[(i, "s")], o[(i, "t")])
                if path_is_clear(points, spec, (s.id, t.id)):
                    choice[i] = (shape, s_side, t_side)
                    e.points = points
                    break
            else:
                failed.append(f"{e.source}->{e.target}")
        if not failed:
            # Ports can move when a later edge changes sides; draw again with the final ports.
            offsets = assign_ports(spec, choice)
            for i, e in enumerate(spec.edges):
                shape, s_side, t_side = choice[i]
                e.points = build_path(spec, e, shape, s_side, t_side, offsets[(i, "s")], offsets[(i, "t")])
            bad = [f"{e.source}->{e.target}" for e in spec.edges
                   if not path_is_clear(e.points, spec, (e.source, e.target))]
            if not bad:
                return
            failed = bad
        if attempt == 1:
            raise SpecError(
                "no clear path for edge(s) " + ", ".join(failed)
                + ": move a box to another row or col so the line does not cross a box"
            )


def build_path(spec: Spec, e: Edge, shape: str, s_side: str, t_side: str,
               s_off: float, t_off: float) -> list[tuple[float, float]]:
    s, t = spec.nodes[e.source], spec.nodes[e.target]
    p = side_point(s, s_side, s_off)
    q = side_point(t, t_side, t_off)
    if shape == "I":
        # Draw a straight line when one end's port also fits the other box's side.
        # Otherwise jog halfway.
        if s_side in ("top", "bottom"):
            for x in (p[0], q[0]):
                if all(n.x + RADIUS <= x <= n.x + n.w - RADIUS for n in (s, t)):
                    return [(x, p[1]), (x, q[1])]
            mid = (p[1] + q[1]) / 2
            return [p, (p[0], mid), (q[0], mid), q]
        for y in (p[1], q[1]):
            if all(n.y + RADIUS <= y <= n.y + n.h - RADIUS for n in (s, t)):
                return [(p[0], y), (q[0], y)]
        mid = (p[0] + q[0]) / 2
        return [p, (mid, p[1]), (mid, q[1]), q]
    if shape == "L-hv":
        return [p, (q[0], p[1]), q]
    if shape == "L-vh":
        return [p, (p[0], q[1]), q]
    if shape == "Z-v":
        gap_y = s.y + s.h + ROW_GAP / 2 if t.row > s.row else s.y - ROW_GAP / 2
        return [p, (p[0], gap_y), (q[0], gap_y), q]
    gap_x = s.x + s.w + COL_GAP / 2 if t.col > s.col else s.x - COL_GAP / 2
    return [p, (gap_x, p[1]), (gap_x, q[1]), q]


def segments(points: list[tuple[float, float]]) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    return list(zip(points, points[1:]))


def group_label_box(spec: Spec, group: Group) -> tuple[float, float, float, float]:
    x0, y0, _, _ = group_box(spec, group)
    return x0 + 8, y0 + 4, x0 + 16 + group_label_width(group), y0 + 10 + GROUP_LABEL_SIZE


def label_box(edge: Edge, spec: Spec, placed: list[tuple[float, float, float, float]],
              width: float) -> tuple[float, float, float, float]:
    """Return the label's box (x0, y0, x1, y1) beside the edge's longest segment.

    A horizontal segment gets its label above the line, and a vertical one to its right.
    The label slides along the segment, then moves to the other side, until it touches
    no other line, box, label, or `Run` boundary, as the second arrow of a two-way pair
    would, and stays on the card. It raises SpecError when no place is clear.
    """
    best = max(range(len(edge.points) - 1),
               key=lambda k: (abs(edge.points[k + 1][0] - edge.points[k][0])
                              + abs(edge.points[k + 1][1] - edge.points[k][1]), -k))
    (x0, y0), (x1, y1) = edge.points[best], edge.points[best + 1]
    lw = sans_width(edge.label, EDGE_SIZE) + 6
    lh = EDGE_SIZE + 4

    obstacles = [seg for e in spec.edges if e is not edge for seg in segments(e.points)]
    # The edge's own other legs count too, so a label wider than its segment never covers
    # the bend of its own arrow.
    obstacles += [seg for k, seg in enumerate(segments(edge.points)) if k != best]
    for g in spec.groups:
        gx0, gy0, gx1, gy1 = group_box(spec, g)
        corners = [(gx0, gy0), (gx1, gy0), (gx1, gy1), (gx0, gy1), (gx0, gy0)]
        obstacles += segments(corners)
    boxes = [(n.x, n.y, n.x + n.w, n.y + n.h) for n in spec.nodes.values()]
    boxes += [group_label_box(spec, g) for g in spec.groups] + placed

    def clear(box: tuple[float, float, float, float]) -> bool:
        bx0, by0, bx1, by1 = box
        # The card grows to the right and down to fit a label, but not to the left or up.
        if bx0 < MARGIN / 2 or by0 < MARGIN / 2 or bx1 > width:
            return False
        for (px, py), (qx, qy) in obstacles:
            sx0, sx1 = sorted((px, qx))
            sy0, sy1 = sorted((py, qy))
            if sx1 >= bx0 and sx0 <= bx1 and sy1 >= by0 and sy0 <= by1:
                return False
        return all(nx1 <= bx0 or nx0 >= bx1 or ny1 <= by0 or ny0 >= by1
                   for nx0, ny0, nx1, ny1 in boxes)

    candidates = []
    for slide in (LABEL_SLIDE, LABEL_SLIDE_FINE):
        if abs(y1 - y0) < 1:
            for f in slide:
                mx = x0 + (x1 - x0) * f
                candidates.append((mx - lw / 2, y0 - LABEL_GAP - lh, mx + lw / 2, y0 - LABEL_GAP))
            for f in slide:
                mx = x0 + (x1 - x0) * f
                candidates.append((mx - lw / 2, y0 + LABEL_GAP, mx + lw / 2, y0 + LABEL_GAP + lh))
        else:
            for f in slide:
                my = y0 + (y1 - y0) * f
                candidates.append((x0 + LABEL_GAP, my - lh / 2, x0 + LABEL_GAP + lw, my + lh / 2))
            for f in slide:
                my = y0 + (y1 - y0) * f
                candidates.append((x0 - LABEL_GAP - lw, my - lh / 2, x0 - LABEL_GAP, my + lh / 2))
    for c in candidates:
        if clear(c):
            return c
    raise SpecError(
        f"no clear place for the label of edge {edge.source}->{edge.target}: "
        "move a box to another row or column"
    )


def render(spec: Spec) -> str:
    width, height = layout(spec)
    route(spec)
    labels: list[tuple[Edge, tuple[float, float, float, float]]] = []
    # A label may widen the card, but only as far as the widest label could need.
    reach = width + max([sans_width(e.label, EDGE_SIZE) + 2 * LABEL_GAP for e in spec.edges], default=0.0)
    for e in spec.edges:
        if e.label:
            labels.append((e, label_box(e, spec, [box for _, box in labels], reach)))
    # The card grows to hold the title and every label, not only the boxes.
    right_edges = [width - MARGIN] + [box[2] for _, box in labels]
    right_edges += [group_box(spec, g)[2] for g in spec.groups]
    if spec.title:
        right_edges.append(MARGIN + sans_width(spec.title, TITLE_SIZE))
    width = max(right_edges) + MARGIN
    height = max([height - MARGIN] + [box[3] for _, box in labels]) + MARGIN

    out: list[str] = []
    w = out.append
    w(f'<svg xmlns="http://www.w3.org/2000/svg" width="{fmt(width)}" height="{fmt(height)}" '
      f'viewBox="0 0 {fmt(width)} {fmt(height)}" role="img" aria-label="{escape(spec.title, {chr(34): "&quot;"})}">')
    w(f"<title>{escape(spec.title)}</title>")
    w(f'<rect x="0.5" y="0.5" width="{fmt(width - 1)}" height="{fmt(height - 1)}" rx="12" '
      f'fill="{PANEL}" stroke="{PANEL_LINE}"/>')
    if spec.title:
        w(f'<text x="{fmt(MARGIN)}" y="{fmt(MARGIN + TITLE_SIZE)}" font-family="{FONT_SANS}" '
          f'font-size="{fmt(TITLE_SIZE)}" font-weight="500" fill="{INK}">{escape(spec.title)}</text>')

    for g in spec.groups:
        x0, y0, x1, y1 = group_box(spec, g)
        w(f'<rect x="{fmt(x0)}" y="{fmt(y0)}" width="{fmt(x1 - x0)}" height="{fmt(y1 - y0)}" rx="12" '
          f'fill="none" stroke="{GROUP_STROKE}" stroke-width="1.5" stroke-dasharray="6 5"/>')
    for e in spec.edges:
        # Stop the line at the arrowhead's base, then draw the head as its own triangle,
        # so every SVG renderer draws it the same way.
        points = list(e.points)
        (x0, y0), (x1, y1) = points[-2], points[-1]
        dx = (x1 > x0) - (x1 < x0)
        dy = (y1 > y0) - (y1 < y0)
        points[-1] = (x1 - dx * ARROW_LEN, y1 - dy * ARROW_LEN)
        d = " ".join(("M" if k == 0 else "L") + f"{fmt(x)} {fmt(y)}" for k, (x, y) in enumerate(points))
        w(f'<path d="{d}" fill="none" stroke="{MUTED}" stroke-width="1.5" stroke-linejoin="round"/>')
        bx, by = x1 - dx * ARROW_LEN, y1 - dy * ARROW_LEN
        px, py = -dy * ARROW_HALF, dx * ARROW_HALF
        w(f'<path d="M{fmt(x1)} {fmt(y1)} L{fmt(bx + px)} {fmt(by + py)} L{fmt(bx - px)} {fmt(by - py)} Z" '
          f'fill="{MUTED}"/>')

    for g in spec.groups:
        # Labels after every line, on a white backing, so an edge that enters the
        # boundary never runs through its label.
        x0, y0, _, _ = group_box(spec, g)
        w(f'<rect x="{fmt(x0 + 8)}" y="{fmt(y0 + 4)}" width="{fmt(group_label_width(g) + 8)}" '
          f'height="{fmt(GROUP_LABEL_SIZE + 6)}" fill="{PANEL}"/>')
        w(f'<text x="{fmt(x0 + 12)}" y="{fmt(y0 + 16)}" font-family="{FONT_SANS}" '
          f'font-size="{fmt(GROUP_LABEL_SIZE)}" font-weight="700" fill="{GROUP_STROKE}">'
          f"{escape(g.label)}</text>")

    for e, (x0, y0, x1, y1) in labels:
        w(f'<rect x="{fmt(x0)}" y="{fmt(y0)}" width="{fmt(x1 - x0)}" height="{fmt(y1 - y0)}" '
          f'fill="{PANEL}" opacity="0.9"/>')
        w(f'<text x="{fmt((x0 + x1) / 2)}" y="{fmt(y1 - 4)}" text-anchor="middle" '
          f'font-family="{FONT_SANS}" font-size="{fmt(EDGE_SIZE)}" fill="{MUTED}">{escape(e.label)}</text>')

    for n in sorted(spec.nodes.values(), key=lambda n: (n.row, n.col)):
        stroke = KIND_STROKE.get(n.kind)
        stroke_attr = f' stroke="{stroke}" stroke-width="1.5"' if stroke else ""
        w(f'<rect x="{fmt(n.x)}" y="{fmt(n.y)}" width="{fmt(n.w)}" height="{fmt(n.h)}" '
          f'rx="{fmt(RADIUS)}" fill="{KIND_FILL[n.kind]}"{stroke_attr}/>')
        lines = 1 + len(n.detail)
        first = n.cy - (lines - 1) * DETAIL_LINE_H / 2 + NAME_SIZE * 0.35
        w(f'<text x="{fmt(n.cx)}" y="{fmt(first)}" text-anchor="middle" font-family="{FONT_MONO}" '
          f'font-size="{fmt(NAME_SIZE)}" font-weight="500" fill="{INK}">{escape(n.name)}</text>')
        for k, line in enumerate(n.detail, start=1):
            w(f'<text x="{fmt(n.cx)}" y="{fmt(first + k * DETAIL_LINE_H)}" text-anchor="middle" '
              f'font-family="{FONT_SANS}" font-size="{fmt(DETAIL_SIZE)}" fill="{INK}">'
              f"{escape(line)}</text>")

    w("</svg>")
    return "\n".join(out) + "\n"


def default_output(spec_path: Path) -> Path:
    return spec_path.with_suffix(".svg")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("specs", nargs="+", type=Path, help="topology.json files")
    parser.add_argument("-o", "--output", type=Path, help="SVG path (one spec only); default: next to the spec")
    parser.add_argument("--check", action="store_true",
                        help="fail when a committed SVG differs from what its spec renders")
    args = parser.parse_args(argv)
    if args.output and len(args.specs) != 1:
        parser.error("--output takes one spec")

    status = 0
    for spec_path in args.specs:
        out_path = args.output or default_output(spec_path)
        try:
            svg = render(load_spec(spec_path))
        except (SpecError, KeyError) as exc:
            print(f"{spec_path}: {exc}", file=sys.stderr)
            status = 1
            continue
        if args.check:
            if not out_path.exists() or out_path.read_text(encoding="utf-8") != svg:
                print(f"{out_path}: out of date; run scripts/render_topology.py {spec_path}", file=sys.stderr)
                status = 1
            continue
        out_path.write_text(svg, encoding="utf-8")
        print(out_path)
    return status


if __name__ == "__main__":
    sys.exit(main())
