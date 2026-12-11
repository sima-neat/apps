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
SIMA_LIME = "#A4CC2D"
SIMA_BLUE = "#5998DD"
SIMA_ORANGE = "#D26728"
SIMA_PURPLE = "#D1CEE6"

# Neutrals from the Apps Portal light theme (portal/src/styles.css), for text,
# lines and the card the graph sits on.
INK = "#0b1220"
MUTED = "#5f6972"
PANEL = "#ffffff"
PANEL_LINE = "#dfe3e6"

# Three kinds of part, one color each, so every image reads the same way: the Neat API the
# example calls, the application code between Neat parts, and what is outside the application.
KINDS = {
    "neat": (SIMA_LIME, "Neat API"),
    "app": (SIMA_PURPLE, "Application code"),
    "external": (SIMA_ORANGE, "External"),
}

FONT_SANS = "Roboto, 'Helvetica Neue', Arial, sans-serif"
FONT_MONO = "'SF Mono', Menlo, Consolas, monospace"

NAME_SIZE = 15.0
DETAIL_SIZE = 12.5
EDGE_SIZE = 12.5
TITLE_SIZE = 16.0
NOTE_SIZE = 12.5
KEY_SIZE = 12.0
BUILD_SIZE = 12.0
MONO_ADVANCE = 0.6
SANS_ADVANCE = 0.55  # a generous average for Roboto and Helvetica
BOLD_ADVANCE = 0.62  # the same for their semibold, which box names use

BOX_PAD_X = 20.0
BOX_H = 44.0
DETAIL_LINE_H = 16.0
BOX_MIN_W = 160.0
ROW_GAP = 64.0
COL_GAP = 88.0
MARGIN = 28.0
TITLE_H = 44.0
NOTE_H = 28.0
KEY_TOP = 16.0  # from the drawing's bottom to the key's divider
KEY_ROW_H = 40.0  # the divider, the swatches, and the space under them
KEY_SWATCH_W = 16.0
KEY_SWATCH_H = 10.0
KEY_GAP = 24.0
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
BUILD_PAD = 14.0  # from a build's boxes to its outline
BUILD_LEGEND_INSET = 12.0  # from the outline's corner to its label


class SpecError(ValueError):
    pass


def fmt(value: float) -> str:
    text = f"{value:.1f}"
    return text[:-2] if text.endswith(".0") else text


def sans_width(text: str, size: float) -> float:
    return len(text) * size * SANS_ADVANCE


def mono_width(text: str, size: float) -> float:
    return len(text) * size * MONO_ADVANCE


def bold_width(text: str, size: float) -> float:
    return len(text) * size * BOLD_ADVANCE


@dataclass
class Node:
    id: str
    label: str
    kind: str
    row: int
    col: int
    count: str | None = None
    detail: str = ""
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

    @property
    def bracket(self) -> str:
        """The detail as the box shows it, on its own line under the name: the name the code
        gives a named part in quotes, and the model a Model runs as it is."""
        if not self.detail:
            return ""
        return f'"{self.detail}"' if self.label in NAMED_PARTS else self.detail

    def text_width(self) -> float:
        return max(bold_width(self.name, NAME_SIZE), sans_width(self.bracket, DETAIL_SIZE))


@dataclass
class Edge:
    source: str
    target: str
    label: str = ""
    points: list[tuple[float, float]] = field(default_factory=list)


@dataclass
class Build:
    """The parts one build call starts, drawn as one outline labeled with the call."""

    call: str
    nodes: list[str]
    rect: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    legend: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)


@dataclass
class Spec:
    title: str
    note: str
    nodes: dict[str, Node]
    edges: list[Edge]
    builds: list[Build] = field(default_factory=list)
    mode: str = ""


# Parts the code names with a string, such as run.pull("frames"); the box quotes the name.
NAMED_PARTS = {"Output", "Branch", "Combine"}

SPEC_KEYS = {"title", "note", "mode", "nodes", "edges", "builds"}
BUILD_KEYS = {"call", "nodes"}
NODE_KEYS = {"id", "label", "kind", "row", "col", "count", "detail"}
EDGE_KEYS = {"from", "to", "label"}


def check_keys(where: str, item: dict, allowed: set[str]) -> None:
    """Reject a key the renderer does not draw, so a misspelled or retired key cannot vanish."""
    unknown = sorted(set(item) - allowed)
    if unknown:
        raise SpecError(f"{where}: unknown keys {unknown}; allowed: {sorted(allowed)}")


def text_field(where: str, item: dict, key: str) -> str:
    value = item.get(key, "")
    if not isinstance(value, str):
        raise SpecError(f"{where}: {key} must be one string, not {value!r}")
    return value


def required_text(where: str, item: dict, key: str) -> str:
    """A field the image draws or links by: one nonempty string, never a coerced value."""
    value = text_field(where, item, key)
    if not value.strip():
        raise SpecError(f"{where}: {key} must be a nonempty string")
    return value


def load_spec(path: Path) -> Spec:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SpecError(f"{path}: not valid JSON: {exc}") from exc

    check_keys(str(path), raw, SPEC_KEYS)
    nodes: dict[str, Node] = {}
    cells: dict[tuple[int, int], str] = {}
    for item in raw.get("nodes", []):
        where = f"node {item.get('id')!r}"
        check_keys(where, item, NODE_KEYS)
        kind = item.get("kind")
        if kind not in KINDS:
            raise SpecError(f"{where}: kind must be one of {sorted(KINDS)}")
        node = Node(
            id=required_text(where, item, "id"),
            label=required_text(where, item, "label"),
            kind=kind,
            row=int(item["row"]),
            col=int(item["col"]),
            count=text_field(where, item, "count") or None,
            detail=text_field(where, item, "detail"),
        )
        if node.detail and node.label not in NAMED_PARTS | {"Model"}:
            raise SpecError(f"{where}: only a Model or a named part has a detail; its label says what it is")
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
        where = f"edge {item.get('from')}->{item.get('to')}"
        check_keys(where, item, EDGE_KEYS)
        edge = Edge(
            source=required_text(where, item, "from"),
            target=required_text(where, item, "to"),
            label=text_field(where, item, "label"),
        )
        for end in (edge.source, edge.target):
            if end not in nodes:
                raise SpecError(f"edge {edge.source}->{edge.target}: unknown node {end!r}")
        if edge.source == edge.target:
            raise SpecError(f"edge {edge.source}->{edge.target} is a loop")
        edges.append(edge)

    builds = []
    owner: dict[str, str] = {}
    for item in raw.get("builds", []):
        where = f"build {item.get('call')!r}"
        check_keys(where, item, BUILD_KEYS)
        build = Build(call=text_field(where, item, "call"), nodes=[str(i) for i in item.get("nodes", [])])
        if not build.call or not build.nodes:
            raise SpecError(f"{where}: needs a call and at least one node")
        for node_id in build.nodes:
            if node_id not in nodes:
                raise SpecError(f"{where}: unknown node {node_id!r}")
            # A build starts Neat APIs and any node the application adds to that graph, such as
            # a custom result sink, but nothing outside the application.
            if nodes[node_id].kind == "external":
                raise SpecError(f"{where}: node {node_id!r} is outside the application")
            if node_id in owner:
                raise SpecError(f"node {node_id!r} is in both {owner[node_id]!r} and {build.call!r}")
            owner[node_id] = build.call
        builds.append(build)

    return Spec(title=text_field(str(path), raw, "title"), note=text_field(str(path), raw, "note"),
                mode=text_field(str(path), raw, "mode"), nodes=nodes, edges=edges, builds=builds)


def layout(spec: Spec) -> tuple[float, float]:
    nodes = list(spec.nodes.values())
    n_rows = max(n.row for n in nodes) + 1
    n_cols = max(n.col for n in nodes) + 1

    # Every box has one size: the widest name or detail, and a detail line when any box has one.
    box_w = max(BOX_MIN_W, max(n.text_width() for n in nodes) + 2 * BOX_PAD_X)
    box_h = BOX_H + (DETAIL_LINE_H if any(n.detail for n in nodes) else 0.0)

    # A gap between two columns fits the widest label on an edge that crosses it.
    col_gap = [COL_GAP] * max(n_cols - 1, 0)
    for e in spec.edges:
        s, t = spec.nodes[e.source], spec.nodes[e.target]
        if s.row == t.row and e.label:
            need = sans_width(e.label, EDGE_SIZE) + 32
            lo, hi = sorted((s.col, t.col))
            if hi - lo == 1:
                col_gap[lo] = max(col_gap[lo], need)

    top = MARGIN + (TITLE_H if spec.title else 0.0) + (NOTE_H if spec.note else 0.0)
    top += BUILD_PAD if spec.builds else 0.0
    col_x = [MARGIN]
    for gap in col_gap:
        col_x.append(col_x[-1] + box_w + gap)
    row_y = [top + r * (box_h + ROW_GAP) for r in range(n_rows)]

    for n in nodes:
        n.w, n.h = box_w, box_h
        n.x, n.y = col_x[n.col], row_y[n.row]

    outline_builds(spec)
    right = max([n.x + n.w for n in nodes] + [b.rect[2] for b in spec.builds])
    bottom = max([n.y + n.h for n in nodes] + [b.rect[3] for b in spec.builds])
    return right + MARGIN, bottom + MARGIN


def boxes_overlap(a: tuple[float, ...], b: tuple[float, ...]) -> bool:
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


def outline_builds(spec: Spec) -> None:
    """Size each build's outline around its boxes, and refuse one that would hold another box."""
    for b in spec.builds:
        members = [spec.nodes[i] for i in b.nodes]
        b.rect = (min(n.x for n in members) - BUILD_PAD, min(n.y for n in members) - BUILD_PAD,
                  max(n.x + n.w for n in members) + BUILD_PAD, max(n.y + n.h for n in members) + BUILD_PAD)
        for n in spec.nodes.values():
            if n.id not in b.nodes and boxes_overlap(b.rect, (n.x, n.y, n.x + n.w, n.y + n.h)):
                raise SpecError(f"build {b.call!r} would enclose {n.id!r}: move it out of the outline, "
                                "or move the build's boxes next to each other")
    for i, a in enumerate(spec.builds):
        for b in spec.builds[i + 1:]:
            if boxes_overlap(a.rect, b.rect):
                raise SpecError(f"builds {a.call!r} and {b.call!r} overlap: put a row or col between them")


def outline_segments(spec: Spec) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    segs = []
    for b in spec.builds:
        x0, y0, x1, y1 = b.rect
        segs += [((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))]
    return segs


def place_legends(spec: Spec) -> None:
    """Put each build's call on the top of its outline, at the left corner or else the right one,
    where no edge crosses it."""
    lines = [seg for e in spec.edges for seg in segments(e.points)]
    for b in spec.builds:
        x0, y0, x1, _ = b.rect
        lw = mono_width(b.call, BUILD_SIZE) + 8
        lh = BUILD_SIZE + 4
        for lx in (x0 + BUILD_LEGEND_INSET, x1 - BUILD_LEGEND_INSET - lw):
            box = (lx, y0 - lh / 2, lx + lw, y0 + lh / 2)
            if not any(boxes_overlap(box, (min(p[0], q[0]) - 1, min(p[1], q[1]) - 1,
                                           max(p[0], q[0]) + 1, max(p[1], q[1]) + 1))
                       for p, q in lines):
                b.legend = box
                break
        else:
            raise SpecError(f"no clear place for the label of build {b.call!r}: an edge crosses "
                            "both top corners of its outline")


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


def label_box(edge: Edge, spec: Spec, placed: list[tuple[float, float, float, float]],
              width: float) -> tuple[float, float, float, float]:
    """Return the label's box (x0, y0, x1, y1) beside the edge's longest segment.

    A horizontal segment gets its label above the line, and a vertical one to its right.
    The label slides along the segment, then moves to the other side, until it touches
    no other line, box, or label, as the second arrow of a two-way pair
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
    obstacles += outline_segments(spec)
    boxes = [(n.x, n.y, n.x + n.w, n.y + n.h) for n in spec.nodes.values()] + placed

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


def key_items(spec: Spec) -> list[tuple[str, str]]:
    """The (color, name) of each kind the image uses, in the order KINDS lists them."""
    used = {n.kind for n in spec.nodes.values()}
    return [KINDS[kind] for kind in KINDS if kind in used]


def key_width(items: list[tuple[str, str]]) -> float:
    return (sum(KEY_SWATCH_W + 8 + sans_width(name, KEY_SIZE) for _, name in items)
            + KEY_GAP * (len(items) - 1))


def render(spec: Spec) -> str:
    width, height = layout(spec)
    route(spec)
    place_legends(spec)
    legends = [b.legend for b in spec.builds]
    labels: list[tuple[Edge, tuple[float, float, float, float]]] = []
    # A label may widen the card, but only as far as the widest label could need.
    reach = width + max([sans_width(e.label, EDGE_SIZE) + 2 * LABEL_GAP for e in spec.edges], default=0.0)
    for e in spec.edges:
        if e.label:
            labels.append((e, label_box(e, spec, legends + [box for _, box in labels], reach)))
    items = key_items(spec)
    # The card grows to hold the title, the note, every label, and the key, not only the boxes.
    right_edges = [width - MARGIN] + [box[2] for _, box in labels]
    right_edges.append(MARGIN + sans_width(spec.title, TITLE_SIZE))
    right_edges.append(MARGIN + sans_width(spec.note, NOTE_SIZE))
    right_edges.append(MARGIN + key_width(items))
    width = max(right_edges) + MARGIN
    drawing_bottom = max([height - MARGIN] + [box[3] for _, box in labels])
    key_y = drawing_bottom + KEY_TOP
    height = key_y + KEY_ROW_H + MARGIN / 2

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
    if spec.note:
        note_y = MARGIN + (TITLE_H if spec.title else 0.0) + NOTE_SIZE - 6
        w(f'<text x="{fmt(MARGIN)}" y="{fmt(note_y)}" font-family="{FONT_SANS}" '
          f'font-size="{fmt(NOTE_SIZE)}" fill="{MUTED}">{escape(spec.note)}</text>')

    for b in spec.builds:
        x0, y0, x1, y1 = b.rect
        w(f'<rect x="{fmt(x0)}" y="{fmt(y0)}" width="{fmt(x1 - x0)}" height="{fmt(y1 - y0)}" '
          f'rx="{fmt(RADIUS + BUILD_PAD / 2)}" fill="none" stroke="{SIMA_BLUE}" stroke-width="4" stroke-dasharray="8 5"/>')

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

    for e, (x0, y0, x1, y1) in labels:
        w(f'<rect x="{fmt(x0)}" y="{fmt(y0)}" width="{fmt(x1 - x0)}" height="{fmt(y1 - y0)}" '
          f'fill="{PANEL}" opacity="0.9"/>')
        w(f'<text x="{fmt((x0 + x1) / 2)}" y="{fmt(y1 - 4)}" text-anchor="middle" '
          f'font-family="{FONT_SANS}" font-size="{fmt(EDGE_SIZE)}" fill="{MUTED}">{escape(e.label)}</text>')

    for b in spec.builds:
        x0, y0, x1, y1 = b.legend
        w(f'<rect x="{fmt(x0)}" y="{fmt(y0)}" width="{fmt(x1 - x0)}" height="{fmt(y1 - y0)}" fill="{PANEL}"/>')
        w(f'<text x="{fmt((x0 + x1) / 2)}" y="{fmt(y1 - 4)}" text-anchor="middle" font-family="{FONT_MONO}" '
          f'font-size="{fmt(BUILD_SIZE)}" font-weight="700" fill="{SIMA_BLUE}">{escape(b.call)}</text>')

    for n in sorted(spec.nodes.values(), key=lambda n: (n.row, n.col)):
        w(f'<rect x="{fmt(n.x)}" y="{fmt(n.y)}" width="{fmt(n.w)}" height="{fmt(n.h)}" '
          f'rx="{fmt(RADIUS)}" fill="{KINDS[n.kind][0]}"/>')
        name_y = n.cy - (DETAIL_LINE_H / 2 if n.detail else 0.0) + NAME_SIZE * 0.35
        w(f'<text x="{fmt(n.cx)}" y="{fmt(name_y)}" text-anchor="middle" font-family="{FONT_SANS}" '
          f'font-size="{fmt(NAME_SIZE)}" font-weight="600" fill="{INK}">{escape(n.name)}</text>')
        if n.detail:
            w(f'<text x="{fmt(n.cx)}" y="{fmt(name_y + DETAIL_LINE_H)}" text-anchor="middle" '
              f'font-family="{FONT_SANS}" font-size="{fmt(DETAIL_SIZE)}" fill="{INK}">'
              f"{escape(n.bracket)}</text>")

    # The key, centered under a divider at the foot of the card.
    w(f'<line x1="{fmt(MARGIN)}" y1="{fmt(key_y)}" x2="{fmt(width - MARGIN)}" y2="{fmt(key_y)}" '
      f'stroke="{PANEL_LINE}" stroke-width="1"/>')
    x = (width - key_width(items)) / 2
    swatch_y = key_y + (KEY_ROW_H - KEY_SWATCH_H) / 2
    for color, name in items:
        w(f'<rect x="{fmt(x)}" y="{fmt(swatch_y)}" width="{fmt(KEY_SWATCH_W)}" height="{fmt(KEY_SWATCH_H)}" '
          f'rx="3" fill="{color}"/>')
        w(f'<text x="{fmt(x + KEY_SWATCH_W + 8)}" y="{fmt(swatch_y + KEY_SWATCH_H - 1)}" '
          f'font-family="{FONT_SANS}" font-size="{fmt(KEY_SIZE)}" fill="{MUTED}">{escape(name)}</text>')
        x += KEY_SWATCH_W + 8 + sans_width(name, KEY_SIZE) + KEY_GAP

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
