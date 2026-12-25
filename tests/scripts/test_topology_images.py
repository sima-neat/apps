"""Repository contract: every topology image is drawn by scripts/render_topology.py.

`agents/skills/apps-draw-topology-image` writes `topology.json`, the source of an example's
graph topology, and the script draws `topology.svg` from it. An SVG edited by hand, or left
behind after its spec or the style changed, shows a graph the example does not have.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

APPS_ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "render_topology_for_test", APPS_ROOT / "scripts" / "render_topology.py"
)
RENDER = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = RENDER  # dataclasses resolve annotations through sys.modules
SPEC.loader.exec_module(RENDER)

TOPOLOGY_SPECS = sorted((APPS_ROOT / "portal" / "assets" / "examples").glob("*/*/topology*.json"))


def spec_id(spec: Path) -> str:
    return spec.parent.name if spec.stem == "topology" else f"{spec.parent.name}/{spec.stem}"
ALLOWED_COLORS = {
    color.lower()
    for color in (
        RENDER.SIMA_LIME, RENDER.SIMA_BLUE, RENDER.SIMA_ORANGE, RENDER.SIMA_PURPLE,
        RENDER.INK, RENDER.MUTED, RENDER.PANEL, RENDER.PANEL_LINE,
    )
}


def test_topology_specs_were_found() -> None:
    assert TOPOLOGY_SPECS, "no portal/assets/examples/*/*/topology.json"


def test_every_example_has_a_topology_spec() -> None:
    examples = {
        (readme.parent.parent.name, readme.parent.name)
        for readme in (APPS_ROOT / "examples").glob("*/*/README.md")
    }
    defaults = {
        (spec.parent.parent.name, spec.parent.name)
        for spec in TOPOLOGY_SPECS
        if spec.stem == "topology"
    }
    all_owners = {(spec.parent.parent.name, spec.parent.name) for spec in TOPOLOGY_SPECS}
    missing = sorted(f"{category}/{example}" for category, example in examples - defaults)
    extra = sorted(f"{category}/{example}" for category, example in all_owners - examples)
    assert not missing, f"examples missing topology.json: {missing}"
    assert not extra, f"topology spec without a matching example: {extra}"


def test_multi_mode_examples_label_every_topology_spec() -> None:
    by_example: dict[Path, list[Path]] = {}
    for spec in TOPOLOGY_SPECS:
        by_example.setdefault(spec.parent, []).append(spec)
    for asset_dir, specs in by_example.items():
        if len(specs) <= 1:
            continue
        for spec in specs:
            loaded = RENDER.load_spec(spec)
            assert loaded.mode.strip(), f"{asset_dir.name}/{spec.name} needs a nonempty 'mode' label"


@pytest.mark.parametrize("spec", TOPOLOGY_SPECS, ids=spec_id)
def test_committed_svg_matches_its_spec(spec: Path) -> None:
    svg = spec.with_suffix(".svg")
    assert svg.is_file(), f"{svg} is missing: run scripts/render_topology.py {spec}"
    assert svg.read_text(encoding="utf-8") == RENDER.render(RENDER.load_spec(spec)), (
        f"{svg} is out of date: run scripts/render_topology.py {spec}"
    )


@pytest.mark.parametrize("spec", TOPOLOGY_SPECS, ids=spec_id)
def test_svg_uses_only_recorded_colors(spec: Path) -> None:
    text = spec.with_suffix(".svg").read_text(encoding="utf-8")
    colors = {c.lower() for c in re.findall(r"#[0-9a-fA-F]{6}\b", text)}
    assert colors <= ALLOWED_COLORS, f"unrecorded colors: {sorted(colors - ALLOWED_COLORS)}"


def placed_labels(spec: object) -> list[tuple[float, float, float, float]]:
    """Lay out a spec as render() does and return its edge label boxes."""
    width, _ = RENDER.layout(spec)
    RENDER.route(spec)
    reach = width + max(
        [RENDER.sans_width(e.label, RENDER.EDGE_SIZE) + 2 * RENDER.LABEL_GAP for e in spec.edges],
        default=0.0,
    )
    boxes: list[tuple[float, float, float, float]] = []
    for e in spec.edges:
        if e.label:
            boxes.append(RENDER.label_box(e, spec, list(boxes), reach))
    return boxes


def overlaps(a: tuple[float, ...], b: tuple[float, ...]) -> bool:
    return not (a[2] <= b[0] or a[0] >= b[2] or a[3] <= b[1] or a[1] >= b[3])


@pytest.mark.parametrize("spec", TOPOLOGY_SPECS, ids=spec_id)
def test_labels_cover_no_box_and_no_other_label(spec: Path) -> None:
    topology = RENDER.load_spec(spec)
    labels = placed_labels(topology)
    nodes = [(n.x, n.y, n.x + n.w, n.y + n.h) for n in topology.nodes.values()]
    for i, label in enumerate(labels):
        assert label[0] >= 0 and label[1] >= 0, f"label at {label} leaves the card"
        assert not any(overlaps(label, box) for box in nodes), f"label at {label} covers a box"
        assert not any(overlaps(label, other) for other in labels[i + 1:]), f"labels overlap at {label}"


@pytest.mark.parametrize("spec", TOPOLOGY_SPECS, ids=spec_id)
def test_key_sits_below_every_box_and_label(spec: Path) -> None:
    topology = RENDER.load_spec(spec)
    lowest = max([n.y + n.h for n in topology.nodes.values()] + [box[3] for box in placed_labels(topology)])
    divider = re.search(r'<line x1="[\d.]+" y1="([\d.]+)"', spec.with_suffix(".svg").read_text(encoding="utf-8"))
    assert divider, "the image has no key"
    assert float(divider.group(1)) > lowest


# Words that belong in the README text, not on an arrow: link policies and queue behavior.
POLICY_WORDS = re.compile(r"\b(latest|newest|oldest|every frame|leaky|drops?|holds|per stream)\b", re.IGNORECASE)
# A function or module name: snake_case, a call, a path, or a C++ scope.
CODE_NAME = re.compile(r"[a-z0-9]_[a-z0-9]|\(|/|::")


@pytest.mark.parametrize("spec", TOPOLOGY_SPECS, ids=spec_id)
def test_labels_follow_the_words_the_skill_sets(spec: Path) -> None:
    """agents/skills/apps-draw-topology-image "Words": plain words, no policies, no code names."""
    topology = RENDER.load_spec(spec)
    request_nodes = set()
    for build in topology.builds:
        if build.call.endswith(".stream()") and any(topology.nodes[n].label == "ASRModel" for n in build.nodes):
            assert build.call == "ASRModel.stream()"
            request_nodes.update(build.nodes)
        if build.call in {"model.build()", "Model.build()"} and "runner.run()" in topology.note:
            request_nodes.update(build.nodes)
    for e in topology.edges:
        assert not POLICY_WORDS.search(e.label), f"edge {e.source}->{e.target}: policy in {e.label!r}"
        assert not CODE_NAME.search(e.label), f"edge {e.source}->{e.target}: code name in {e.label!r}"
        if e.source in request_nodes or e.target in request_nodes:
            assert not e.label.startswith(("push, ", "pull, ")), f"Name the request or result on {e.label!r}"
        elif (topology.nodes[e.source].kind, topology.nodes[e.target].kind) == ("app", "neat"):
            assert e.label.startswith("push, "), f"edge {e.source}->{e.target}: application code pushes"
    for n in topology.nodes.values():
        if n.kind != "neat":
            assert not CODE_NAME.search(n.label), f"node {n.id}: code name in {n.label!r}"


def normalized(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


@pytest.mark.parametrize("spec", TOPOLOGY_SPECS, ids=spec_id)
def test_every_neat_part_appears_in_the_example_code(spec: Path) -> None:
    """A spec drifts from the code when nothing reads both, so each Neat part must be in main.

    A multi-process Python example without src/*/main.py, such as neat-genai-studio, is checked
    against its Python files under src/. An example with no main of its own, such as
    docker/parallel-apps, draws how it deploys other examples, and its Neat parts must be in the
    files under src/common that do it. A main.py that picks a model's class from model.id holds no
    Neat flow and no `import pyneat`, so its Neat parts must be in the classes in utils/.
    """
    example = APPS_ROOT / "examples" / spec.parent.parent.name / spec.parent.name
    sources = list((example / "src").glob("*/main.py")) + list((example / "src").glob("*/main.cpp"))
    main_py = example / "src" / "python" / "main.py"
    if main_py in sources and "import pyneat" not in main_py.read_text(encoding="utf-8"):
        sources += sorted((main_py.parent / "utils").glob("*.py"))
    if not sources:
        sources = sorted(p for p in (example / "src").rglob("*.py") if p.is_file())
    if not sources:
        sources = sorted(p for p in (example / "src" / "common").glob("*") if p.is_file())
    assert sources, f"no main.py, main.cpp, Python source, or src/common file under {example / 'src'}"
    code = "\n".join(path.read_text(encoding="utf-8") for path in sources)
    flat = normalized(code)
    for n in RENDER.load_spec(spec).nodes.values():
        if n.kind != "neat":
            continue
        assert normalized(n.label) in flat, f"{n.label} is not in {example.name}'s main"
        if n.label == "Output" and n.detail:
            # A per-stream name, such as frames_i, is built in code from its prefix.
            name = f'"{n.detail.removesuffix("_i")}' + ('"' if not n.detail.endswith("_i") else "_")
            assert name in code, f"Output {n.detail} is not in {example.name}'s main"
    for b in RENDER.load_spec(spec).builds:
        # graph.build() and model.build() name the call, not the variable, so match the method.
        method = b.call.split(".")[-1].removesuffix("()")
        assert f".{method}(" in code, f"{b.call} is not in {example.name}'s main"


def test_renderer_rejects_a_key_it_does_not_draw(tmp_path: Path) -> None:
    spec = tmp_path / "topology.json"
    spec.write_text(
        json.dumps({
            "nodes": [{"id": "a", "label": "A", "kind": "neat", "row": 0, "col": 0}],
            "edges": [],
            "groups": [{"label": "Run", "nodes": ["a"]}],
        }),
        encoding="utf-8",
    )
    with pytest.raises(RENDER.SpecError, match="unknown keys"):
        RENDER.load_spec(spec)


def test_same_spec_renders_the_same_svg(tmp_path: Path) -> None:
    spec = tmp_path / "topology.json"
    spec.write_text(
        json.dumps({
            "title": "How does a frame move through sample?",
            "nodes": [
                {"id": "in", "label": "RtspDecodedInput", "kind": "neat", "row": 0, "col": 0},
                {"id": "m", "label": "Model", "kind": "neat", "row": 1, "col": 0},
                {"id": "out", "label": "Insight", "kind": "external", "row": 1, "col": 1},
            ],
            "edges": [
                {"from": "in", "to": "m", "label": "NV12 frames"},
                {"from": "m", "to": "out", "label": "boxes as JSON"},
            ],
        }),
        encoding="utf-8",
    )
    first = RENDER.render(RENDER.load_spec(spec))
    assert first == RENDER.render(RENDER.load_spec(spec))
    assert first.startswith("<svg ")


def test_renderer_rejects_an_edge_through_a_box(tmp_path: Path) -> None:
    spec = tmp_path / "topology.json"
    spec.write_text(
        json.dumps({
            "nodes": [
                {"id": "a", "label": "A", "kind": "neat", "row": 0, "col": 0},
                {"id": "b", "label": "B", "kind": "neat", "row": 1, "col": 0},
                {"id": "c", "label": "C", "kind": "neat", "row": 2, "col": 0},
            ],
            "edges": [{"from": "a", "to": "c"}],
        }),
        encoding="utf-8",
    )
    with pytest.raises(RENDER.SpecError, match="no clear path"):
        RENDER.render(RENDER.load_spec(spec))


def test_renderer_rejects_a_label_with_no_clear_place(tmp_path: Path) -> None:
    spec = tmp_path / "topology.json"
    spec.write_text(
        json.dumps({
            "nodes": [
                {"id": "e", "label": "E", "kind": "neat", "row": 0, "col": 0},
                {"id": "f", "label": "F", "kind": "neat", "row": 1, "col": 0},
                {"id": "a", "label": "A", "kind": "neat", "row": 0, "col": 1},
                {"id": "b", "label": "B", "kind": "neat", "row": 1, "col": 1},
                {"id": "c", "label": "C", "kind": "neat", "row": 0, "col": 2},
                {"id": "d", "label": "D", "kind": "neat", "row": 1, "col": 2},
            ],
            "edges": [
                {"from": "e", "to": "f"},
                {"from": "a", "to": "b", "label": "a very long label that needs room on both sides of the link"},
                {"from": "c", "to": "d"},
            ],
        }),
        encoding="utf-8",
    )
    with pytest.raises(RENDER.SpecError, match="no clear place for the label of edge a->b"):
        RENDER.render(RENDER.load_spec(spec))



def test_ports_stay_on_their_box_when_many_links_share_a_side(tmp_path: Path) -> None:
    spec = tmp_path / "topology.json"
    rows = (0, 1, 2, 4, 5, 6)
    spec.write_text(
        json.dumps({
            "nodes": [{"id": "s", "label": "Source", "kind": "neat", "row": 3, "col": 0}]
            + [{"id": f"t{r}", "label": f"T{r}", "kind": "neat", "row": r, "col": 1} for r in rows],
            "edges": [{"from": "s", "to": f"t{r}"} for r in rows],
        }),
        encoding="utf-8",
    )
    loaded = RENDER.load_spec(spec)
    RENDER.layout(loaded)
    # Every link leaves the right side of the 40 px high source box.
    choice = {i: ("L-hv", "right", "top") for i in range(len(rows))}
    offsets = RENDER.assign_ports(loaded, choice)
    half = loaded.nodes["s"].h / 2 - RENDER.PORT_INSET
    assert all(abs(offsets[(i, "s")]) <= half for i in range(len(rows)))


def test_label_stays_off_the_other_legs_of_its_own_edge(tmp_path: Path) -> None:
    spec = tmp_path / "topology.json"
    spec.write_text(
        json.dumps({
            "nodes": [
                {"id": "a", "label": "A", "kind": "neat", "row": 0, "col": 0},
                {"id": "b", "label": "B", "kind": "neat", "row": 1, "col": 1},
            ],
            "edges": [{"from": "a", "to": "b", "label": "a label much wider than the jog"}],
        }),
        encoding="utf-8",
    )
    loaded = RENDER.load_spec(spec)
    width, _ = RENDER.layout(loaded)
    RENDER.route(loaded)
    edge = loaded.edges[0]
    # A Z route whose middle leg is the longest but shorter than the label.
    x, y = loaded.nodes["a"].cx, loaded.nodes["a"].y + loaded.nodes["a"].h
    edge.points = [(x, y), (x, y + 20), (x + 60, y + 20), (x + 60, y + 40)]
    # Either the label finds a place off both other legs, or the renderer refuses the spec.
    try:
        bx0, by0, bx1, by1 = RENDER.label_box(edge, loaded, [], width + 400)
    except RENDER.SpecError:
        return
    for (px, py), (qx, qy) in (edge.points[0:2], edge.points[2:4]):
        assert max(px, qx) < bx0 or min(px, qx) > bx1 or max(py, qy) < by0 or min(py, qy) > by1


def test_renderer_rejects_a_build_outline_around_another_box(tmp_path: Path) -> None:
    spec = tmp_path / "topology.json"
    spec.write_text(json.dumps({
        "nodes": [
            {"id": "a", "label": "RtspEncodedInput", "kind": "neat", "row": 0, "col": 0},
            {"id": "app", "label": "Read the frame", "kind": "app", "row": 1, "col": 0},
            {"id": "b", "label": "Output", "kind": "neat", "row": 2, "col": 0},
        ],
        "edges": [],
        "builds": [{"call": "graph.build()", "nodes": ["a", "b"]}],
    }), encoding="utf-8")

    with pytest.raises(RENDER.SpecError, match="would enclose 'app'"):
        RENDER.render(RENDER.load_spec(spec))


@pytest.mark.parametrize("label", [None, {"text": "A"}, 3, " "])
def test_renderer_rejects_a_label_that_is_not_a_nonempty_string(tmp_path: Path, label) -> None:
    spec = tmp_path / "topology.json"
    spec.write_text(
        json.dumps({
            "title": "How does a frame move through sample?",
            "nodes": [{"id": "a", "label": label, "kind": "neat", "row": 0, "col": 0}],
            "edges": [],
        }),
        encoding="utf-8",
    )
    with pytest.raises(RENDER.SpecError, match="label must be"):
        RENDER.load_spec(spec)


def test_renderer_rejects_an_edge_label_that_is_not_a_string(tmp_path: Path) -> None:
    spec = tmp_path / "topology.json"
    spec.write_text(
        json.dumps({
            "title": "How does a frame move through sample?",
            "nodes": [
                {"id": "a", "label": "A", "kind": "neat", "row": 0, "col": 0},
                {"id": "b", "label": "B", "kind": "neat", "row": 1, "col": 0},
            ],
            "edges": [{"from": "a", "to": "b", "label": None}],
        }),
        encoding="utf-8",
    )
    with pytest.raises(RENDER.SpecError, match="label must be one string"):
        RENDER.load_spec(spec)


def test_build_holds_graph_owned_application_code_but_nothing_external(tmp_path: Path) -> None:
    spec = tmp_path / "topology.json"
    nodes = [
        {"id": "model", "label": "Model", "kind": "neat", "row": 0, "col": 0},
        {"id": "sink", "label": "Boxes back over PCIe", "kind": "app", "row": 1, "col": 0},
        {"id": "insight", "label": "Insight", "kind": "external", "row": 2, "col": 0},
    ]
    spec.write_text(json.dumps({"nodes": nodes, "edges": [],
                                "builds": [{"call": "graph.build()", "nodes": ["model", "sink"]}]}),
                    encoding="utf-8")
    RENDER.render(RENDER.load_spec(spec))

    spec.write_text(json.dumps({"nodes": nodes, "edges": [],
                                "builds": [{"call": "graph.build()", "nodes": ["model", "sink", "insight"]}]}),
                    encoding="utf-8")
    with pytest.raises(RENDER.SpecError, match="outside the application"):
        RENDER.load_spec(spec)
