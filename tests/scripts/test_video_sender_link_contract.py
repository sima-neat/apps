"""Repository contract: every example connects its VideoSender with a plain `connect`.

`docs/neat-api-cheat-sheet/graph/links.md` holds the rule and the reason (core#1587).

A connect breaks the rule when it passes link options to a sender. The options are a third
argument, an `options=` keyword, or `**` keywords. A sender is one of these:

- a `VideoSender(` or `video_sender(` call
- a call to a function of the same file that makes one
- a name or attribute the same file binds to one by assignment, by `x.add(sender)`, or by
  `x.connect(Input(...), sender)`

Names are file-wide. Python is read with `ast`. C++ is read with a small regex scan of the
code, with comments and strings blanked. The scan makes one pass, so it can miss a name bound
from another bound name, or a helper that calls a helper defined after it.

The guard: every example source file that makes a sender call must yield a sender connect
whose source is not an `Input`, unless `EXEMPT` names the file with its reason. The guard works
per file. A file with several sender connects passes once the scan sees any one of them, as in
single-stream-object-detector and single-stream-instance-segmenter. So the guard fails only a
file in which the scan sees no sender connect.

The scan does not follow these forms:

- a sender passed as a function argument, or wrapped in `std::move(...)`
- a sender stored with `append`, `push_back`, or `emplace`, or read through a subscript
- a sender inside a lambda or a ternary
- a sender copied as `Graph sender(video)` in C++
- a sender built by a helper in another file
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
SENDERS = {"VideoSender", "video_sender"}
PATCHCORE = "examples/anomaly-detection/patchcore-anomaly-detector/src"
# The application pushes frames into the sender's graph, so it has no connect.
EXEMPT = {f"{PATCHCORE}/cpp/main.cpp": "push-fed", f"{PATCHCORE}/python/main.py": "push-fed"}

CPP_BLANK = re.compile(r'"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'|//[^\n]*|/\*[\s\S]*?\*/')
CPP_FUNCTION = re.compile(r"\b([A-Za-z_]\w*)\s*\(")
CPP_BODY = re.compile(r"\s*(?:const\s*)?(?:noexcept\s*)?(?:->\s*[\w:<>]+\s*)?\{")
CPP_CALL = re.compile(r"(?:\w+\s*(?:::|\.|->)\s*)*(\w+)\s*\(")
CPP_REFERENCE = re.compile(r"\w+((?:\s*(?:\.|->)\s*\w+)*)")
OWNER = r"(?<![.>\w])((?:\w+\s*(?:\.|->)\s*)*)(\w+)\s*"
CPP_ASSIGN = re.compile(OWNER + r"=(?!=)([^;]*);")
CPP_BUILD = re.compile(OWNER + r"(?:\.|->)\s*(add|connect)\s*\(")
CPP_INPUT = re.compile(r"\s*[\w:]*\bInput\s*\(")
NOT_FUNCTIONS = {"if", "for", "while", "switch", "catch", "return", "sizeof", "decltype"}

Connect = tuple[int, bool, bool]  # (line, passes options, its source is an Input)


def _balanced_end(text: str, start: int) -> int:
    """Index just past the bracket that closes the one opened at `start`."""
    depth = 0
    for index in range(start, len(text)):
        depth += (text[index] in "([{") - (text[index] in ")]}")
        if depth == 0:
            return index + 1
    return len(text)


def _arguments(text: str, open_index: int) -> list[str]:
    parts, depth, current = [], 0, ""
    for char in text[open_index + 1 : _balanced_end(text, open_index) - 1]:
        depth += (char in "([{") - (char in ")]}")
        if char == "," and depth == 0:
            parts, current = parts + [current.strip()], ""
        else:
            current += char
    return [part for part in parts + [current.strip()] if part]


def _cpp_scan(text: str) -> tuple[bool, list[Connect]]:
    code = CPP_BLANK.sub(lambda m: re.sub(r"[^\n]", " ", m.group()), text)
    factories, names, attributes = set[str](), set[str](), set[str]()

    def is_sender(expr: str) -> bool:
        expr = expr.strip().lstrip("*& ")
        call = CPP_CALL.match(expr)
        if call and _balanced_end(expr, call.end() - 1) == len(expr):
            return call.group(1) in SENDERS | factories
        reference = CPP_REFERENCE.fullmatch(expr)
        last = reference and re.findall(r"\w+", expr)[-1]
        return bool(reference) and last in (attributes if reference.group(1) else names)

    functions = []
    for match in CPP_FUNCTION.finditer(code):
        body = CPP_BODY.match(code, _balanced_end(code, match.end() - 1))
        if match.group(1) not in NOT_FUNCTIONS and body:
            end = _balanced_end(code, body.end() - 1)
            called = set(re.findall(r"(\w+)\s*\(", code[body.end() : end]))
            functions.append((match.group(1), called))
    factories.update(name for name, called in functions if called & (SENDERS | factories))
    for match in CPP_ASSIGN.finditer(code):
        if is_sender(match.group(3)):
            (attributes if match.group(1) else names).add(match.group(2))
    for match in CPP_BUILD.finditer(code):
        args = _arguments(code, match.end() - 1)
        if any(map(is_sender, args)) if match.group(3) == "add" else (
            len(args) >= 2 and CPP_INPUT.match(args[0]) and is_sender(args[1])
        ):
            (attributes if match.group(1) else names).add(match.group(2))

    connects = []
    for match in re.finditer(r"(?:\.|->)\s*connect\s*\(", code):
        args = _arguments(code, match.end() - 1)
        if len(args) >= 2 and is_sender(args[1]):
            line = code.count("\n", 0, match.start()) + 1
            connects.append((line, len(args) > 2, bool(CPP_INPUT.match(args[0]))))
    return re.search(r"\b(?:VideoSender|video_sender)\s*\(", code) is not None, connects


def _python_scan(text: str) -> tuple[bool, list[Connect]]:
    nodes = list(ast.walk(ast.parse(text)))
    calls = [node for node in nodes if isinstance(node, ast.Call)]
    factories, names, attributes = set[str](), set[str](), set[str]()

    def callee(call: ast.Call) -> str | None:
        func = call.func
        return func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)

    def is_input(node: ast.AST | None) -> bool:
        return isinstance(node, ast.Call) and callee(node) in {"input", "Input"}

    def is_sender(node: ast.AST | None) -> bool:
        if isinstance(node, ast.Call):
            return callee(node) in SENDERS | factories
        return getattr(node, "id", None) in names or getattr(node, "attr", None) in attributes

    def bind(target: ast.AST) -> None:
        for element in target.elts if isinstance(target, ast.Tuple) else [target]:
            if isinstance(element, ast.Name):
                names.add(element.id)
            elif isinstance(element, ast.Attribute):
                attributes.add(element.attr)

    functions = [node for node in nodes if isinstance(node, ast.FunctionDef)]
    made = {f.name: {callee(n) for n in ast.walk(f) if isinstance(n, ast.Call)} for f in functions}
    factories.update(name for name, calls in made.items() if calls & (SENDERS | factories))
    for node in nodes:
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and is_sender(node.value):
            for target in getattr(node, "targets", [getattr(node, "target", None)]):
                bind(target)
    for call in calls:
        args = call.args
        builds = callee(call) == "connect" and len(args) >= 2 and is_input(args[0])
        if callee(call) == "add" and any(map(is_sender, args)) or builds and is_sender(args[1]):
            bind(getattr(call.func, "value", None))

    connects = []
    for call in calls:
        if isinstance(call.func, ast.Attribute) and call.func.attr == "connect":
            keywords = {keyword.arg: keyword.value for keyword in call.keywords}
            target = call.args[1] if len(call.args) >= 2 else keywords.get("to_graph")
            if is_sender(target):
                options = len(call.args) > 2 or "options" in keywords or None in keywords
                source = call.args[0] if call.args else keywords.get("from_graph")
                connects.append((call.lineno, options, is_input(source)))
    return any(callee(call) in SENDERS for call in calls), sorted(connects)


def scan(label: str, text: str) -> tuple[bool, list[Connect]]:
    return (_python_scan if label.endswith(".py") else _cpp_scan)(text)


def _scan_examples() -> dict[str, tuple[bool, list[Connect]]]:
    return {
        str(path.relative_to(EXAMPLES.parent)): scan(path.name, path.read_text(encoding="utf-8"))
        for path in sorted(EXAMPLES.glob("*/*/src/**/*"))
        if path.is_file() and path.suffix in {".py", ".cpp", ".cc", ".h", ".hpp"}
    }


def test_every_video_sender_connect_is_plain():
    scans = _scan_examples().items()
    offenders = [f"{label}:{line}" for label, (_, found) in scans for line, bad, _ in found if bad]

    assert not offenders, (
        "connect each VideoSender with a plain connect and no GraphLinkOptions, as "
        "docs/neat-api-cheat-sheet/graph/links.md says:\n" + "\n".join(offenders)
    )


def test_every_file_that_makes_a_sender_has_a_sender_connect_the_scan_sees():
    unseen = [
        label
        for label, (makes, found) in _scan_examples().items()
        if makes and label not in EXEMPT and all(inside for _, _, inside in found)
    ]

    assert not unseen, (
        "these files make a VideoSender, but the scan finds no connect into it. Extend the "
        f"scan, or add the file to EXEMPT with its reason: {unseen}"
    )


def test_every_exempt_file_exists_and_makes_a_sender():
    scans = _scan_examples()
    stale = [label for label in EXEMPT if not scans.get(label, (False, []))[0]]

    assert not stale, f"EXEMPT names files that are gone or make no VideoSender: {stale}"


CASES = {
    "direct.cpp": "void f() { graph.connect(rtsp, groups::VideoSender(o), video_link()); }",
    "pointer.cpp": "void f() { graph->connect(rtsp, groups::VideoSender(o), latest); }",
    "variable.cpp": "void f() { auto video = groups::VideoSender(o);\n g.connect(s, video, l); }",
    "add.cpp": "neat::Graph v(\"v\");\nv.add(groups::VideoSender(o));\ng.connect(s, v, l);",
    "from_input.cpp": (
        "video_graph.connect(nodes::Input(\"video\"), groups::VideoSender(o));\n"
        "graph.connect(split, video_graph, link);"
    ),
    "helper.cpp": (
        "neat::Graph make_sender(const Config& c) { return groups::VideoSender(o); }\n"
        "void f() { graph.connect(src, make_sender(cfg), latest); }"
    ),
    "attribute.cpp": "s.video = groups::VideoSender(o);\ng.connect(x, s.video, l);",
    "dereference.cpp": "auto video = groups::VideoSender(o);\ng.connect(s, *video, l);",
    "direct.py": "g.connect(\n    rtsp,\n    pyneat.groups.video_sender(o),\n    link,\n)\n",
    "keyword.py": "graph.connect(src, pyneat.groups.video_sender(o), options=link)\n",
    "keywords.py": "g.connect(from_graph=s, to_graph=pyneat.groups.video_sender(o), options=l)\n",
    "unpacked.py": "graph.connect(src, pyneat.groups.video_sender(o), **link_keywords)\n",
    "annotated.py": "video: pyneat.Graph = pyneat.groups.video_sender(o)\ng.connect(s, video, l)\n",
    "variable.py": "sender = pyneat.groups.video_sender(o)\ngraph.connect(rtsp, sender, link)\n",
    "add.py": "v = pyneat.Graph('v')\nv.add(pyneat.groups.video_sender(o))\ng.connect(s, v, l)\n",
    "from_input.py": (
        "v = pyneat.Graph('video')\n"
        "v.connect(pyneat.nodes.input('video'), pyneat.groups.video_sender(o))\n"
        "graph.connect(split, v, link)\n"
    ),
    "helper_tuple.py": (
        "def build_video_graph(cfg):\n    graph = pyneat.Graph()\n"
        "    graph.connect(pyneat.nodes.input('video'), pyneat.groups.video_sender(o))\n"
        "    return graph, 9000\n\n\n"
        "video_graph, port = build_video_graph(cfg)\ngraph.connect(split, video_graph, link)\n"
    ),
    "attribute.py": "stream.video = pyneat.groups.video_sender(o)\ng.connect(x, stream.video, l)\n",
}


@pytest.mark.parametrize("label", sorted(CASES))
def test_scan_flags_a_sender_connect_with_options(label: str):
    assert [options for _, options, _ in scan(label, CASES[label])[1]][-1:] == [True]


def test_scan_passes_plain_connects_other_links_comments_and_strings():
    cpp = (
        "// g.connect(s, groups::VideoSender(o), l);\nauto video = groups::VideoSender(o);\n"
        "g.connect(s, video);\ng.connect(decoder, detector, link);\n"
        "log(\"g.connect(s, video, l)\");\n"
    )
    python = (
        "# g.connect(s, video_sender(o), l)\nvideo = pyneat.groups.video_sender(o)\n"
        "g.connect(s, video)\ng.connect(decoder, detector, link)\nlog('g.connect(s, video, l)')\n"
    )

    assert scan("main.cpp", cpp) == scan("main.py", python) == (True, [(3, False, False)])


def test_scan_marks_a_connect_from_an_input():
    cpp = 'v.connect(nodes::Input("video"), groups::VideoSender(o));'
    python = "v.connect(from_graph=pyneat.nodes.input('v'), to_graph=pyneat.groups.video_sender())"

    assert scan("main.cpp", cpp) == scan("main.py", python) == (True, [(1, False, True)])


def test_scan_takes_no_if_block_for_a_function_that_makes_a_sender():
    cpp = (
        "void f() {\n  if (on) { auto video = groups::VideoSender(o); g.connect(s, video); }\n"
        "  g.connect(decoder, make_output(on), link);\n}\n"
        'Graph make_output(bool a) { if (a) { return Output("a"); } return Output("b"); }\n'
    )

    assert scan("main.cpp", cpp) == (True, [(2, False, False)])
