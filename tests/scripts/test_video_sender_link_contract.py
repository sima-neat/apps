"""Repository contract: every example connects its VideoSender with a plain `connect`.

`docs/neat-api-cheat-sheet/graph/links.md` holds the rule and the reason (core#1587).

The scan reads each example's C++ and Python sources under `src/` as text, with literals and
comments blanked. It collects the names that hold a VideoSender graph and the functions that
build one, to a fixed point across the example's files. A connect whose target mentions one of
them may take only two arguments.

Limits: a variable is scoped to the outermost function that binds it, and an attribute, such
as `stream.video`, to the whole example. The scan does not follow code in an f-string, a
helper outside the example, or a C++ template argument list that holds a comma.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

APPS_ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = APPS_ROOT / "examples"
SUFFIXES = {".py": "python", ".cpp": "cpp", ".cc": "cpp", ".h": "cpp", ".hpp": "cpp"}

SENDER_CALL = re.compile(r"\b(?:VideoSender|video_sender)\s*\(")
SENDER_REFERENCE = re.compile(r"^[\w.:]*\b(?:VideoSender|video_sender)$")
CONNECT_CALL = re.compile(r"(?:\.|->)\s*connect\s*\(")
MEMBER_BUILD = re.compile(r"\b([A-Za-z_]\w*)\s*(?:\.|->)\s*(add|connect)\s*\(")
INPUT_NODE = re.compile(r"^(?:[\w.:]*\b)?(?:Input|input)\s*\(")
IDENTIFIER = re.compile(r"[A-Za-z_]\w*")
PY_FUNCTION = re.compile(r"^([ \t]*)(?:async[ \t]+)?def\s+(\w+)\s*\(", re.MULTILINE)
PY_FOR = re.compile(r"^[ \t]*for\s+(.+?)\s+in\s+(.+?):[ \t]*$", re.MULTILINE)
PY_IMPORT = re.compile(r"^[ \t]*from\s+[\w.]+\s+import\s+\(?([^)\n]+)", re.MULTILINE)
CPP_FUNCTION = re.compile(r"\b([A-Za-z_]\w*)\s*\(")
CPP_BODY = re.compile(
    r"\s*(?:const\b\s*)?(?:noexcept\b\s*)?(?:override\b\s*)?(?:->\s*[\w:<>,\s*&]+?\s*)?\{"
)
CPP_DECLARATION = re.compile(
    r"(?<![\w.:>])([A-Za-z_][\w:]*(?:<[^;{}()]*>)?)(?:\s*[*&]\s*|\s+)([A-Za-z_]\w*)\s*([({])"
)
CPP_KEYWORDS = {"if", "for", "while", "switch", "catch", "return", "sizeof", "decltype"}
NOT_A_TYPE = {"return", "new", "else", "case", "throw", "delete", "co_return", "goto", "using"}
OPEN, CLOSE = "([{", ")]}"


def _blank_strings_and_comments(text: str, language: str) -> str:
    """Replace literals and comments with spaces, keeping offsets and line numbers."""
    if language == "python":
        pattern = r'"""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\'|"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'|#[^\n]*'
    else:
        pattern = r'"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'|//[^\n]*|/\*[\s\S]*?\*/'
    return re.sub(pattern, lambda m: re.sub(r"[^\n]", " ", m.group()), text)


def _balanced_end(text: str, start: int) -> int:
    """Index just past the bracket that closes the one opened at `start`."""
    depth = 0
    for index in range(start, len(text)):
        if text[index] in OPEN:
            depth += 1
        elif text[index] in CLOSE:
            depth -= 1
            if depth == 0:
                return index + 1
    return len(text)


def _statement_end(text: str, start: int, language: str) -> int:
    """Index of the `;` (C++) or the newline (Python) that ends the statement at depth 0."""
    depth = 0
    for index in range(start, len(text)):
        char = text[index]
        if char in OPEN:
            depth += 1
        elif char in CLOSE:
            depth -= 1
        elif depth <= 0 and char == ";":
            return index
        elif depth <= 0 and char == "\n" and language == "python":
            if _preceding(text, index).endswith("\\"):
                continue
            return index
    return len(text)


def _split_arguments(inner: str) -> list[str]:
    parts, depth, current = [], 0, []
    for char in inner:
        if char in OPEN:
            depth += 1
        elif char in CLOSE:
            depth -= 1
        if char == "," and depth == 0:
            parts.append("".join(current).strip())
            current = []
        else:
            current.append(char)
    parts.append("".join(current).strip())
    return [part for part in parts if part]


def _functions(text: str, language: str) -> list[tuple[str, int, int]]:
    """Every function definition as (name, start, end of body)."""
    found = []
    if language == "python":
        for match in PY_FUNCTION.finditer(text):
            indent = len(match.group(1))
            signature_end = _balanced_end(text, match.end() - 1)
            newline = text.find("\n", signature_end)
            end = len(text)
            if newline >= 0:
                dedent = re.compile(rf"^[ \t]{{0,{indent}}}\S", re.MULTILINE)
                next_statement = dedent.search(text, newline + 1)
                end = next_statement.start() if next_statement else len(text)
            found.append((match.group(2), match.start(), end))
        return found
    for match in CPP_FUNCTION.finditer(text):
        if match.group(1) in CPP_KEYWORDS:
            continue
        body = CPP_BODY.match(text, _balanced_end(text, match.end() - 1))
        if body:
            found.append((match.group(1), match.start(), _balanced_end(text, body.end() - 1)))
    return found


def _outermost(functions: list[tuple[str, int, int]]) -> list[tuple[int, int]]:
    scopes, end = [], -1
    for _, start, stop in sorted(functions, key=lambda function: (function[1], -function[2])):
        if start >= end:
            scopes.append((start, stop))
            end = stop
    return scopes


def _preceding(text: str, index: int) -> str:
    while index > 0 and text[index - 1] in " \t\n":
        index -= 1
    return text[max(0, index - 2) : index]


def _following(text: str, index: int) -> str:
    while index < len(text) and text[index] in " \t\n":
        index += 1
    return text[index : index + 1]


def _mentions(expression: str, callables: set[str], names: set[str], attributes: set[str]):
    """Whether an expression builds, calls, or names a VideoSender graph."""
    if SENDER_CALL.search(expression):
        return True
    for match in IDENTIFIER.finditer(expression):
        word, before = match.group(), _preceding(expression, match.start())
        attribute = before.endswith(".") or before == "->"
        if _following(expression, match.end()) == "(":
            if word in callables or (not attribute and word in names):
                return True
            continue
        if attribute and word in attributes:
            return True
        if not attribute and before != "::" and word in names:
            return True
    return False


def _target_name(piece: str) -> tuple[str, bool] | None:
    """The last identifier an assignment target binds, and whether it is an attribute."""
    piece = re.sub(r"(?:\[[^\]]*\]\s*)+$", "", piece.strip()).lstrip("*& ")
    if not piece or "(" in piece or "=" in piece:
        return None
    attribute = re.search(r"(?:\.|->)\s*([A-Za-z_]\w*)\s*$", piece)
    if attribute:
        return attribute.group(1), True
    words = IDENTIFIER.findall(piece)
    return (words[-1], False) if words else None


def _bindings(scope: str, language: str):
    """Yield (name, is_attribute, expression, may_alias_a_function) for each binding."""
    depth, depths = 0, []
    nesting = OPEN if language == "python" else "(["
    for char in scope:
        depths.append(depth)
        if char in nesting:
            depth += 1
        elif char in CLOSE and (language == "python" or char != "}"):
            depth = max(0, depth - 1)
    for equals in re.finditer("=", scope):
        index = equals.start()
        if depths[index] > 0:
            continue
        if scope[index - 1 : index] in tuple("=!<>+-*/%&|^:~") or scope[index + 1 : index + 2] == "=":
            continue
        boundaries = "\n;" if language == "python" else ";{}"
        start = max(scope.rfind(boundary, 0, index) for boundary in boundaries) + 1
        targets = scope[start:index]
        if language == "python":
            targets = targets.split(":")[0]
        expression = scope[index + 1 : _statement_end(scope, index + 1, language)]
        for piece in targets.split(","):
            target = _target_name(piece)
            if target:
                yield target[0], target[1], expression, True
    # A graph that adds a sender, or connects one to its own Input, is a sender graph. A parent
    # graph that connects a source to a sender is not, so it does not taint the parent's names.
    for match in MEMBER_BUILD.finditer(scope):
        before = _preceding(scope, match.start())
        inner = scope[match.end() : _balanced_end(scope, match.end() - 1) - 1]
        arguments = _split_arguments(inner)
        if match.group(2) == "connect" and not (arguments and INPUT_NODE.match(arguments[0])):
            continue
        yield match.group(1), before.endswith(".") or before == "->", inner, False
    if language == "python":
        for match in PY_FOR.finditer(scope):
            for piece in match.group(1).strip("()").split(","):
                target = _target_name(piece)
                if target:
                    yield target[0], target[1], match.group(2), False
        for match in PY_IMPORT.finditer(scope):
            for item in match.group(1).split(","):
                imported, _, alias = item.strip().partition(" as ")
                yield (alias or imported).strip(), False, imported.strip(), True
        return
    for match in CPP_DECLARATION.finditer(scope):
        if match.group(1) in NOT_A_TYPE:
            continue
        end = _balanced_end(scope, match.end() - 1)
        if re.match(r"\s*;", scope[end:]):
            yield match.group(2), False, scope[match.end() - 1 : end], False


def video_sender_connects(files: list[tuple[str, str, str]]) -> list[tuple[str, int, list[str]]]:
    """Each connect whose target is a VideoSender graph, as (label, line, arguments).

    `files` holds one example's sources as (label, text, language).
    """
    prepared = []
    for label, raw, language in files:
        text = _blank_strings_and_comments(raw, language)
        functions = _functions(text, language)
        scopes = _outermost(functions)
        module = list(text)
        for start, end in scopes:
            module[start:end] = " " * (end - start)
        module = "".join(module)
        bindings = {-1: list(_bindings(module, language))}
        for start, end in scopes:
            bindings[start] = list(_bindings(text[start:end], language))
        prepared.append((label, text, language, functions, scopes, bindings))

    callables: set[str] = set()
    attributes: set[str] = set()
    names: dict[tuple[int, int], set[str]] = {}

    def visible(file_index: int, position: int) -> set[str]:
        for start, end in prepared[file_index][4]:
            if start <= position < end:
                return names.get((file_index, start), set()) | names.get((file_index, -1), set())
        return names.get((file_index, -1), set())

    changed = True
    while changed:
        changed = False
        for file_index, (_, text, _, functions, _, bindings) in enumerate(prepared):
            for key, scope_bindings in bindings.items():
                bound = names.setdefault((file_index, key), set())
                for name, attribute, expression, may_alias in scope_bindings:
                    in_scope = bound | names.get((file_index, -1), set())
                    reference = expression.strip()
                    if may_alias and name not in callables and (
                        SENDER_REFERENCE.match(reference) or reference in callables
                    ):
                        callables.add(name)
                        changed = True
                    if _mentions(expression, callables, in_scope, attributes):
                        target = attributes if attribute else bound
                        if name not in target:
                            target.add(name)
                            changed = True
            for name, start, end in functions:
                if name not in callables and _mentions(
                    text[start:end], callables, visible(file_index, start), attributes
                ):
                    callables.add(name)
                    changed = True

    connects = []
    for file_index, (label, text, _, _, _, _) in enumerate(prepared):
        for match in CONNECT_CALL.finditer(text):
            open_index = match.end() - 1
            inner = text[open_index + 1 : _balanced_end(text, open_index) - 1]
            arguments = _split_arguments(inner)
            in_scope = visible(file_index, match.start())
            if len(arguments) >= 2 and _mentions(arguments[1], callables, in_scope, attributes):
                connects.append((label, text.count("\n", 0, match.start()) + 1, arguments))
    return connects


def connects_with_options(connects: list[tuple[str, int, list[str]]]):
    return [connect for connect in connects if len(connect[2]) > 2]


def _example_sources(examples: Path = EXAMPLES) -> dict[str, list[tuple[str, str, str]]]:
    """Each example's sources under `src/`, at any depth, keyed by the example's name."""
    sources: dict[str, list[tuple[str, str, str]]] = {}
    for path in sorted(examples.glob("*/*/src/**/*")):
        if path.is_file() and path.suffix in SUFFIXES:
            example = path.relative_to(examples).parts[1]
            entry = (str(path.relative_to(examples.parent)), path.read_text(encoding="utf-8"))
            sources.setdefault(example, []).append((*entry, SUFFIXES[path.suffix]))
    return sources


def _offenders(examples: Path = EXAMPLES) -> list[str]:
    return [
        f"{label}:{line}: connect({', '.join(arguments)})"
        for files in _example_sources(examples).values()
        for label, line, arguments in connects_with_options(video_sender_connects(files))
    ]


def test_every_video_sender_connect_is_plain():
    offenders = _offenders()

    assert not offenders, (
        "connect each VideoSender with a plain connect and no GraphLinkOptions, as "
        "docs/neat-api-cheat-sheet/graph/links.md says:\n" + "\n".join(offenders)
    )


# The VideoSender connects the scan must find, per example and language.
EXPECTED_SENDER_CONNECTS = {
    (example, language)
    for example in (
        "high-density-multi-stream-object-detector",
        "multi-stream-obb-detector",
        "single-stream-object-detector",
        "multi-stream-blazepose3d",
        "multi-stream-object-detector",
        "multi-stream-pose-estimator",
        "multi-stream-tracker",
        "face-recognizer",
        "single-stream-instance-segmenter",
    )
    for language in ("cpp", "python")
} | {("mipi-multi-model", "python")}


def _missing_sender_connects(sources, expected=EXPECTED_SENDER_CONNECTS):
    found = {
        (example, SUFFIXES[Path(label).suffix])
        for example, files in sources.items()
        for label, _, _ in video_sender_connects(files)
    }
    return sorted(expected - found)


def test_the_scan_finds_every_expected_video_sender_connect():
    """If this fails, the contract above is vacuous for the missing pairs."""
    missing = _missing_sender_connects(_example_sources())

    assert not missing, (
        "the scan found no VideoSender connect for these (example, language) pairs. The scan "
        f"missed it, or the example was renamed or removed. Update this list: {missing}"
    )


def test_the_guard_reports_a_pair_the_scan_does_not_find():
    sources = {"demo": [("demo/src/python/main.py", "def f():\n    graph.connect(a, b)\n", "python")]}

    assert _missing_sender_connects(sources, {("demo", "python")}) == [("demo", "python")]


def test_the_scan_reads_headers_and_nested_utils_across_files(tmp_path: Path):
    example = tmp_path / "examples" / "category" / "demo" / "src"
    files = {
        "cpp/utils/insight.h": (
            "inline neat::Graph insight_branch(const Config& c) {\n"
            "  return groups::VideoSender(video_options(c));\n}\n"
        ),
        "cpp/main.cpp": "void run(neat::Graph& g) {\n  g.connect(source, insight_branch(c), link);\n}\n",
        "python/utils/insight.py": (
            "def insight_video(config):\n    return pyneat.groups.video_sender(options(config))\n"
        ),
        "python/main.py": "def run(graph):\n    graph.connect(source, insight_video(config), link)\n",
    }
    for relative, text in files.items():
        (example / relative).parent.mkdir(parents=True, exist_ok=True)
        (example / relative).write_text(text, encoding="utf-8")

    assert _offenders(tmp_path / "examples") == [
        "examples/category/demo/src/cpp/main.cpp:2: connect(source, insight_branch(c), link)",
        "examples/category/demo/src/python/main.py:2: connect(source, insight_video(config), link)",
    ]


CPP_CASES = {
    "direct sender": "void f() { graph.connect(rtsp, groups::VideoSender(o), video_link()); }",
    "pointer call": "void f() { graph->connect(rtsp, groups::VideoSender(o), latest); }",
    "helper function": (
        "neat::Graph make_sender(const Config& c) { return groups::VideoSender(o); }\n"
        "void f() { graph.connect(src, make_sender(cfg), latest); }"
    ),
    "helper that calls a later helper": (
        "void f() { graph.connect(rtsp, insight_branch(1), video_link()); }\n"
        "neat::Graph insight_branch(int i) { neat::Graph g(\"x\"); g.add(sender_graph(i)); return g; }\n"
        "neat::Graph sender_graph(int i) { return groups::VideoSender(o); }"
    ),
    "trailing return type": (
        "auto sender_for(const AppConfig& cfg) -> neat::Graph {\n"
        "  neat::Graph video(\"v\");\n  video.add(groups::VideoSender(o));\n  return video;\n}\n"
        "void f() { graph.connect(encoded, sender_for(cfg), latest); }"
    ),
    "graph built with add": (
        "void f() { neat::Graph video(\"v\"); video.add(groups::VideoSender(o));\n"
        "  graph.connect(src, video, latest); }"
    ),
    "brace initialization": (
        "void f() { const neat::Graph video{groups::VideoSender(o)};\n"
        "  graph.connect(src, video, neat::GraphLinkOptions{}); }"
    ),
    "copy into a declaration": (
        "void f() { neat::Graph video = groups::VideoSender(o);\n"
        "  simaai::neat::Graph sender(video);\n  graph.connect(src, sender, latest); }"
    ),
    "std::move": (
        "void f() { neat::Graph video = groups::VideoSender(o);\n"
        "  graph.connect(src, std::move(video), latest); }"
    ),
    "struct member": (
        "neat::Graph make_video_sender(int c) { return groups::VideoSender(o); }\n"
        "void f(Stream& stream) { stream.video_graph = make_video_sender(1);\n"
        "  stream.source_graph.connect(source, stream.video_graph, realtime_link(stream)); }"
    ),
    "member set in another function": (
        "void a(S& s) { s.video = groups::VideoSender(o); }\n"
        "void b(S& s) { g.connect(src, s.video, latest); }"
    ),
    "lambda": (
        "void f() { auto make_video = [&](int i) { return groups::VideoSender(o); };\n"
        "  graph.connect(source, make_video(1), latest_link()); }"
    ),
    "using alias": (
        "void f() { using Sender = groups::VideoSender;\n"
        "  graph.connect(rtsp, Sender(video_options(c)), video_link()); }"
    ),
}

PY_CASES = {
    "direct sender, several lines": (
        "def f():\n    graph.connect(\n        rtsp,\n"
        "        pyneat.groups.video_sender(o),\n        video_link(),\n    )\n"
    ),
    "keyword options": "def f():\n    graph.connect(src, pyneat.groups.video_sender(o), options=link)\n",
    "variable": "def f():\n    sender = pyneat.groups.video_sender(o)\n    graph.connect(rtsp, sender, link)\n",
    "function returning a tuple": (
        "def build_video_graph(cfg):\n    graph = pyneat.Graph()\n"
        "    graph.connect(pyneat.nodes.input(), pyneat.groups.video_sender(o))\n"
        "    return graph, 9000\n\n\n"
        "def f():\n    video_graph, video_port = build_video_graph(cfg)\n"
        "    graph.connect(split, video_graph, video_link)\n"
    ),
    "annotated assignment": (
        "def make_sender_graph(o):\n    g = pyneat.Graph()\n"
        "    g.add(pyneat.groups.video_sender(o))\n    return g\n\n\n"
        "def f():\n    video_graph: pyneat.Graph = make_sender_graph(o)\n"
        "    graph.connect(branch, video_graph, model_link)\n"
    ),
    "attribute": (
        "def f(stream):\n    stream.video_graph = pyneat.groups.video_sender(o)\n"
        "    source_graph.connect(source, stream.video_graph, realtime_link(stream))\n"
    ),
    "alias": (
        "def f():\n    video = pyneat.groups.video_sender(o)\n    sender = video\n"
        "    graph.connect(source, sender, latest_link())\n"
    ),
    "subscript": (
        "def f():\n    for index in range(2):\n        senders[index] = pyneat.groups.video_sender(o)\n"
        "    for i in range(2):\n        graph.connect(rtsp, senders[i], video_link())\n"
    ),
    "list": (
        "def f():\n    video = pyneat.groups.video_sender(o)\n    videos = [video]\n"
        "    graph.connect(source, videos[0], latest_link())\n"
    ),
    "for loop": (
        "def f():\n    video = pyneat.groups.video_sender(o)\n    for v in (video,):\n"
        "        graph.connect(frames, v, camera_video_link())\n"
    ),
    "lambda": "def f():\n    mk = lambda i: pyneat.groups.video_sender(o)\n    graph.connect(src, mk(1), link)\n",
    "import alias": (
        "from pyneat.groups import video_sender as vs\n\n\n"
        "def f():\n    graph.connect(src, vs(o), link)\n"
    ),
    "starred options": (
        "def f():\n    video_graph = pyneat.groups.video_sender(o)\n"
        "    graph.connect(split, video_graph, *[video_link])\n"
    ),
    "wrapper of a sender": (
        "def f():\n    video = pyneat.groups.video_sender(o)\n"
        "    graph.connect(source, wrap_video(video), latest_link())\n"
    ),
}


@pytest.mark.parametrize("case", sorted(CPP_CASES))
def test_scan_flags_a_cpp_video_sender_connect_with_options(case: str):
    flagged = connects_with_options(video_sender_connects([("main.cpp", CPP_CASES[case], "cpp")]))

    assert len(flagged) == 1, f"{case}: {flagged}"


@pytest.mark.parametrize("case", sorted(PY_CASES))
def test_scan_flags_a_python_video_sender_connect_with_options(case: str):
    flagged = connects_with_options(video_sender_connects([("main.py", PY_CASES[case], "python")]))

    assert len(flagged) == 1, f"{case}: {flagged}"


def test_scan_passes_plain_connects_other_links_literals_and_other_scopes():
    cpp = (
        "// graph.connect(src, groups::VideoSender(o), latest);\n"
        "void a() { neat::Graph video = groups::VideoSender(o);\n"
        "  graph.connect(src, video);\n  graph.connect(decoder, detector, detector_link(c, i));\n"
        "  log(\"graph.connect(src, video_sender(o), latest)\"); }\n"
        "void b() { neat::Graph video = make_detector(); g.connect(s, video, latest); }\n"
        "void c() { neat::Graph video = make_detector(); video <= groups::VideoSender(o);\n"
        "  g.connect(s, video, latest); }\n"
    )
    python = (
        "def a():\n    video = pyneat.groups.video_sender(o)\n    graph.connect(frames, video)\n"
        "    graph.connect(decoder, detector, detector_link(index))\n"
        "    text = \"graph.connect(source, video, latest)\"\n\n\n"
        "def b():\n    video = make_detector()\n    graph.connect(s, video, latest)\n\n\n"
        "def c():\n    graph.connect(rtsp, pyneat.groups.video_sender(o))\n"
        "    parent.connect(decoder, detector_on(graph), detector_link)\n"
    )
    cpp_connects = video_sender_connects([("main.cpp", cpp, "cpp")])
    python_connects = video_sender_connects([("main.py", python, "python")])

    assert [line for _, line, _ in cpp_connects] == [3]
    assert [line for _, line, _ in python_connects] == [3, 14]
    assert not connects_with_options(cpp_connects + python_connects)
