#!/usr/bin/env python3
"""Validate that every example README.md conforms to the required contract.

Scans examples/*/*/README.md files and verifies metadata, portal summaries and
previews, configuration guidance, and supported install and run commands.

Exit code 0 on success, 1 if any README is missing or malformed.
"""

import re
import sys
from pathlib import Path

VALID_CATEGORIES = {
    "anomaly-detection",
    "classification",
    "object-detection",
    "tracking",
    "segmentation",
    "anomaly-detection",
    "pose-estimation",
    "depth-estimation",
    "face-detection",
    "feature-extraction",
    "genai",
    "speech-recognition",
    "multi-model",
    "throughput",
    "docker",
}

VALID_DIFFICULTIES = {"Beginner", "Intermediate", "Advanced"}

VALID_LANGUAGES = {"C++", "Python"}

VALID_STATUSES = {"stable", "experimental"}

REQUIRED_METADATA_FIELDS = {
    "Category",
    "Difficulty",
    "Tags",
    "Languages",
    "Status",
    "Binary Name",
    "Model",
}
MODEL_REFERENCE_RE = re.compile(
    r"^(?P<label>[^\[]+?)(?:\s*\[(?P<url>https?://[^\]]+)\])?$"
)

REQUIRED_SECTION_ORDER = (
    "Metadata",
    "Concept",
    "Preview",
    "Prerequisites",
    "Install Apps",
    "Prepare the Model",
    "Configure",
    "Run",
    "Expected Result",
)
# Prepare the Input and Performance are optional. When present, Prepare the Input goes
# between the model and Configure, and Performance goes after Expected Result.
CONFIGURE_INDEX = REQUIRED_SECTION_ORDER.index("Configure")
SECTION_ORDER = (
    *REQUIRED_SECTION_ORDER[:CONFIGURE_INDEX],
    "Prepare the Input",
    *REQUIRED_SECTION_ORDER[CONFIGURE_INDEX:],
    "Performance",
)

# Docker examples install the Apps bundle in the Neat SDK, pack its examples
# into images, and run them in containers on the DevKit through a script
# instead of an example binary.
DOCKER_CATEGORY = "docker"
DOCKER_RUN_SCRIPT = "src/common/parallel-apps.sh"

INSTALL_COMMAND = "sima-cli neat install apps"
STANDALONE_INSTALL_SCRIPT = "scripts/get-example.sh"
SOURCE_ONLY_COMMANDS = (
    "git clone ",
    "build.sh",
    "cmake ",
    "ctest ",
    "./build/",
    "tests/test.sh",
)
SUMMARY_MAX_CHARS = 200
SUMMARY_FILLER_PREFIXES = (
    "this example",
    "this application",
    "this app",
    "the example",
)
MARKDOWN_IN_SUMMARY_RE = re.compile(r"[`*_\[\]<>]|!\[")
PREVIEW_IMAGE_RE = re.compile(
    r"^[ \t]{0,3}!\[[^\]]*\]\(([^)]+)\)[ \t]*$", re.MULTILINE
)
HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
HTML_TAG_RE = re.compile(r"</?[A-Za-z][A-Za-z0-9-]*(?:\s[^>]*)?/?>")
FENCE_START_RE = re.compile(r"^[ \t]{0,3}(?P<fence>`{3,}|~{3,})[ \t]*(?P<info>\S*)")
PREVIEW_IMAGE_SUFFIXES = {".jpeg", ".jpg", ".png", ".webp"}
FLOWGRAPH_TITLE_RE = re.compile(r"^\s*How does an? \w+ move through")
FLOWGRAPH_ARROW_RE = re.compile(r"->|─>|→|▼")
# A block in one of these languages, or in none, is plain text, so its arrows draw a graph.
# A code block, such as Python with a return annotation, has arrows that draw nothing.
PLAIN_TEXT_INFOS = {"", "text", "txt", "plain", "plaintext"}
INDENTED_CODE_RE = re.compile(r"^(?: {4}|\t)")
LIST_ITEM_RE = re.compile(r"^ {0,3}(?:[-*+]|\d+[.)])(?:[ \t]|$)")


def parse_metadata_table(content: str) -> dict[str, str] | None:
    """Extract field->value pairs from the Metadata markdown table."""
    metadata = {}
    in_table = False
    for line in content.splitlines():
        stripped = line.strip()
        if stripped.startswith("## Metadata"):
            in_table = True
            continue
        if in_table:
            if stripped.startswith("## "):
                break
            match = re.match(r"\|\s*(.+?)\s*\|\s*(.+?)\s*\|", stripped)
            if match:
                key, value = match.group(1).strip(), match.group(2).strip()
                if key in ("---", "Field"):
                    continue
                metadata[key] = value
    return metadata if metadata else None


def parse_sections(content: str) -> tuple[dict[str, str], list[str]]:
    """Return H2 section bodies and their document order."""
    sections: dict[str, list[str]] = {}
    order: list[str] = []
    current: str | None = None
    for line in content.splitlines():
        match = re.match(r"^##\s+(.+)$", line)
        if match:
            current = match.group(1).strip()
            if current not in sections:
                sections[current] = []
                order.append(current)
            continue
        if current is not None:
            sections[current].append(line)
    return {name: "\n".join(lines).strip() for name, lines in sections.items()}, order


def first_paragraph(section: str) -> str:
    """Return the first nonempty paragraph with whitespace normalized."""
    paragraph: list[str] = []
    for line in section.splitlines():
        stripped = line.strip()
        if not stripped:
            if paragraph:
                break
            continue
        paragraph.append(stripped)
    return " ".join(" ".join(paragraph).split())


def split_fenced_code(section: str) -> tuple[str, list[str]]:
    """Split a section into its rendered Markdown and the contents of its fenced blocks."""
    visible, blocks = split_fenced_code_with_info(section)
    return visible, [block for _, block in blocks]


def split_fenced_code_with_info(section: str) -> tuple[str, list[tuple[str, str]]]:
    """Split a section into its rendered Markdown and its fenced blocks, each with the
    language its info string names, lowercased, or "" when it names none."""
    visible: list[str] = []
    blocks: list[tuple[str, str]] = []
    block: list[str] = []
    info = ""
    fence_char: str | None = None
    fence_length = 0
    for line in section.splitlines():
        if fence_char is not None:
            closing = re.match(
                rf"^[ \t]{{0,3}}{re.escape(fence_char)}{{{fence_length},}}[ \t]*$",
                line,
            )
            if closing:
                blocks.append((info, "\n".join(block)))
                block = []
                fence_char = None
                fence_length = 0
            else:
                block.append(line)
            continue

        opening = FENCE_START_RE.match(line)
        if opening:
            fence = opening.group("fence")
            fence_char = fence[0]
            fence_length = len(fence)
            info = opening.group("info").lower()
            continue
        visible.append(line)
    if fence_char is not None:
        blocks.append((info, "\n".join(block)))
    return "\n".join(visible), blocks


def indented_code_blocks(visible: str) -> list[str]:
    """The indented code blocks of rendered Markdown: lines indented four spaces or a tab
    after a blank line, outside a list item, whose continuation lines are indented too."""
    blocks: list[str] = []
    block: list[str] = []
    previous_blank = True
    in_list = False
    for line in visible.splitlines():
        blank = not line.strip()
        if block:
            if blank or INDENTED_CODE_RE.match(line):
                block.append(line)
                previous_blank = blank
                continue
            blocks.append("\n".join(block).strip("\n"))
            block = []
        if not blank and INDENTED_CODE_RE.match(line) and previous_blank and not in_list:
            block.append(line)
        elif LIST_ITEM_RE.match(line):
            in_list = True
        elif not blank and not line[0].isspace():
            # A line at the margin ends the list; one indented under an item continues it.
            in_list = False
        previous_blank = blank
    if block:
        blocks.append("\n".join(block).strip("\n"))
    return blocks


def strip_fenced_code(section: str) -> str:
    """Remove fenced code blocks before checking rendered Markdown content."""
    return split_fenced_code(section)[0]


def is_text_flowgraph(block: str, info: str = "") -> bool:
    """Whether a code block draws a graph: the flowgraph skill's title, or arrows in a block
    of plain text."""
    if FLOWGRAPH_TITLE_RE.match(block):
        return True
    return info in PLAIN_TEXT_INFOS and bool(FLOWGRAPH_ARROW_RE.search(block))


def validate_portal_content(
    *,
    sections: dict[str, str],
    metadata: dict[str, str],
    readme_path: Path,
) -> list[str]:
    """Validate the summary and preview consumed by the portal."""
    errors: list[str] = []
    summary = first_paragraph(sections.get("Concept", ""))
    if not summary:
        errors.append("Concept must start with a portal summary")
    else:
        if len(summary) > SUMMARY_MAX_CHARS:
            errors.append(
                f"Concept summary must be at most {SUMMARY_MAX_CHARS} characters "
                f"after whitespace is normalized; found {len(summary)}"
            )
        if summary.lower().startswith(SUMMARY_FILLER_PREFIXES):
            errors.append(
                "Concept summary must start with what the application does, "
                "not filler such as 'This example'"
            )
        if MARKDOWN_IN_SUMMARY_RE.search(summary):
            errors.append("Concept summary must be plain text without Markdown")
        sentence_count = len(re.findall(r"[.!?](?:\s|$)", summary))
        if sentence_count not in (1, 2):
            errors.append("Concept summary must contain one or two sentences")
        binary = metadata.get("Binary Name", "").strip().lower()
        if binary and binary in summary.lower():
            errors.append("Concept summary must not include the executable name")

    preview = HTML_COMMENT_RE.sub("", sections.get("Preview", ""))
    preview = strip_fenced_code(preview)
    if HTML_TAG_RE.search(preview):
        errors.append("Preview must not contain raw HTML")
        return errors
    match = PREVIEW_IMAGE_RE.search(preview)
    if not match:
        errors.append("Preview must contain a Markdown image")
        return errors

    parts = readme_path.parts
    try:
        examples_idx = list(parts).index("examples")
        category = parts[examples_idx + 1]
        example = parts[examples_idx + 2]
    except (ValueError, IndexError):
        return errors

    repo_root = readme_path.parents[3]
    errors.extend(
        validate_topology_image(
            concept=sections.get("Concept", ""),
            readme_path=readme_path,
            asset_dir=repo_root / "portal" / "assets" / "examples" / category / example,
        )
    )
    image_path = (readme_path.parent / match.group(1)).resolve()
    expected_dir = (
        repo_root / "portal" / "assets" / "examples" / category / example
    ).resolve()
    if (
        image_path.parent != expected_dir
        or image_path.stem != "image"
        or image_path.suffix.lower() not in PREVIEW_IMAGE_SUFFIXES
    ):
        errors.append(
            "Preview image must use "
            f"portal/assets/examples/{category}/{example}/image.*"
        )
    elif not image_path.is_file():
        errors.append(f"Preview image does not exist: {match.group(1)}")

    return errors


def validate_topology_image(*, concept: str, readme_path: Path, asset_dir: Path) -> list[str]:
    """Require the topology image and spec for every example, and no text flowgraph beside it.

    The spec, topology.json (and any topology-<mode>.json variants for alternate input modes),
    is the source of the graph topology. agents/skills/apps-draw-topology-image writes it, and
    scripts/render_topology.py draws the matching SVG from it.
    """
    prefix = f"portal/assets/examples/{asset_dir.parent.name}/{asset_dir.name}"
    errors = []
    visible, blocks = split_fenced_code_with_info(concept)
    indented = [("", block) for block in indented_code_blocks(HTML_COMMENT_RE.sub("", visible))]
    if any(is_text_flowgraph(block, info) for info, block in blocks + indented):
        errors.append(
            "Concept shows the graph topology as its image, not as a text flowgraph: "
            "move the graph to topology.json with agents/skills/apps-draw-topology-image"
        )
    visible = HTML_COMMENT_RE.sub("", visible)
    images = [
        (readme_path.parent / raw.strip().strip("<>")).resolve()
        for raw in PREVIEW_IMAGE_RE.findall(visible)
    ]
    stems = {"topology"}
    if asset_dir.is_dir():
        stems.update(p.stem for p in asset_dir.glob("topology-*.json"))
        stems.update(p.stem for p in asset_dir.glob("topology-*.svg"))
    for stem in sorted(stems, key=lambda s: (s != "topology", s)):
        expected = f"{prefix}/{stem}.svg"
        spec = asset_dir / f"{stem}.json"
        svg = (asset_dir / f"{stem}.svg").resolve()
        if svg not in images:
            errors.append(f"Concept must show the graph topology image: ![...]({expected})")
        if not svg.is_file():
            errors.append(f"Topology image does not exist: {expected}")
        if not spec.is_file():
            errors.append(
                f"Topology spec does not exist: {prefix}/{stem}.json; "
                "draw it with agents/skills/apps-draw-topology-image"
            )
    return errors


# An Insight catalog asset by its saved file name:
# catalog/<source_id>/<source_id>_<profile>_<fps>fps_<codec>.<ext>.
CATALOG_ASSET_RE = re.compile(
    r"`catalog/(?P<source>[a-z0-9_]+)/(?P=source)_[a-z0-9]+_\d+fps_(?:h264|hevc|mjpeg)\.(?:mp4|avi)`"
)
STREAM_FPS_RE = re.compile(r"\b\d+ FPS\b")
NO_CATALOG_VIDEO_RE = re.compile(
    r"\bno catalog video (?:fits|is confirmed)\b|\bcatalog has no\b", re.IGNORECASE
)
RTSP_SOURCE_RE = re.compile(r"^\s*(?:source:\s*|-\s*)['\"]?(?:rtsp://|<rtsp-url)", re.MULTILINE)
DATASET_SOURCE_RE = re.compile(r"^\s*source:\s*(assets/datasets/[A-Za-z0-9_./-]+)", re.MULTILINE)


def validate_input_guidance(*, sections: dict[str, str], readme_path: Path) -> list[str]:
    """Check that the README names the input its config reads, as CONTRIBUTING.md asks."""
    config_path = readme_path.parent / "src" / "common" / "config.yaml"
    if not config_path.is_file():
        return []
    config = config_path.read_text(encoding="utf-8")
    errors = []
    if RTSP_SOURCE_RE.search(config):
        prepare = strip_fenced_code(sections.get("Prepare the Input", ""))
        names_video = CATALOG_ASSET_RE.search(prepare) and STREAM_FPS_RE.search(prepare)
        if not names_video and not NO_CATALOG_VIDEO_RE.search(prepare):
            errors.append(
                "Prepare the Input must name the Insight catalog asset the example was made for, "
                "such as `catalog/sj_highway/sj_highway_1080p30_30fps_h264.mp4`, and the FPS to "
                "stream it at, or say 'No catalog video fits' and what video to use, or "
                "'No catalog video is confirmed' and what the video needs"
            )
    content = readme_path.read_text(encoding="utf-8")
    for match in DATASET_SOURCE_RE.finditer(config):
        folder = match.group(1).rstrip("/")
        if folder not in content:
            errors.append(f"README must name the image folder its config reads: {folder}")
    return errors


def required_section_order(category: str) -> tuple[str, ...]:
    """Return the required sections, in order, for an example category."""
    return REQUIRED_SECTION_ORDER


def validate_docker_workflow(
    *, sections: dict[str, str], category: str, example: str
) -> list[str]:
    """Validate the install-and-script workflow of a Docker example."""
    errors: list[str] = []
    install = sections.get("Install Apps", "")
    run = sections.get("Run", "")

    if INSTALL_COMMAND not in {line.strip() for line in install.splitlines()}:
        errors.append(f"Install Apps must use '{INSTALL_COMMAND}'")
    if "cd prebuilt-apps" not in install:
        errors.append("Bundle installation must enter the prebuilt-apps directory")
    expected_app_dir = f"APP_DIR=examples/{category}/{example}"
    if expected_app_dir not in install:
        errors.append(f"Bundle installation must define '{expected_app_dir}'")
    for command in SOURCE_ONLY_COMMANDS:
        if command in install or command in run:
            errors.append(
                f"Source-only command '{command.strip()}' must not appear in "
                "Install Apps or Run"
            )
    script_paths = (
        f"${{APP_DIR}}/{DOCKER_RUN_SCRIPT}",
        f"$APP_DIR/{DOCKER_RUN_SCRIPT}",
    )
    if not any(path in run for path in script_paths):
        errors.append(f"Run must use '{script_paths[0]}'")
    return errors


def validate_install_workflow(
    *,
    sections: dict[str, str],
    metadata: dict[str, str],
    readme_path: Path,
) -> list[str]:
    """Validate either the complete bundle or single-example workflow."""
    errors: list[str] = []
    install = sections.get("Install Apps", "")
    run = sections.get("Run", "")

    parts = readme_path.parts
    try:
        examples_idx = list(parts).index("examples")
        category = parts[examples_idx + 1]
        example = parts[examples_idx + 2]
    except (ValueError, IndexError):
        return errors

    if metadata.get("Category") == DOCKER_CATEGORY:
        return validate_docker_workflow(
            sections=sections, category=category, example=example
        )

    install_lines = {line.strip() for line in install.splitlines()}
    uses_bundle = INSTALL_COMMAND in install_lines
    uses_standalone = (
        STANDALONE_INSTALL_SCRIPT in install
        and f"bash -s -- {example}" in install
    )
    if not uses_bundle and not uses_standalone:
        errors.append(
            f"Install Apps must use '{INSTALL_COMMAND}' or fetch this example "
            f"with '{STANDALONE_INSTALL_SCRIPT}'"
        )
    if uses_bundle and "cd prebuilt-apps" not in install:
        errors.append("Bundle installation must enter the prebuilt-apps directory")
    if uses_standalone and f"cd {example}" not in install:
        errors.append(f"Standalone installation must enter the {example} directory")
    # get-example.sh lays the example out as in prebuilt-apps/, so both define APP_DIR
    # and run the same commands.
    expected_app_dir = f"APP_DIR=examples/{category}/{example}"
    if (uses_bundle or uses_standalone) and expected_app_dir not in install:
        errors.append(
            f"{'Bundle' if uses_bundle else 'Standalone'} installation must define "
            f"'{expected_app_dir}'"
        )

    for command in SOURCE_ONLY_COMMANDS:
        if command in install or command in run:
            errors.append(
                f"Source-only command '{command.strip()}' must not appear in "
                "Install Apps or Run"
            )

    languages = {
        item.strip()
        for item in metadata.get("Languages", "").split(",")
        if item.strip()
    }
    if "C++" in languages:
        binary = metadata.get("Binary Name", "").strip()
        expected_paths = (
            f"${{APP_DIR}}/src/cpp/pre-built/{binary}",
            f"$APP_DIR/src/cpp/pre-built/{binary}",
        )
        if binary and not any(path in run for path in expected_paths):
            errors.append("Run must reference the packaged C++ binary through APP_DIR")
    if "Python" in languages:
        expected_python_paths = ("${APP_DIR}/src/python/", "$APP_DIR/src/python/")
        if not any(path in run for path in expected_python_paths):
            errors.append(
                f"Run must reference a packaged Python entrypoint through "
                f"'{expected_python_paths[0]}'"
            )

    repeated_path = f"examples/{category}/{example}"
    run_without_assignment = "\n".join(
        line for line in run.splitlines() if line.strip() != expected_app_dir
    )
    if repeated_path in run_without_assignment:
        errors.append("Run must reuse APP_DIR instead of repeating the example path")

    return errors


def validate_readme(readme_path: Path) -> list[str]:
    """Validate a single README.md. Returns list of error strings."""
    errors = []
    content = readme_path.read_text(encoding="utf-8")

    # Check required sections
    sections, section_order = parse_sections(content)
    metadata = parse_metadata_table(content)
    required_order = required_section_order((metadata or {}).get("Category", ""))
    for section in required_order:
        if section not in sections:
            errors.append(f"Missing required section: ## {section}")

    present_ordered_sections = [
        section for section in section_order if section in SECTION_ORDER
    ]
    expected_order = [section for section in SECTION_ORDER if section in sections]
    if present_ordered_sections != expected_order:
        errors.append(
            "Required sections are out of order. Expected: "
            + ", ".join(SECTION_ORDER)
        )

    if "Get The Apps Repo" in sections:
        errors.append("Obsolete section: ## Get The Apps Repo")

    # Validate metadata
    if metadata is None:
        errors.append("Metadata table not found or empty")
        return errors

    for field in REQUIRED_METADATA_FIELDS:
        if field not in metadata:
            errors.append(f"Missing required metadata field: {field}")

    category = metadata.get("Category", "")
    if category and category not in VALID_CATEGORIES:
        errors.append(
            f"Invalid Category '{category}'. "
            f"Must be one of: {', '.join(sorted(VALID_CATEGORIES))}"
        )

    difficulty = metadata.get("Difficulty", "")
    if difficulty and difficulty not in VALID_DIFFICULTIES:
        errors.append(
            f"Invalid Difficulty '{difficulty}'. "
            f"Must be one of: {', '.join(sorted(VALID_DIFFICULTIES))}"
        )

    languages = [
        item.strip()
        for item in metadata.get("Languages", "").split(",")
        if item.strip()
    ]
    invalid_languages = [
        language for language in languages if language not in VALID_LANGUAGES
    ]
    if invalid_languages:
        errors.append(
            f"Invalid Languages '{metadata.get('Languages', '')}'. "
            f"Must contain only: {', '.join(sorted(VALID_LANGUAGES))}"
        )

    status = metadata.get("Status", "")
    if status and status not in VALID_STATUSES:
        errors.append(
            f"Invalid Status '{status}'. "
            f"Must be one of: {', '.join(sorted(VALID_STATUSES))}"
        )

    model = metadata.get("Model", "").strip()
    if model and not MODEL_REFERENCE_RE.fullmatch(model):
        errors.append(
            "Invalid Model metadata. Use either '<model_label>' or "
            "'<model_label> [https://host/path/model_mpk.tar.gz]'"
        )

    errors.extend(
        validate_install_workflow(
            sections=sections,
            metadata=metadata,
            readme_path=readme_path,
        )
    )
    errors.extend(
        validate_portal_content(
            sections=sections,
            metadata=metadata,
            readme_path=readme_path,
        )
    )
    errors.extend(validate_input_guidance(sections=sections, readme_path=readme_path))

    # Verify the example directory matches its category
    parts = readme_path.parts
    # Expected path: .../examples/<category>/<name>/README.md
    try:
        examples_idx = list(parts).index("examples")
        dir_category = parts[examples_idx + 1]
        if category and dir_category != category:
            errors.append(
                f"Directory category '{dir_category}' does not match "
                f"metadata Category '{category}'"
            )
    except (ValueError, IndexError):
        pass

    return errors


def progress_bar(current: int, total: int, width: int = 20) -> str:
    pct = current * 100 // total
    filled = pct // 5
    bar = "#" * filled + " " * (width - filled)
    return f"[{bar}] {pct:3d}%  ({current}/{total})"


def main() -> int:
    # Find the examples directory relative to this script or cwd
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent
    examples_dir = repo_root / "examples"

    if not examples_dir.is_dir():
        print(f"ERROR: examples directory not found at {examples_dir}", file=sys.stderr)
        return 1

    # Find all example directories (examples/<category>/<name>/)
    example_dirs = sorted(
        d for d in examples_dir.glob("*/*") if d.is_dir() and not d.name.startswith(".")
    )

    if not example_dirs:
        print("ERROR: No example directories found", file=sys.stderr)
        return 1

    total = len(example_dirs)
    all_errors: list[tuple[str, str]] = []

    for i, example_dir in enumerate(example_dirs, 1):
        readme = example_dir / "README.md"
        rel_path = readme.relative_to(repo_root)
        print(f"\r  [validate-readmes] {progress_bar(i, total)}", end="", flush=True)

        if not readme.exists():
            all_errors.append((str(rel_path), "README.md is missing"))
            continue

        errors = validate_readme(readme)
        for error in errors:
            all_errors.append((str(rel_path), error))
    print()

    if all_errors:
        print()
        for path, error in all_errors:
            print(f"  FAIL  {path}: {error}")
        print()
        print(f"  RESULT: FAILED ({len(all_errors)} errors in {total} READMEs)")
        return 1

    print(f"  RESULT: PASSED ({total} READMEs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
