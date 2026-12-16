"""Repository contract: the customer skills keep the structure an agent navigates by.

`agents/rules.md` "Skills and Core API pages" says an agent opens `SKILL.md` first and a
reference only when `SKILL.md` sends it there. A reference that no table names is never
opened, a broken link sends the agent nowhere, and a link that leaves the skill's folder
breaks once sima-cli installs the skill alone.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

APPS_ROOT = Path(__file__).resolve().parents[2]
SKILLS = APPS_ROOT / "skills"
BUILDER = SKILLS / "sima-application-builder"
OPTIMIZER = SKILLS / "sima-application-optimizer"
CORE_API = BUILDER / "references" / "core-api"
STRUCTURED_SKILLS = (BUILDER, OPTIMIZER)
# Markdown files a skill names that are not references: the plan and the entry file.
OTHER_MARKDOWN_NAMES = {"neat-plan.md", "SKILL.md", "README.md"}
PAGE_SECTIONS = [
    "What it is",
    "When to use it",
    "Minimal example",
    "Options",
    "Language differences",
    "Pitfalls",
    "Used in",
    "Source",
]
CONTENTS_LIST_OVER_LINES = 100
SKILL_MD_MAX_LINES = 500

MARKDOWN = sorted(SKILLS.rglob("*.md"))
STRUCTURED_MARKDOWN = [
    path for path in MARKDOWN if any(skill in path.parents for skill in STRUCTURED_SKILLS)
]
PAGES = sorted(CORE_API.rglob("*.md"))
FENCED_BLOCK = re.compile(r"^( *)```.*?^\1```[^\n]*$", re.DOTALL | re.MULTILINE)


def relative(path: Path) -> str:
    return str(path.relative_to(SKILLS))


def without_code(text: str) -> str:
    return re.sub(r"`[^`\n]*`", "", FENCED_BLOCK.sub("", text))


def slug(heading: str) -> str:
    return re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-")


def anchors(text: str) -> set[str]:
    """Return the anchors GitHub gives the headings of a markdown file."""
    seen: dict[str, int] = {}
    result = set()
    for heading in re.findall(r"^#{1,6} +(.+?) *$", FENCED_BLOCK.sub("", text), re.MULTILINE):
        name = slug(re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", heading))
        count = seen.get(name, 0)
        seen[name] = count + 1
        result.add(name if count == 0 else f"{name}-{count}")
    return result


def local_links(path: Path) -> list[tuple[Path, str, str]]:
    """Return (target file, anchor, link as written) for each local link of a file."""
    found = []
    for written in re.findall(r"\[[^\]]*\]\(([^)\s]+)\)", without_code(path.read_text("utf-8"))):
        if re.match(r"[a-z]+:", written):
            continue
        target, _, anchor = written.partition("#")
        found.append(((path.parent / target).resolve() if target else path, anchor, written))
    return found


def test_customer_skills_were_found() -> None:
    assert len(MARKDOWN) > len(PAGES) > 0


def test_skills_hold_no_symlink() -> None:
    links = [relative(path) for path in SKILLS.rglob("*") if path.is_symlink()]
    assert not links, f"sima-cli copies skill folders, so they hold real files: {links}"


@pytest.mark.parametrize("path", MARKDOWN, ids=relative)
def test_every_link_resolves_inside_its_skill(path: Path) -> None:
    skill = SKILLS / path.relative_to(SKILLS).parts[0]
    problems = []
    for target, anchor, written in local_links(path):
        if not target.exists():
            problems.append(f"{written}: no such file")
        elif skill not in target.parents:
            problems.append(f"{written}: leaves {skill.name}")
        elif anchor and target.suffix == ".md" and anchor not in anchors(target.read_text("utf-8")):
            problems.append(f"{written}: no such heading")
    assert not problems, f"{relative(path)}: {problems}"


@pytest.mark.parametrize("path", STRUCTURED_MARKDOWN, ids=relative)
def test_long_file_opens_with_a_contents_list(path: Path) -> None:
    lines = path.read_text("utf-8").splitlines()
    if len(lines) <= CONTENTS_LIST_OVER_LINES:
        return
    contents = [line for line in lines if line == "**Contents**" or line.startswith("Contents: ")]
    assert contents, f"{relative(path)}: {len(lines)} lines and no contents list"


@pytest.mark.parametrize("skill", STRUCTURED_SKILLS, ids=lambda skill: skill.name)
def test_skill_md_stays_short(skill: Path) -> None:
    lines = (skill / "SKILL.md").read_text("utf-8").splitlines()
    assert len(lines) < SKILL_MD_MAX_LINES, f"{skill.name}/SKILL.md has {len(lines)} lines"


@pytest.mark.parametrize(
    "path",
    [path for path in STRUCTURED_MARKDOWN if "references" in path.parts],
    ids=relative,
)
def test_reference_links_another_reference_at_one_heading(path: Path) -> None:
    skill = SKILLS / path.relative_to(SKILLS).parts[0]
    is_page = CORE_API in path.parents
    problems = []
    for target, anchor, written in local_links(path):
        if target in (path, skill / "SKILL.md") or CORE_API in target.parents:
            continue
        if is_page or not anchor:
            problems.append(written)
    assert not problems, (
        f"{relative(path)}: a Core API page links only pages, and a reference links another "
        f"reference at one heading: {problems}"
    )


@pytest.mark.parametrize(
    "path",
    [path for path in STRUCTURED_MARKDOWN if CORE_API not in path.parents],
    ids=relative,
)
def test_reference_named_in_prose_exists_with_its_heading(path: Path) -> None:
    """A skill names another skill's reference in prose, because no link may leave its folder.

    Core API pages are left out: they name Core's own files as their sources.
    """
    references = {
        str(found.relative_to(skill / "references")): found
        for skill in STRUCTURED_SKILLS
        for found in (skill / "references").rglob("*.md")
    }
    text = " ".join(FENCED_BLOCK.sub("", path.read_text("utf-8")).split())
    problems = []
    named = r"`((?:core-api/[a-z-]+/)?[a-z-]+\.md)`"
    for name in set(re.findall(named, text)) - OTHER_MARKDOWN_NAMES:
        if name not in references:
            problems.append(f"{name}: no such reference")
    quoted = named + r"[^`\"]{0,60}?(?:\(|under )\"([^\"]+)\""
    for name, heading in re.findall(quoted, text):
        if name in references and slug(heading) not in anchors(references[name].read_text("utf-8")):
            problems.append(f"{name}: no heading {heading!r}")
    assert not problems, f"{relative(path)}: {problems}"


def test_builder_skill_md_names_every_file() -> None:
    text = (BUILDER / "SKILL.md").read_text("utf-8")
    table = text[text.index("## Open this file when") :]
    named = {
        written.partition("#")[0]
        for written in re.findall(r"^\| \[[^\]]*\]\(([^)\s]+)\)", table, re.MULTILINE)
    }
    files = {
        str(path.relative_to(BUILDER))
        for folder, pattern in (("references", "*.md"), ("scripts", "*.py"))
        for path in (BUILDER / folder).rglob(pattern)
    }
    assert named == files


def test_optimizer_skill_md_links_every_reference() -> None:
    linked = {target for target, _, _ in local_links(OPTIMIZER / "SKILL.md")}
    references = set((OPTIMIZER / "references").rglob("*.md"))
    assert references <= linked


@pytest.mark.parametrize("page", PAGES, ids=relative)
def test_core_api_page_keeps_its_sections(page: Path) -> None:
    text = page.read_text("utf-8")
    lines = text.splitlines()
    assert "installed headers and Python binding decide" in lines[2], relative(page)
    assert lines[4].startswith("Contents: "), relative(page)
    # SKILL.md prints a page's Pitfalls from "## Pitfalls" to "## Used in".
    assert re.findall(r"^## (.+)$", FENCED_BLOCK.sub("", text), re.MULTILINE) == PAGE_SECTIONS
