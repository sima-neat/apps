"""Repository contract: every skill is discoverable by Claude Code and Codex.

`AGENTS.md` "Skills" says `.claude/skills/` and `.agents/skills/` hold one link per skill
folder and no copies. A skill without its link is never loaded, and a skill whose `name`
differs from its folder loads under a name no file mentions.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

APPS_ROOT = Path(__file__).resolve().parents[2]
SKILL_TREES = ("agents/skills", "skills")
DISCOVERY_DIRS = (".claude/skills", ".agents/skills")

SKILLS = sorted(
    skill.parent.relative_to(APPS_ROOT)
    for tree in SKILL_TREES
    for skill in (APPS_ROOT / tree).glob("*/SKILL.md")
)


def test_skills_were_found() -> None:
    assert SKILLS, f"no SKILL.md under {SKILL_TREES}"


@pytest.mark.parametrize("skill", SKILLS, ids=str)
@pytest.mark.parametrize("discovery", DISCOVERY_DIRS)
def test_skill_has_a_discovery_link(skill: Path, discovery: str) -> None:
    link = APPS_ROOT / discovery / skill.name
    assert link.is_symlink(), f"{discovery}/{skill.name} must be a link to {skill}"
    assert link.readlink() == Path("../..") / skill


@pytest.mark.parametrize("discovery", DISCOVERY_DIRS)
def test_every_discovery_link_names_a_skill(discovery: str) -> None:
    linked = {entry.name for entry in (APPS_ROOT / discovery).iterdir() if entry.is_symlink()}
    assert linked == {skill.name for skill in SKILLS}


@pytest.mark.parametrize("skill", SKILLS, ids=str)
def test_skill_frontmatter_names_its_folder(skill: Path) -> None:
    text = (APPS_ROOT / skill / "SKILL.md").read_text(encoding="utf-8")
    frontmatter = re.match(r"---\n(.*?)\n---\n", text, re.DOTALL)
    assert frontmatter, f"{skill}/SKILL.md must start with YAML frontmatter"
    names = re.findall(r"^name:\s*(\S+)\s*$", frontmatter.group(1), re.MULTILINE)
    assert names == [skill.name]
    assert re.search(r"^description:\s*\S", frontmatter.group(1), re.MULTILINE)


@pytest.mark.parametrize("skill", SKILLS, ids=str)
def test_skill_has_no_openai_yaml(skill: Path) -> None:
    found = sorted(
        path.relative_to(APPS_ROOT)
        for path in (APPS_ROOT / skill).rglob("openai.yaml")
    )
    assert not found, f"{skill} must not carry redundant Codex openai.yaml metadata: {found}"
