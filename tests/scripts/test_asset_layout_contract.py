"""Regression tests for repository-owned Apps asset paths."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest

from tests.utils import pytest_fixtures


APPS_ROOT = Path(__file__).resolve().parents[2]
DATASETS = APPS_ROOT / "assets/datasets"
SCENE_IMAGES = {
    "000000064084.jpg",
    "000000065350.jpg",
    "000000132796.jpg",
    "000000210273.jpg",
    "000000218424.jpg",
    "000000249129.jpg",
    "000000331075.jpg",
    "000000343218.jpg",
    "000000401862.jpg",
    "000000402992.jpg",
    "000000524108.jpg",
    "000000538364.jpg",
    "000000541055.jpg",
    "000000564133.jpg",
    "000000566758.jpg",
    "000000570756.jpg",
}
FACE_IMAGES = {
    "000000172877.jpg",
    "000000199771.jpg",
    "000000203389.jpg",
    "000000240250.jpg",
    "000000242946.jpg",
    "000000281759.jpg",
    "000000363666.jpg",
    "000000389812.jpg",
}
PCB_IMAGES = {
    "pcb_01_missing_hole.jpg",
    "pcb_02_open_circuit.jpg",
    "pcb_03_spur.jpg",
    "pcb_04_spurious_copper.jpg",
    "pcb_05_spurious_copper_rotated.jpg",
}


def _image_names(relative_dir: str) -> set[str]:
    return {path.name for path in (DATASETS / relative_dir).glob("*.jpg")}


def test_image_sets_have_expected_images():
    assert _image_names("scenes") == SCENE_IMAGES
    assert _image_names("faces") == FACE_IMAGES
    assert _image_names("pcb") == PCB_IMAGES


def test_datasets_hold_only_named_sets():
    assert sorted(path.name for path in DATASETS.iterdir()) == [
        "SOURCES.md",
        "faces",
        "goldfish",
        "patchcore",
        "pcb",
        "scenes",
        "speech",
    ]


SOURCES = (DATASETS / "SOURCES.md").read_text(encoding="utf-8")
LICENSE_LINK = re.compile(
    r"\]\(https://(creativecommons\.org/(licenses|publicdomain)|www\.gnu\.org/licenses"
    r"|www\.apache\.org/licenses)/[^)\s]+\)"
)
SOURCE_LINK = re.compile(r"\]\(https://[^)\s]+")


def source_problems(sources: str) -> list[str]:
    """What SOURCES.md leaves out of the credit of each shipped set and file."""
    problems = []
    sections = dict(re.findall(r"^## `([^`]+)/`\n(.*?)(?=^## |\Z)", sources, re.MULTILINE | re.DOTALL))
    for folder in sorted(path.name for path in DATASETS.iterdir() if path.is_dir()):
        section = sections.get(folder, "")
        table = [line for line in section.splitlines() if line.startswith("|")]
        prose = "\n".join(line for line in section.splitlines() if not line.startswith("|"))
        rows = [
            [cell.strip() for cell in re.split(r"(?<!\\)\|", line)[1:-1]] for line in table
        ]
        if folder in ("pcb", "patchcore"):  # One source and license for the whole set.
            if not LICENSE_LINK.search(prose):
                problems.append(f"{folder}/: no license link")
            if folder == "pcb" and not SOURCE_LINK.search(LICENSE_LINK.sub("", prose)):
                problems.append(f"{folder}/: no source link")
            continue
        header = rows[0] if rows else []
        credits = {row[0].strip("`"): dict(zip(header, row)) for row in rows[2:]}
        for path in sorted((DATASETS / folder).iterdir()):
            credit = credits.get(path.name, {})
            for field in ("Title", "Author"):
                if not credit.get(field):
                    problems.append(f"{folder}/{path.name}: no {field.lower()}")
            if not SOURCE_LINK.search(credit.get("Source", "")):
                problems.append(f"{folder}/{path.name}: no source link")
            # A license above the table covers each of its rows.
            if not LICENSE_LINK.search(credit.get("License", prose)):
                problems.append(f"{folder}/{path.name}: no license link")
    return problems


def test_sources_credit_every_shipped_file():
    assert source_problems(SOURCES) == []


@pytest.mark.parametrize(
    "removed, replacement, problem",
    [
        (r"^\| `000000132796\.jpg` .*\n", "", "scenes/000000132796.jpg: no title"),
        (r"Taking the Elephants out for a spin", "", "scenes/000000132796.jpg: no title"),
        (r"Big EUG", "", "scenes/000000132796.jpg: no author"),
        (r"\[Flickr\]\(\S+/5382853203/\)", "Flickr", "scenes/000000132796.jpg: no source link"),
        (r"\[Flickr\]\(\S+/140251613/\)", "", "faces/000000172877.jpg: no source link"),
        (r"\[CC BY 2\.0\]\(\S+\)(?=, scaled)", "CC BY 2.0", "goldfish/goldfish.jpg: no license link"),
        (r"\[CC BY 4\.0\]\(\S+\)", "", "speech/sample.wav: no license link"),
        (r"\[CC BY 2\.0\]\(\S+\)(?= by its author)", "CC BY 2.0", "scenes/000000064084.jpg: no license link"),
        (r"\[AGPL-3\.0\]\(\S+\)", "AGPL-3.0", "pcb/: no license link"),
        (r"\[Apache License 2\.0\]\(\S+\)", "Apache License 2.0", "patchcore/: no license link"),
    ],
)
def test_sources_reject_a_missing_credit(removed, replacement, problem):
    edited, count = re.subn(removed, replacement, SOURCES, flags=re.MULTILINE)

    assert count == 1
    assert problem in source_problems(edited)


def test_direct_pytest_defaults_to_shipped_scenes(monkeypatch):
    monkeypatch.delenv("SIMANEAT_APPS_TEST_MODELS_DIR", raising=False)
    monkeypatch.delenv("SIMANEAT_APPS_TEST_INPUT_DIR", raising=False)

    assert pytest_fixtures.models_dir.__wrapped__() == APPS_ROOT / "models"
    assert pytest_fixtures.test_images_dir.__wrapped__() == DATASETS / "scenes"


def runner_input_dir(value: str | None) -> str:
    """The input folder tests/test.sh hands each suite, given the caller's setting."""
    script = (APPS_ROOT / "tests/test.sh").read_text(encoding="utf-8")
    function = re.search(r"^resolve_test_runtime_env\(\) \{\n.*?^\}\n", script, re.MULTILINE | re.DOTALL)
    env = {"PATH": os.environ["PATH"], "ROOT_DIR": str(APPS_ROOT)}
    if value is not None:
        env["SIMANEAT_APPS_TEST_INPUT_DIR"] = value
    command = f'{function[0]}resolve_test_runtime_env; printf %s "$SIMANEAT_APPS_TEST_INPUT_DIR"'
    return subprocess.run(
        ["bash", "-euc", command], env=env, capture_output=True, text=True, check=True
    ).stdout


def test_runner_leaves_the_image_set_to_each_suite():
    # An exported default would replace the faces the face detector's suites read.
    assert runner_input_dir(None) == ""
    assert runner_input_dir("/data/images") == "/data/images"


def test_obsolete_asset_directories_are_absent():
    for relative_dir in (
        Path("assets", "coco-images"),
        Path("assets", "datasets", "coco"),
        Path("assets", "datasets-test"),
        Path("assets", "images"),
        Path("assets", "portal"),
        Path("assets", "test_images"),
        Path("assets", "test_images_classification"),
    ):
        assert not (APPS_ROOT / relative_dir).exists()
