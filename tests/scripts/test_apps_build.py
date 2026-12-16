"""Tests for agents/skills/apps-build/scripts, with a fake build.sh and neat."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

APPS_ROOT = Path(__file__).resolve().parents[2]
CHECK = "agents/skills/apps-build/scripts/check_dependencies.sh"
BUILD = "agents/skills/apps-build/scripts/build.sh"


def _executable(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"#!/usr/bin/env bash\n{text}\n", encoding="utf-8")
    path.chmod(0o755)


@pytest.mark.parametrize(
    ("ref", "version", "pyneat", "code"),
    [
        ("v0.6.2", "0.6.2", "0.6.2", 0),
        # A wheel spells the "-" of a branch name as "_" or ".".
        ("feat-x", "0.6.0+feat-x.5326276ff765", "0.6.0+feat_x.5326276ff765", 0),
        ("feat-x", "0.6.0+feat-x.5326276ff765", "0.6.0+feat.x.5326276ff765", 0),
        ("feat-x", "0.6.0+feat-x.5326276ff765", "0.6.0+feat_x.000000000000", 1),
        ("feat-x", "0.6.0+feat-x.000000000000", "0.6.0+feat_x.000000000000", 1),
        ("feat-x", "0.6.0+feat-x.5326276ff765", None, 1),
    ],
)
def test_core_check_compares_core_and_pyneat(
    tmp_path: Path, ref: str, version: str, pyneat: str | None, code: int
) -> None:
    (tmp_path / CHECK).parent.mkdir(parents=True)
    shutil.copy(APPS_ROOT / CHECK, tmp_path / CHECK)
    _executable(tmp_path / "build.sh", f"echo {ref}-5326276ff765")
    core = {"version": version, "provenance": {"vulcanRef": ref}}
    status = {
        "environment": {"mode": "modalix-board"},
        "components": {"core": core, "pyneat": {"version": pyneat}},
    }
    _executable(tmp_path / "bin/neat", f"echo '{json.dumps(status)}'")

    result = subprocess.run(
        [str(tmp_path / CHECK), "--branch", "feat-x"],
        env={**os.environ, "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == code, result.stdout + result.stderr
    assert ("sima-cli neat install" in result.stdout) is (code == 1)


def test_build_replaces_an_installed_release_and_keeps_its_models(tmp_path: Path) -> None:
    (tmp_path / BUILD).parent.mkdir(parents=True)
    shutil.copy(APPS_ROOT / BUILD, tmp_path / BUILD)
    _executable(tmp_path / "build.sh", "true")
    binary = "prebuilt-apps/examples/detection/one/src/cpp/pre-built/one"
    _executable(tmp_path / "bin/cmake", f"mkdir -p $(dirname {binary}) && touch {binary}")
    bundle = tmp_path / "prebuilt-apps"
    for name in ("deps/neat-apps.json", "examples/old/README.md", "models/m.tar.gz"):
        (bundle / name).parent.mkdir(parents=True)
        (bundle / name).touch()

    result = subprocess.run(
        [str(tmp_path / BUILD)],
        env={**os.environ, "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    files = {str(path.relative_to(bundle)) for path in bundle.rglob("*") if path.is_file()}
    assert files == {binary.removeprefix("prebuilt-apps/"), "models/m.tar.gz"}
