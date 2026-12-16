"""Tests for agents/skills/apps-build/scripts, with a fake build.sh, cmake, and neat."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

APPS_ROOT = Path(__file__).resolve().parents[2]
CHECK = "agents/skills/apps-build/scripts/check_dependencies.sh"
STAGE = "agents/skills/apps-build/scripts/stage_bundle.sh"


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


@pytest.mark.parametrize("cmake_code", [0, 1])
def test_stage_replaces_the_bundle_only_after_a_good_install(
    tmp_path: Path, cmake_code: int
) -> None:
    (tmp_path / STAGE).parent.mkdir(parents=True)
    shutil.copy(APPS_ROOT / STAGE, tmp_path / STAGE)
    binary = "examples/detection/one/src/cpp/pre-built/one"
    _executable(
        tmp_path / "bin/cmake",
        f'prefix="${{@: -1}}"; mkdir -p "$(dirname "$prefix/{binary}")"; touch "$prefix/{binary}"\n'
        f"exit {cmake_code}",
    )
    kept = {"models/m.tar.gz", "sandbox/run/one/run.log"}
    for name in (
        "build/cmake_install.cmake",
        "prebuilt-apps/deps/neat-apps.json",
        "staged-apps/examples/old/README.md",
        *(f"staged-apps/{name}" for name in kept),
    ):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).touch()

    result = subprocess.run(
        [str(tmp_path / STAGE)],
        env={**os.environ, "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == cmake_code, result.stdout + result.stderr
    bundle = tmp_path / "staged-apps"
    files = {str(path.relative_to(bundle)) for path in bundle.rglob("*") if path.is_file()}
    assert files == kept | {"examples/old/README.md" if cmake_code else binary}
    assert (tmp_path / "prebuilt-apps/deps/neat-apps.json").is_file()
