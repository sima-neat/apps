"""Behavior of scripts/ci/build_container_images.sh.

A fake docker records what it is asked to build and writes the image file it is asked
for. The runtime archive is a small bundle with the example's script and Dockerfile from
the checkout and an empty binary per row of its app table.
"""

from __future__ import annotations

import os
import shlex
import subprocess
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "scripts/ci/build_container_images.sh"
EXAMPLE_COMMON = Path("examples/docker/parallel-apps/src/common")

# Records its working directory and arguments, then writes the file --output asks for.
FAKE_DOCKER = """\
#!/usr/bin/env bash
printf '%s\\n' "$PWD" >> "${TEST_CALLS}"
printf ' %q' "$@" >> "${TEST_CALLS}"
printf '\\n' >> "${TEST_CALLS}"
for arg in "$@"; do
  case "${arg}" in type=docker,dest=*) echo image > "${arg#type=docker,dest=}" ;; esac
done
"""


def app_table() -> dict[str, str]:
    output = subprocess.check_output(
        ["bash", str(ROOT / EXAMPLE_COMMON / "parallel-apps.sh"), "apps"], text=True
    )
    return dict(line.split() for line in output.splitlines())


def write_bundle(path: Path, table: dict[str, str], *, without_binary: str | None = None) -> Path:
    bundle = path / "prebuilt-apps"
    for name in ("parallel-apps.sh", "Dockerfile"):
        target = bundle / EXAMPLE_COMMON / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT / EXAMPLE_COMMON / name).read_bytes())
    (bundle / "support/labels").mkdir(parents=True)
    (bundle / "support/labels/coco80.txt").write_text("person\n")
    for container, example in table.items():
        if container == without_binary:
            continue
        binary = bundle / "examples" / example / "src/cpp/pre-built" / Path(example).name
        binary.parent.mkdir(parents=True)
        binary.write_bytes(b"\x7fELF")
    archive = path / "neat-apps-test-1234567.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(bundle, arcname="prebuilt-apps")
    return archive


@pytest.fixture
def fake_docker(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    docker = bin_dir / "docker"
    docker.write_text(FAKE_DOCKER)
    docker.chmod(0o755)
    calls = tmp_path / "docker-calls.txt"
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("TEST_CALLS", str(calls))
    monkeypatch.setenv("GITHUB_SHA", "0123456789abcdef")
    return calls


def run_build(archive: Path, output: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(BUILD), str(archive), str(output)], capture_output=True, text=True
    )


def _options(args: list[str]) -> dict[str, list[str]]:
    """Every option of a docker call with its values, in order."""
    options: dict[str, list[str]] = {}
    for option, value in zip(args, args[1:]):
        if option.startswith("--"):
            options.setdefault(option, []).append(value)
    return options


def test_builds_one_labelled_image_file_per_container_from_the_bundle(tmp_path, fake_docker):
    table = app_table()
    archive = write_bundle(tmp_path / "bundle", table)
    output = tmp_path / "images"

    result = run_build(archive, output)

    assert result.returncode == 0, result.stderr
    assert sorted(p.name for p in output.iterdir()) == sorted(f"{name}.tar" for name in table)
    lines = fake_docker.read_text().splitlines()
    built = set()
    for cwd, call in zip(lines[::2], lines[1::2]):
        args = shlex.split(call)
        # From the bundle root, as a customer runs parallel-apps.sh build from prebuilt-apps/.
        assert Path(cwd).name == "prebuilt-apps" and args[-1] == "."
        assert args[:4] == ["buildx", "build", "--platform", "linux/arm64"]
        options = _options(args)
        assert options["--file"] == [str(EXAMPLE_COMMON / "Dockerfile")]
        build_args = dict(value.split("=", 1) for value in options["--build-arg"])
        name = build_args["CONTAINER"]
        example = table[name]
        assert build_args["EXAMPLE"] == example
        assert build_args["BINARY"] == f"examples/{example}/src/cpp/pre-built/{Path(example).name}"
        assert options["--label"] == ["neat-apps-test"]
        assert options["--tag"] == [f"neat-apps-test/{name}:0123456"]
        assert options["--output"] == [f"type=docker,dest={output}/{name}.tar"]
        built.add(name)
    assert built == set(table)


def test_a_bundle_without_a_containers_binary_fails_naming_it(tmp_path, fake_docker):
    table = app_table()
    missing = sorted(table)[0]
    archive = write_bundle(tmp_path / "bundle", table, without_binary=missing)

    result = run_build(archive, tmp_path / "images")

    assert result.returncode == 1
    assert f"pre-built/{Path(table[missing]).name}, which {missing} runs" in result.stderr


def test_a_missing_archive_or_argument_is_an_error(tmp_path, fake_docker):
    result = run_build(tmp_path / "none.tar.gz", tmp_path / "images")
    assert result.returncode == 1 and "runtime archive not found" in result.stderr

    result = subprocess.run(["bash", str(BUILD), str(tmp_path)], capture_output=True, text=True)
    assert result.returncode == 1 and "Usage" in result.stderr
    assert not fake_docker.exists()
