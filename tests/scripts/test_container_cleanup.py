"""Tests for the DevKit container cleanup that runs before the runtime install.

The Docker e2e removes its own container and image. This step is for what a cancelled or
killed run left: a container still holding the accelerator fails every suite after it.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
STEP_NAME = "Remove containers and images left by interrupted runs"
LABEL = "neat-apps-test"

# Answers docker info as TEST_DOCKER_INFO says, lists two containers and one image under
# the label, twice for the image as two tags of one image list, and records every call.
FAKE_DOCKER = """\
#!/usr/bin/env bash
printf '%s\\n' "$*" >> "${TEST_CALLS}"
case "$1" in
  info) exit "${TEST_DOCKER_INFO}" ;;
  ps) [[ "$*" == *"--filter label=neat-apps-test"* ]] && printf 'c1\\nc2\\n' ;;
  images) [[ "$*" == *"--filter label=neat-apps-test"* ]] && printf 'i1\\ni1\\n' ;;
esac
exit 0
"""


def shard_steps():
    workflow = yaml.load(
        (ROOT / ".github/workflows/vulcan-ci.yml").read_text(), Loader=yaml.BaseLoader
    )
    return workflow["jobs"]["test-runtime-shard"]["steps"]


def run_step(
    tmp_path, monkeypatch, *, docker_info: int
) -> tuple[subprocess.CompletedProcess, list[str]]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "docker").write_text(FAKE_DOCKER)
    (bin_dir / "docker").chmod(0o755)
    calls = tmp_path / "calls.txt"
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("TEST_CALLS", str(calls))
    monkeypatch.setenv("TEST_DOCKER_INFO", str(docker_info))
    step = next(step for step in shard_steps() if step.get("name") == STEP_NAME)
    proc = subprocess.run(["bash", "-e", "-c", step["run"]], capture_output=True, text=True)
    return proc, calls.read_text().splitlines() if calls.exists() else []


def test_container_cleanup_runs_before_the_core_install():
    names = [step.get("name") for step in shard_steps()]

    assert names.index(STEP_NAME) < names.index("Install Apps Core for runtime tests")


def test_cleanup_removes_what_carries_the_label_and_nothing_else(tmp_path, monkeypatch):
    proc, calls = run_step(tmp_path, monkeypatch, docker_info=0)

    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert "::warning::" not in proc.stdout
    assert "rm --force c1 c2" in calls
    assert "rmi --force i1" in calls
    assert all(call.startswith(("info", "ps ", "images ", "rm ", "rmi ")) for call in calls)


def test_cleanup_is_quiet_on_a_devkit_without_docker(tmp_path, monkeypatch):
    proc, calls = run_step(tmp_path, monkeypatch, docker_info=1)

    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert "Docker is not usable" in proc.stdout
    assert calls == ["info"]


@pytest.mark.parametrize(
    ("path", "pattern"),
    [
        ("examples/docker/parallel-apps/tests/python/test_e2e.py", r'^TEST_LABEL = "([^"]+)"$'),
        ("scripts/ci/build_container_images.sh", r'^TEST_LABEL="([^"]+)"$'),
    ],
)
def test_the_e2e_and_the_image_build_label_what_the_cleanup_removes(path, pattern):
    """The e2e labels its containers, the build labels its images, and the step filters by
    one label. A rename in one place would leave the others' leftovers on the DevKit."""
    found = re.search(pattern, (ROOT / path).read_text(), re.M)
    assert found and found.group(1) == LABEL, f"{path} does not label with {LABEL}"
