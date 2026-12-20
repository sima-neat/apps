"""What this example's tests read from parallel-apps.sh and the Dockerfile.

The unit tests check the app table, the run settings, and the image layout. The e2e test
runs one container with those settings and mounts over that layout. Both read them from
the script and the Dockerfile, so neither keeps a copy that can go stale.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

EXAMPLE_DIR = Path(__file__).resolve().parents[2]
COMMON_DIR = EXAMPLE_DIR / "src" / "common"
APPS_ROOT = EXAMPLE_DIR.parents[2]
SCRIPT = COMMON_DIR / "parallel-apps.sh"
DOCKERFILE = COMMON_DIR / "Dockerfile"

# The folder below the image's working directory that holds the container's model: where
# a relative model.path, climbing from a config at an example's depth, lands.
IMAGE_MODELS = "models"


def run_script(*args: str) -> subprocess.CompletedProcess[str]:
    """Run parallel-apps.sh with `args` and return the result, whatever its exit code."""
    return subprocess.run(
        ["bash", str(SCRIPT), *args], capture_output=True, text=True, check=False
    )


def run_docker(*args: str) -> tuple[int, str, str]:
    """Run a docker command and return its exit code and output. A missing CLI gets the shell's
    exit code and wording. Popen, not run: the harness keeps subprocess.run's output as logs."""
    try:
        with subprocess.Popen(
            ["docker", *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        ) as process:
            stdout, stderr = process.communicate()
    except FileNotFoundError:
        return 127, "", "docker: command not found"
    return process.returncode, stdout, stderr


def _output_of(*args: str) -> str:
    result = run_script(*args)
    if result.returncode != 0:
        raise RuntimeError(f"parallel-apps.sh {' '.join(args)} failed:\n{result.stderr}")
    return result.stdout


def app_table() -> dict[str, str]:
    """{container name: example path}, as `parallel-apps.sh apps` prints it."""
    return dict(line.split() for line in _output_of("apps").splitlines())


def run_args(user: str, *, rootless: bool = False) -> list[str]:
    """The docker run settings `deploy` starts every container with, for `user` as uid:gid,
    as `parallel-apps.sh run-args` prints them: one option or value per line."""
    mode = ["--rootless"] if rootless else []
    return _output_of("run-args", user, *mode).splitlines()


def _dockerfile() -> str:
    return DOCKERFILE.read_text(encoding="utf-8")


def image_workdir() -> str:
    """The image's working directory, where its label files and model folder are."""
    workdir = re.search(r"^WORKDIR\s+(\S+)\s*$", _dockerfile(), re.M)
    if not workdir:
        raise RuntimeError("the Dockerfile sets no WORKDIR")
    return workdir.group(1)


def entrypoint_config() -> str:
    """The config path the Dockerfile's ENTRYPOINT passes to the binary, relative to the
    image's working directory."""
    entrypoint = re.search(r"^ENTRYPOINT\s+(\[.*\])\s*$", _dockerfile(), re.M)
    if not entrypoint:
        raise RuntimeError("the Dockerfile has no ENTRYPOINT in exec form")
    argv = re.findall(r'"([^"]*)"', entrypoint.group(1))
    if "--config" not in argv:
        raise RuntimeError(f"the ENTRYPOINT passes no --config: {argv}")
    return argv[argv.index("--config") + 1]
