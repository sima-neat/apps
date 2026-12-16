"""Unit tests for the Docker parallel-apps example.

parallel-apps.sh names other examples in its app table. These tests check that
every row resolves to an existing C++ example and its config, in a checkout and
in the installed bundle, so a renamed or removed example fails here instead of
during an image build in the SDK.

They also check the layout the Dockerfile builds, because the apps read their
model and label files by relative path, which nothing else checks before a run,
and the run settings `deploy` starts every container with, which the README
documents and the e2e test runs one container with.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any, Iterator

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from parallel_apps import (
    APPS_ROOT,
    DOCKERFILE,
    IMAGE_MODELS,
    app_table,
    entrypoint_config,
    image_workdir,
    run_args,
    run_docker,
    run_script,
)

# Directories an example's config sits below the Apps root, which a relative model.path climbs.
# A config in the image needs the same depth to reach the model folder at /apps/models.
CONFIG_DEPTH = 5
ROOT_RELATIVE_MODELS = "../" * CONFIG_DEPTH + IMAGE_MODELS + "/"

# What the README's Container Settings section says every container runs with.
DEVICES = {
    "/dev/mla",
    "/dev/cvu",
    "/dev/dma_heap/linux,cma",
    "/dev/dma_heap/simaai,dms",
    "/dev/allegroDecodeIP",
    "/dev/allegroIP",
}
READ_ONLY_PATHS = {"/usr", "/bin", "/lib", "/etc/ld.so.cache", "/etc/alternatives"}

pytestmark = pytest.mark.unit


APPS = app_table()


def test_app_table_lists_six_distinct_examples() -> None:
    assert len(APPS) == 6
    assert len(set(APPS.values())) == 6


@pytest.mark.parametrize("name", sorted(APPS))
def test_app_is_an_existing_cpp_example(name: str) -> None:
    example = APPS_ROOT / "examples" / APPS[name]
    cpp = example / "src" / "cpp"
    assert cpp.is_dir(), f"{APPS[name]} has no C++ implementation"
    assert (example / "src" / "common" / "config.yaml").is_file()

    # parallel-apps.sh looks for an executable named after the example's
    # directory. A checkout declares it in CMake; the installed bundle drops the
    # CMake file and ships the executable under src/cpp/pre-built.
    cmake = cpp / "CMakeLists.txt"
    if cmake.is_file():
        module = re.search(r'sima_neat_apps_module\(\s*"([^"]+)"', cmake.read_text(encoding="utf-8"))
        assert module and module.group(1) == example.name
    else:
        assert (cpp / "pre-built" / example.name).is_file(), f"{APPS[name]} has no pre-built binary"


def test_dockerfile_exists() -> None:
    assert DOCKERFILE.is_file()


def config_of(name: str) -> dict[str, Any]:
    path = APPS_ROOT / "examples" / APPS[name] / "src" / "common" / "config.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def path_settings(node: Any, dotted: str = "") -> Iterator[tuple[str, str]]:
    """Every string setting whose dotted key ends in `path`, in mappings and in lists of them."""
    if isinstance(node, dict):
        for key, value in node.items():
            yield from path_settings(value, f"{dotted}.{key}" if dotted else key)
    elif isinstance(node, list):
        for index, value in enumerate(node):
            yield from path_settings(value, f"{dotted}[{index}]")
    elif isinstance(node, str) and dotted.split(".")[-1].endswith("path"):
        yield dotted, node


def label_settings(config: dict[str, Any]) -> list[str]:
    """Every label file a config names. `model` is one stage's mapping or a list of stages."""
    model = config.get("model")
    stages = model if isinstance(model, list) else [model]
    return [s["labels"] for s in stages if isinstance(s, dict) and s.get("labels")]


def test_entrypoint_config_keeps_an_example_config_depth() -> None:
    # ENTRYPOINT cannot expand a build argument, so the config goes to a fixed path. Give that
    # path another depth and every relative model.path resolves above the image's /apps.
    config = Path(entrypoint_config())
    assert not config.is_absolute(), f"{config} must be relative to the image's WORKDIR"
    assert len(config.parent.parts) == CONFIG_DEPTH, (
        f"{config} is {len(config.parent.parts)} directories deep; an example's config is "
        f"{CONFIG_DEPTH}, so {ROOT_RELATIVE_MODELS} resolves to the image's "
        f"{image_workdir()}/{IMAGE_MODELS}"
    )


@pytest.mark.parametrize("name", sorted(APPS))
def test_relative_model_paths_start_at_the_apps_root(name: str) -> None:
    for key, value in path_settings(config_of(name)):
        if value.startswith(".."):
            assert value.startswith(ROOT_RELATIVE_MODELS), (
                f"{APPS[name]} {key} is {value}; a path that climbs out of src/common must "
                f"start with {ROOT_RELATIVE_MODELS} so it lands in the image's /apps/models"
            )


def test_dockerfile_copies_the_shared_label_files() -> None:
    # A converted config names a shared label set as support/labels/<file>, read from the
    # working directory. Without this copy the app starts and then fails to read its labels.
    assert (APPS_ROOT / "support" / "labels").is_dir()
    assert re.search(r"^COPY\s+support/labels/\s", DOCKERFILE.read_text(encoding="utf-8"), re.M), \
        "the Dockerfile does not copy support/labels/"


@pytest.mark.parametrize("name", sorted(APPS))
def test_label_file_is_in_the_image(name: str) -> None:
    for labels in label_settings(config_of(name)):
        assert (APPS_ROOT / labels).is_file(), \
            f"{APPS[name]} names the label file {labels}, which is missing"
        # The Dockerfile copies support/labels/ and the example's own src/common/. A label file
        # anywhere else is not in the image.
        shipped = ("support/labels/", f"examples/{APPS[name]}/src/common/")
        assert labels.startswith(shipped), (
            f"{APPS[name]} names the label file {labels}; the image holds only "
            f"{' and '.join(shipped)}"
        )


def run_args_by_option(user: str, *, rootless: bool = False) -> dict[str, list[str]]:
    """The settings `run-args` prints for a container run as `user`, grouped by option."""
    lines = run_args(user, rootless=rootless)
    # Every setting is an option and its value on the next line, so a caller can read the
    # output into an array and pass it to docker run as it is.
    assert len(lines) % 2 == 0 and all(option.startswith("--") for option in lines[::2]), lines
    settings: dict[str, list[str]] = {}
    for option, value in zip(lines[::2], lines[1::2]):
        settings.setdefault(option, []).append(value)
    return settings


def test_run_args_prints_the_documented_container_settings() -> None:
    settings = run_args_by_option("1000:1000")

    assert settings["--network"] == ["host"]
    assert settings["--tmpfs"] == ["/tmp:mode=1777"]
    assert settings["--user"] == ["1000:1000"]
    assert settings["--stop-signal"] == ["SIGINT"]
    assert set(settings["--device"]) == DEVICES
    assert set(settings["--mount"]) == {
        f"type=bind,src={path},dst={path},readonly" for path in READ_ONLY_PATHS
    }
    # The name, --detach and any extra mount are the caller's: deploy adds its own, and the
    # e2e test runs attached with the model folder and its config mounted.
    assert set(settings) == {
        "--network", "--tmpfs", "--user", "--stop-signal", "--device", "--mount"
    }


def test_rootless_keeps_the_user_and_adds_sysfs_and_the_device_group() -> None:
    expected = run_args_by_option("1000:1000")
    expected["--mount"].insert(0, "type=bind,src=/sys,dst=/sys,readonly")
    expected["--group-add"] = ["0"]
    assert run_args_by_option("1000:1000", rootless=True) == expected


@pytest.mark.parametrize("arguments", [[], ["sima"], ["1000"], ["1000:1000", "1001:1001"]])
def test_run_args_takes_exactly_one_uid_gid_pair(arguments: list[str]) -> None:
    result = run_script("run-args", *arguments)

    assert result.returncode == 2
    assert "usage:" in result.stderr and "run-args <uid>:<gid>" in result.stderr
    assert result.stdout == ""


def test_docker_without_the_cli_reports_a_failed_command(monkeypatch, tmp_path) -> None:
    # A DevKit without Docker: the e2e skips with the message, and fails under --strict.
    monkeypatch.setenv("PATH", str(tmp_path))

    assert run_docker("info") == (127, "", "docker: command not found")
