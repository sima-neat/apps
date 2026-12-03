"""Unit tests for the Docker parallel-apps example.

parallel-apps.sh names other examples in its app table. These tests check that
every row resolves to an existing C++ example and its config, in a checkout and
in the installed bundle, so a renamed or removed example fails here instead of
during an image build in the SDK.

They also check the layout the Dockerfile builds, because the apps read their
model and label files by relative path, which nothing else checks before a run.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Iterator

import pytest
import yaml

EXAMPLE_DIR = Path(__file__).resolve().parents[2]
COMMON_DIR = EXAMPLE_DIR / "src" / "common"
APPS_ROOT = EXAMPLE_DIR.parents[2]
SCRIPT = COMMON_DIR / "parallel-apps.sh"
DOCKERFILE = COMMON_DIR / "Dockerfile"

# Directories an example's config sits below the Apps root, which a relative model.path climbs.
# A config in the image needs the same depth to reach the model folder at /apps/models.
CONFIG_DEPTH = 5
ROOT_RELATIVE_MODELS = "../" * CONFIG_DEPTH + "models/"

pytestmark = pytest.mark.unit


def read_app_table() -> dict[str, str]:
    """Return {container name: example path} from the script's APPS heredoc."""
    table = re.search(r"<<'APPS'\n(.*?)\nAPPS\n", SCRIPT.read_text(encoding="utf-8"), re.S)
    assert table, "parallel-apps.sh has no APPS table"
    return dict(line.split() for line in table.group(1).splitlines())


APPS = read_app_table()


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


def entrypoint_config() -> str:
    """The config path the Dockerfile's ENTRYPOINT passes to the binary."""
    entrypoint = re.search(r'^ENTRYPOINT\s+(\[.*\])\s*$', DOCKERFILE.read_text(encoding="utf-8"),
                           re.M)
    assert entrypoint, "the Dockerfile has no ENTRYPOINT in exec form"
    argv = re.findall(r'"([^"]*)"', entrypoint.group(1))
    assert "--config" in argv, f"the ENTRYPOINT passes no --config: {argv}"
    return argv[argv.index("--config") + 1]


def test_entrypoint_config_keeps_an_example_config_depth() -> None:
    # ENTRYPOINT cannot expand a build argument, so the config goes to a fixed path. Give that
    # path another depth and every relative model.path resolves above the image's /apps.
    config = Path(entrypoint_config())
    assert not config.is_absolute(), f"{config} must be relative to the image's WORKDIR"
    assert len(config.parent.parts) == CONFIG_DEPTH, (
        f"{config} is {len(config.parent.parts)} directories deep; an example's config is "
        f"{CONFIG_DEPTH}, so ../../../../../models/ resolves to the image's /apps/models"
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
