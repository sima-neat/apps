"""Find an example in the bundle apps-build staged, and read the config its run uses."""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

try:
    import yaml
except ModuleNotFoundError:
    raise SystemExit(
        f"ERROR: {sys.executable} has no PyYAML. Run this script with ~/pyneat/bin/python3, after "
        "you installed the example's src/python/requirements.txt into it."
    ) from None

REPO = Path(__file__).resolve().parents[4]
BUNDLE = REPO / "prebuilt-apps"
# configure.py writes it next to the packaged config, because a relative model.path starts at
# the config file. The packaged config stays as it shipped.
RUN_CONFIG = "config.run.yaml"


class UsageError(Exception):
    """A missing prerequisite or a wrong argument. The message says what to do."""


class Example:
    def __init__(self, name: str) -> None:
        if not (BUNDLE / "examples").is_dir():
            raise UsageError(f"{BUNDLE} holds no bundle. Run apps-build's scripts/build.sh first.")
        found = sorted(path for path in (BUNDLE / "examples").glob(f"*/{name}") if path.is_dir())
        if len(found) != 1:
            names = sorted(path.name for path in (BUNDLE / "examples").glob("*/*") if path.is_dir())
            raise UsageError(f"no example '{name}' in the bundle. It holds: {', '.join(names)}")
        self.name = name
        self.dir = found[0]
        self.key = str(self.dir.relative_to(BUNDLE / "examples"))
        self.config_dir = self.dir / "src" / "common"
        self.run_config = self.config_dir / RUN_CONFIG
        self.state_dir = BUNDLE / "sandbox" / "run" / name

    def load_run_config(self) -> dict[str, Any]:
        if not self.run_config.is_file():
            raise UsageError(f"{self.run_config} is missing. Run configure.py {self.name} first.")
        return load_yaml(self.run_config)


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        values = yaml.safe_load(handle)
    if not isinstance(values, dict):
        raise UsageError(f"{path} must hold a mapping")
    return values


def model_paths(example: Example, config: dict[str, Any]) -> list[Path]:
    """Each model package the config names, as an absolute path."""
    model = config.get("model")
    entries = model if isinstance(model, list) else [model]
    paths = [entry["path"] for entry in entries if isinstance(entry, dict) and "path" in entry]
    if not paths:
        raise UsageError(
            f"{example.run_config} names no model.path. Prepare the model as the README says."
        )
    return [(example.config_dir / path).resolve() for path in paths]


def sources(config: dict[str, Any]) -> list[str]:
    """The entries of input.source. Empty for a camera example without that key."""
    source = (config.get("input") or {}).get("source") or []
    return source if isinstance(source, list) else [source]


def reads_images(config: dict[str, Any]) -> bool:
    found = sources(config)
    return len(found) == 1 and "://" not in found[0] and (BUNDLE / found[0]).is_dir()


def run_main(main: Callable[[], int]) -> None:
    try:
        raise SystemExit(main())
    except UsageError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None
