"""Write the config an example's run uses, from a packaged config and the values given.

Each call starts from the packaged config, so the result depends only on the arguments.
"""

from __future__ import annotations

import argparse
import re
from typing import Any

import yaml
from bundle import REPO, RUN_CONFIG, Example, UsageError, load_yaml, run_main

PLACEHOLDER = re.compile(r"<[a-z0-9-]+>")
KEY_PART = re.compile(r"([A-Za-z0-9_-]+)((?:\[[0-9]+\])*)")


def parse_key(key: str) -> list[str | int]:
    """`model[1].path` as ["model", 1, "path"]."""
    steps: list[str | int] = []
    for part in key.split("."):
        match = KEY_PART.fullmatch(part)
        if not match:
            raise UsageError(f"'{key}' is not a key such as input.source or model[1].path")
        steps.append(match.group(1))
        steps.extend(int(index) for index in re.findall(r"[0-9]+", match.group(2)))
    return steps


def new_value(key: str, old: Any, text: str) -> Any:
    """`text` as YAML, checked against the type of the packaged value."""
    try:
        value = yaml.safe_load(text)
    except yaml.YAMLError:
        raise UsageError(f"{key}: '{text}' is not a YAML value") from None
    if isinstance(old, dict) or (isinstance(old, list) and old and isinstance(old[0], dict)):
        raise UsageError(f"{key} holds other keys. Set one of them, such as {key}[0].path")
    if isinstance(old, list):
        # One value fills every entry, such as one RTSP URL for all streams.
        values = value if isinstance(value, list) else [value] * len(old)
        if not values or not all(isinstance(item, str) for item in values):
            raise UsageError(f"{key} takes one string, or a list such as [a, b]")
        return values
    if isinstance(old, str):
        if isinstance(value, (list, dict)):
            raise UsageError(f"{key} takes one value, not a list or a mapping")
        # YAML reads an unquoted 1 as a number, and a camera ID can look like one.
        return value if isinstance(value, str) else text
    if isinstance(old, float) and type(value) is int:
        return float(value)
    if old is not None and type(value) is not type(old):
        raise UsageError(f"{key} takes a value like {old!r}, got '{text}'")
    return value


def find_key(config: dict[str, Any], key: str) -> tuple[Any, str | int]:
    """The mapping or list that holds `key`, and the last step of `key` in it."""
    steps = parse_key(key)
    parent: Any = config
    try:
        for step in steps[:-1]:
            parent = parent[step]
        parent[steps[-1]]
    except (KeyError, IndexError, TypeError):
        raise UsageError(
            f"the packaged config has no key {key}. Its keys: {', '.join(leaves(config))}"
        ) from None
    return parent, steps[-1]


def set_key(config: dict[str, Any], key: str, text: str) -> tuple[Any, Any]:
    parent, name = find_key(config, key)
    old = parent[name]
    parent[name] = new_value(key, old, text)
    return old, parent[name]


def add_key(config: dict[str, Any], key: str, text: str) -> Any:
    """Add a key that another input type reads, such as input.usb.format."""
    # Keys under app. belong to one example, so the registry does not list them.
    registry = load_yaml(REPO / "examples" / "config-keys.yaml")
    if key not in registry and not key.startswith("app."):
        raise UsageError(f"examples/config-keys.yaml has no key {key}")
    *sections, name = key.split(".")
    parent: Any = config
    for section in sections:
        parent = parent.setdefault(section, {})
        if not isinstance(parent, dict):
            raise UsageError(f"{key}: {section} of the packaged config holds no keys")
    if name in parent:
        raise UsageError(f"the packaged config has the key {key}. Change it with --set")
    parent[name] = new_value(key, None, text)
    return parent[name]


def split_assignment(option: str, assignment: str) -> tuple[str, str]:
    key, separator, text = assignment.partition("=")
    if not separator:
        raise UsageError(f"{option} takes KEY=VALUE, got '{assignment}'")
    return key, text


def leaves(value: Any, key: str = "") -> dict[str, Any]:
    """Every value of the config by its key. A list of strings is one value."""
    if isinstance(value, dict):
        items = [(f"{key}.{name}" if key else str(name), item) for name, item in value.items()]
    elif isinstance(value, list) and value and isinstance(value[0], dict):
        items = [(f"{key}[{index}]", item) for index, item in enumerate(value)]
    else:
        return {key: value}
    return {name: leaf for child, item in items for name, leaf in leaves(item, child).items()}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("example", help="example folder name, such as multi-stream-tracker")
    parser.add_argument(
        "--from", dest="base", default="config.yaml", help="packaged config (default: config.yaml)"
    )
    parser.add_argument(
        "--set", dest="values", action="append", default=[], metavar="KEY=VALUE", help="repeatable"
    )
    parser.add_argument(
        "--add", action="append", default=[], metavar="KEY=VALUE", help="a new key; repeatable"
    )
    parser.add_argument(
        "--delete", action="append", default=[], metavar="KEY", help="a key or section; repeatable"
    )
    args = parser.parse_args()

    example = Example(args.example)
    shipped = sorted(path.name for path in example.config_dir.glob("config*.yaml"))
    shipped = [name for name in shipped if name != RUN_CONFIG]
    if args.base not in shipped:
        raise UsageError(f"{example.name} ships no {args.base}. It ships: {shipped or 'no config'}")
    # An older run config must not survive a failed call and be run by mistake.
    example.run_config.unlink(missing_ok=True)
    config = load_yaml(example.config_dir / args.base)

    changes = []
    for key in args.delete:
        parent, name = find_key(config, key)
        del parent[name]
        changes.append(f"  {key}: deleted")
    for assignment in args.add:
        key, text = split_assignment("--add", assignment)
        changes.append(f"  {key}: added {add_key(config, key, text)}")
    for assignment in args.values:
        key, text = split_assignment("--set", assignment)
        old, new = set_key(config, key, text)
        changes.append(f"  {key}: {old} -> {new}")

    unset = [f"  {key} = {v}" for key, v in leaves(config).items() if PLACEHOLDER.search(str(v))]
    if unset:
        raise UsageError("set these keys with --set KEY=VALUE:\n" + "\n".join(unset))

    header = f"# Written by configure.py from {args.base}. Edits are lost on its next call.\n"
    text = yaml.safe_dump(config, sort_keys=False, allow_unicode=True)
    example.run_config.write_text(header + text, encoding="utf-8")
    print(f"wrote {example.run_config} from {args.base}")
    print("\n".join(changes) if changes else "  no key changed")
    return 0


if __name__ == "__main__":
    run_main(main)
