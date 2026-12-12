"""Read an example's config.yaml by dotted key, such as `input.rtsp.tcp`, and lists of mappings,
such as one `model` entry per stream."""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, TypeVar

import yaml

T = TypeVar("T")

# A value the user still has to set, such as `<model-path>`, also inside a longer value such as
# `rtsp://<rtsp-source-ip>:<port>/<stream-name>`. Mirrors kPlaceholderPattern in
# support/cpp/sima_examples/config.h.
PLACEHOLDER = re.compile(r"<[a-z0-9-]+>")


def _flatten(mapping: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    values: dict[str, Any] = {}
    for key, value in mapping.items():
        path = f"{prefix}{key}"
        if isinstance(value, dict):
            values.update(_flatten(value, f"{path}."))
        else:
            values[path] = value
    return values


def _unset_values(value: Any, key: str = "") -> list[tuple[str, str]]:
    """Each string value that holds a placeholder, with its key, such as `input.source[0]`, in
    file order."""
    if isinstance(value, dict):
        return [
            found
            for child, item in value.items()
            for found in _unset_values(item, f"{key}.{child}" if key else str(child))
        ]
    if isinstance(value, list):
        return [
            found
            for index, item in enumerate(value)
            for found in _unset_values(item, f"{key}[{index}]")
        ]
    if isinstance(value, str) and PLACEHOLDER.search(value):
        return [(key, value)]
    return []


def _shown(value: Any) -> str:
    """A value as the errors of `mapping_list` show it, the same as C++: null, a list, or 'text'."""
    if value is None:
        return "null"
    if isinstance(value, list):
        return "a list"
    if isinstance(value, bool):
        return f"'{str(value).lower()}'"
    return f"'{value}'"


def lookup(key: str, value: str, table: Mapping[str, T]) -> T:
    """`table[value]`; a value the table lacks raises with `key`, the value, and the choices.

    Use it for a value `main` derives from the config; `Config.choice` reads the key itself.
    """
    if value not in table:
        raise ValueError(f"{key}: unknown value '{value}' (expected {', '.join(sorted(table))})")
    return table[value]


class Config:
    """The values of one config file. Every key the example reads must be present, and a value
    it reads that is still a placeholder, such as `<model-path>`, raises.

    An entry of `mapping_list` is a Config too: its getters take a field, such as `path`, and
    its errors name the entry, such as `model[1].path`.

    Mirrors `sima_examples::Config` in support/cpp/sima_examples/config.h.
    """

    def __init__(
        self,
        path: Path,
        values: dict[str, Any],
        prefix: str = "",
        unset: list[tuple[str, str]] | None = None,
    ) -> None:
        self.path = path
        self._values = values
        self._prefix = prefix
        self._unset = unset or []

    @classmethod
    def load(cls, path: Path) -> Config:
        with path.open(encoding="utf-8") as handle:
            raw = yaml.safe_load(handle) or {}
        if not isinstance(raw, dict):
            raise TypeError(f"{path} must hold a mapping")
        return cls(path, _flatten(raw), unset=_unset_values(raw))

    def _check_set(self, key: str) -> None:
        """Raise when the value at `key`, or an item of its list, is still a placeholder. The error
        lists those first, then every other placeholder in the file, so one edit fixes them all.
        A field of a `mapping_list` entry, such as `model[1].path`, counts only when it is read."""
        item_key = re.compile(rf"{re.escape(key)}\[[0-9]+\]")
        read = [item for item in self._unset if item[0] == key or item_key.fullmatch(item[0])]
        if read:
            rest = [item for item in self._unset if item not in read]
            # A block scalar's newlines would break the one-line-per-value list.
            shown = [(name, value.replace("\n", "\\n")) for name, value in read + rest]
            lines = "".join(f"  {name} = {value}\n" for name, value in shown)
            raise ValueError(
                f"{self.path.name} has unset values:\n{lines}Set them in {self.path}."
            )

    def _value(self, key: str, kind: type, kind_name: str) -> Any:
        key = self._prefix + key
        # First, as in C++, so the two agree on any key that names placeholders.
        self._check_set(key)
        if key not in self._values:
            raise ValueError(f"{self.path} is missing {key}")
        value = self._values[key]
        # YAML reads `true` as a bool, and bool is a subclass of int.
        if not isinstance(value, kind) or (
            kind is not bool and isinstance(value, bool)
        ):
            # The value in quotes, as the C++ Config reports a string or a number.
            raise ValueError(f"{key} must be {kind_name}, got '{value}'")
        return value

    def string(self, key: str) -> str:
        return self._value(key, str, "a string")

    def integer(self, key: str) -> int:
        return self._value(key, int, "an integer")

    def number(self, key: str) -> float:
        return float(self._value(key, (int, float), "a number"))

    def boolean(self, key: str) -> bool:
        return self._value(key, bool, "true or false")

    def choice(self, key: str, table: Mapping[str, T]) -> T:
        """The `table` entry the string at `key` names, such as a codec name's Neat enum."""
        return lookup(self._prefix + key, self.string(key), table)

    def string_list(self, key: str) -> list[str]:
        """A list of strings; a single string reads as a list of one."""
        values = self._value(key, (list, str), "a list of strings")
        if isinstance(values, str):
            return [values]
        if not values or not all(isinstance(value, str) for value in values):
            raise ValueError(f"{self._prefix + key} must be a non-empty list of strings")
        return values

    def mapping_list(self, key: str) -> list[Config]:
        """A non-empty list of mappings, one Config per entry, such as `model[1]`."""
        key = self._prefix + key
        self._check_set(key)
        if key not in self._values:
            if any(name.startswith(f"{key}.") for name in self._values):
                raise ValueError(f"{key} must be a list of mappings, got a mapping")
            raise ValueError(f"{self.path} is missing {key}")
        values = self._values[key]
        if not isinstance(values, list):
            raise ValueError(f"{key} must be a list of mappings, got {_shown(values)}")
        if not values:
            raise ValueError(f"{key} must be a non-empty list of mappings")
        entries = []
        for index, value in enumerate(values):
            entry = f"{key}[{index}]."
            if not isinstance(value, dict):
                raise ValueError(f"{key}[{index}] must be a mapping, got {_shown(value)}")
            entries.append(Config(self.path, _flatten(value, entry), entry, self._unset))
        return entries
