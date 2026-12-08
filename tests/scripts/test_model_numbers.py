"""The builder skill's model-numbers script prints the registry's numbers and fails loudly.

`data/model_numbers.json` holds a trimmed copy of the real `sima-cli models list --json` entry
and registry responses for yolo26n w8a8, so the test needs no network.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import urllib.error
import urllib.parse
from pathlib import Path

import pytest

APPS_ROOT = Path(__file__).resolve().parents[2]
SAVED = json.loads((Path(__file__).parent / "data/model_numbers.json").read_text("utf-8"))
SCRIPT = APPS_ROOT / "skills/sima-application-builder/scripts/model_numbers.py"
SPEC = importlib.util.spec_from_file_location("model_numbers", SCRIPT)
model_numbers = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(model_numbers)


def run(monkeypatch, *args):
    monkeypatch.setattr(model_numbers, "list_models", lambda branch: SAVED["models"])
    monkeypatch.setattr(sys, "argv", ["model_numbers.py", "--model", "yolo26n", *args])
    return model_numbers.main()


def saved_registry(self, path, params=None):
    return SAVED["registry"].get(path + ("?" + urllib.parse.urlencode(params) if params else ""))


def test_prints_the_numbers_of_a_model(monkeypatch, capsys) -> None:
    monkeypatch.setattr(model_numbers.Registry, "get", saved_registry)
    assert run(monkeypatch) == 0
    out = capsys.readouterr().out
    for number in ("1250.7 per s", "3.01 ms", "13.1 W SoM", "coco_map 0.380", "AGPL-3.0-only"):
        assert number in out
    assert "workload: coco-2017-val" in out


def test_json_gives_the_measured_route(monkeypatch, capsys) -> None:
    monkeypatch.setattr(model_numbers.Registry, "get", saved_registry)
    assert run(monkeypatch, "--json") == 0
    (row,) = json.loads(capsys.readouterr().out)
    assert row["box_decode"]["decode_type"] == "yolo26"
    assert row["preprocess"]["pad_value"] == 114


def test_a_registry_failure_exits_with_status_2(monkeypatch) -> None:
    def urlopen(*args, **kwargs):
        raise urllib.error.URLError("no network")

    monkeypatch.setattr(model_numbers.urllib.request, "urlopen", urlopen)
    with pytest.raises(SystemExit) as stop:
        run(monkeypatch)
    assert stop.value.code == 2
