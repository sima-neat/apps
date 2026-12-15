"""The builder skill's model-numbers script prints the registry's numbers and fails loudly.

`data/model_numbers.json` holds trimmed copies of the real `sima-cli models list --json` entries
and registry responses for yolo26n w8a8 and qwen3_4b_dflash w4a16, so the tests need no network.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import subprocess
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


def run(monkeypatch, *args, models=None, registry=None):
    """Run the script on the saved data and return its exit status."""
    responses = SAVED["registry"] if registry is None else registry

    def get(self, path, params=None):
        return responses.get(path + ("?" + urllib.parse.urlencode(params) if params else ""))

    monkeypatch.setattr(model_numbers.Registry, "get", get)
    listed = SAVED["models"] if models is None else models
    monkeypatch.setattr(model_numbers, "list_models", lambda branch: listed)
    monkeypatch.setattr(sys, "argv", ["model_numbers.py", *args])
    return status()


def status():
    try:
        return model_numbers.main()
    except SystemExit as stop:
        return stop.code


def test_prints_the_numbers_of_a_model(monkeypatch, capsys) -> None:
    assert run(monkeypatch, "--model", "yolo26n") == 0
    out = capsys.readouterr().out
    for number in ("1250.7", "3.01", "13.1", "0.380", "AGPL-3.0-only"):
        assert number in out
    assert "coco-2017-val 000000365098.jpg in a 1280x720 RGB frame" in out


def test_json_gives_the_measured_route(monkeypatch, capsys) -> None:
    assert run(monkeypatch, "--model", "yolo26n", "--json") == 0
    (row,) = json.loads(capsys.readouterr().out)
    assert row["box_decode"]["decode_type"] == "yolo26"
    assert row["preprocess"]["pad_value"] == 114


def test_an_llm_gets_its_time_to_first_token(monkeypatch, capsys) -> None:
    # Its benchmark measured the listed build and the base model, a superset, so it has numbers.
    assert run(monkeypatch, "--model", "qwen3_4b_dflash", "--json") == 0
    (row,) = json.loads(capsys.readouterr().out)
    assert row["part"] == "dataset_gsm8k"
    assert row["ttft_ms"] == pytest.approx(132.224, abs=0.001)
    assert row["decode_tps"] == pytest.approx(44.236, abs=0.001)


def test_numbers_are_withheld_only_when_a_listed_build_was_not_measured(
    monkeypatch, capsys
) -> None:
    models = copy.deepcopy(SAVED["models"])
    llm = next(e for e in models if e["metadata"]["model_id"] == "qwen3_4b_dflash")
    llm["benchmark_component_run_ids"].append("a-build-the-benchmark-did-not-measure")
    assert run(monkeypatch, "--model", "qwen3_4b_dflash", "--json", models=models) == 0
    (row,) = json.loads(capsys.readouterr().out)
    assert row["accuracy"] == model_numbers.WITHHELD
    assert row.get("ttft_ms") is None and row.get("per_s") is None


def failing_registry(monkeypatch):
    def urlopen(*args, **kwargs):
        raise urllib.error.URLError("no network")

    monkeypatch.setattr(model_numbers.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(model_numbers, "list_models", lambda branch: SAVED["models"])
    monkeypatch.setattr(sys, "argv", ["model_numbers.py", "--model", "yolo26n"])


def unknown_model(monkeypatch):
    monkeypatch.setattr(model_numbers, "list_models", lambda branch: SAVED["models"])
    monkeypatch.setattr(sys, "argv", ["model_numbers.py", "--model", "no_such_model"])


def old_sima_cli(monkeypatch):
    entries = copy.deepcopy(SAVED["models"])
    for entry in entries:
        entry.pop("downloadable")
    listing = subprocess.CompletedProcess([], 0, json.dumps({"models": entries}), "")
    monkeypatch.setattr(model_numbers.subprocess, "run", lambda *args, **kwargs: listing)
    monkeypatch.setattr(model_numbers.Registry, "get", lambda self, path, params=None: None)
    monkeypatch.setattr(sys, "argv", ["model_numbers.py", "--model", "yolo26n"])


@pytest.mark.parametrize("failure", [failing_registry, unknown_model, old_sima_cli])
def test_a_failure_exits_with_status_2(monkeypatch, failure) -> None:
    failure(monkeypatch)
    assert status() == 2


def test_a_part_of_a_model_id_names_the_ids_that_contain_it(monkeypatch, capsys) -> None:
    assert run(monkeypatch, "--model", "yolo-26", "--model", "no_such_model") == 2
    err = capsys.readouterr().err
    assert "yolo-26: not a model id. Ids that contain it: yolo26n" in err
    assert "no_such_model: not in the Model Browser" in err


def test_an_answer_of_an_unexpected_form_fails_with_status_2(monkeypatch) -> None:
    assert run(monkeypatch, "--model", "yolo26n", models=[{"metadata": {}}]) == 2
