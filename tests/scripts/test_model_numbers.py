"""The builder skill's model-numbers script reads saved registry responses correctly.

`data/model_numbers/` holds trimmed copies of real `sima-cli models list --json` entries and
registry responses, so the test needs no network. `workloads.json` holds every workload text
that the registry's rated parts carried on 8 Dec 2026, with the tag each one should get.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import urllib.parse
from pathlib import Path

import pytest

APPS_ROOT = Path(__file__).resolve().parents[2]
DATA = Path(__file__).resolve().parent / "data" / "model_numbers"
SCRIPT = APPS_ROOT / "skills/sima-application-builder/scripts/model_numbers.py"

SPEC = importlib.util.spec_from_file_location("model_numbers", SCRIPT)
model_numbers = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(model_numbers)

LISTED = json.loads((DATA / "models-list.json").read_text(encoding="utf-8"))["models"]
RESPONSES = json.loads((DATA / "registry.json").read_text(encoding="utf-8"))
WORKLOADS = json.loads((DATA / "workloads.json").read_text(encoding="utf-8"))["workloads"]


class SavedRegistry:
    def get(self, path, params=None):
        return RESPONSES.get(path + ("?" + urllib.parse.urlencode(params) if params else ""))


def row(model_id):
    entry = next(e for e in LISTED if e["metadata"]["model_id"] == model_id)
    return model_numbers.numbers(SavedRegistry(), entry)


def test_whole_model_row() -> None:
    result = row("yolo26n")
    (part,) = result["parts"]
    assert part["component"] is None
    assert round(part["rate_per_s"], 1) == 1250.7
    assert part["box_decode"]["decode_type"] == "yolo26"
    assert result["accuracy"]["metric"] == "coco_map"


def test_genai_row_has_token_rates() -> None:
    result = row("gemma_4_e2b_it")
    assert [g["workload"] for g in result["generation"]] == ["text_n128", "text_n256"]
    assert result["generation"][0]["ttft_ms"] > 0
    assert result["generation"][0]["decode_tokens_per_s"] > 0


def test_components_row_has_one_part_per_component() -> None:
    parts = {p["component"]: p for p in row("clip_vit_b_16")["parts"]}
    assert set(parts) == {"text_encoder", "image_encoder"}
    assert parts["text_encoder"]["rate_per_s"] != parts["image_encoder"]["rate_per_s"]


def test_lower_is_better_metric_is_marked() -> None:
    result = row("lightstereo_s")
    assert result["accuracy"]["lower_is_better"]
    assert "lower is better" in model_numbers.accuracy_text(result)


def test_missing_model_and_variant_get_a_message() -> None:
    messages = model_numbers.missing_models(
        ["no_such_model", "yolo26n"], LISTED, [], task=None, variant="w4a4"
    )
    assert len(messages) == 2
    assert messages[0].startswith("no_such_model:")
    assert all(name in messages[1] for name in ("yolo26n", "w4a4", "w8a8"))


def test_missing_model_under_a_task_names_its_tasks() -> None:
    messages = model_numbers.missing_models(
        ["clip_vit_b_16"], LISTED, [], task="object_detection", variant=None
    )
    (message,) = messages
    assert all(
        name in message for name in ("clip_vit_b_16", "object_detection", "image_text_embedding")
    )


def test_multi_component_model_reads_every_component() -> None:
    (part,) = row("rf_detr_nano")["parts"]
    assert part["preprocess"] is not None
    assert "backbone.Preproc:EV74" in part["runs_on"]
    assert "decoder.ModelFragment:MLA" in part["runs_on"]


def test_provenance_mismatch_withholds_the_numbers() -> None:
    result = row("qwen3_4b_dflash")
    assert result["withheld"] == model_numbers.WITHHELD
    assert result["parts"] == [] and result["generation"] == []
    assert model_numbers.accuracy_text(result) == model_numbers.WITHHELD


def test_partial_accuracy_shows_the_sample_count() -> None:
    text = model_numbers.accuracy_text(row("dinov3_convnext_base"))
    assert "knn_top1_accuracy 0.919" in text
    assert "n=5000/50000" in text


@pytest.mark.parametrize("saved", WORKLOADS, ids=lambda w: f"{w['model']}-{w['component']}")
def test_every_saved_workload_gets_its_tag(saved) -> None:
    assert model_numbers.workload_tag(saved["workload"]) == saved["tag"]


def test_workload_tag_without_a_known_phrase() -> None:
    assert model_numbers.workload_tag(None) == "-"
    assert model_numbers.workload_tag("an unknown workload") == "see --json"
    # No saved workload has both phrases. Excluded CPU work wins over CPU stages.
    text = "a decoder on the CPU, prompt encoding excluded"
    assert model_numbers.workload_tag(text) == "some CPU work excluded"


def test_in_flight_is_shown_only_above_one_and_a_half() -> None:
    assert model_numbers.in_flight(100.0, 15.0) is None
    assert model_numbers.in_flight(100.0, 15.04) is None
    assert model_numbers.in_flight(100.0, 16.0) == "1.6 in flight"


def test_table_shows_items_in_flight(capsys) -> None:
    model_numbers.print_tables([row("yolo26n"), row("dinov3_convnext_base"), row("rf_detr_nano")])
    lines = capsys.readouterr().out.splitlines()
    (yolo,) = [line for line in lines if line.startswith("yolo26n ")]
    (dinov3,) = [line for line in lines if line.startswith("dinov3_convnext_base ")]
    (rf_detr,) = [line for line in lines if line.startswith("rf_detr_nano ")]
    # yolo26n: 1250.7/s x 3.01 ms. dinov3_convnext_base: 112.9/s x 11.0 ms, 1.2 in flight.
    assert "3.8 in flight" in yolo
    assert "in flight" not in dinov3
    # rf_detr_nano states "pipelined 4 frames deep", so its product, 2.0, is not shown.
    assert rf_detr.count("in flight") == 1
    assert "4 in flight" in rf_detr


def test_genai_power_is_per_workload() -> None:
    (first, *_) = row("gemma_4_e2b_it")["generation"]
    assert first["som_power_w"] > 0


def completed(stdout, returncode=0):
    return subprocess.CompletedProcess([], returncode, stdout=stdout, stderr="")


def test_old_sima_cli_is_rejected(monkeypatch, capsys) -> None:
    old = [
        {key: value for key, value in entry.items() if "download" not in key} for entry in LISTED
    ]
    monkeypatch.setattr(
        model_numbers.subprocess, "run", lambda *a, **k: completed(json.dumps({"models": old}))
    )
    with pytest.raises(SystemExit) as stop:
        model_numbers.list_models("main")
    assert stop.value.code == 2
    assert capsys.readouterr().err.strip()


def test_sima_cli_error_message_is_shown(monkeypatch, capsys) -> None:
    error = {"error": {"code": "branch_not_found", "message": "No published model catalog"}}

    def run(command, **kwargs):
        raise subprocess.CalledProcessError(1, command, output=json.dumps(error), stderr="")

    monkeypatch.setattr(model_numbers.subprocess, "run", run)
    with pytest.raises(SystemExit) as stop:
        model_numbers.list_models("no-such-branch")
    assert stop.value.code == 2
    assert "No published model catalog" in capsys.readouterr().err


def run_main(monkeypatch, registry, *args):
    monkeypatch.setattr(model_numbers, "list_models", lambda branch: LISTED)
    monkeypatch.setattr(model_numbers, "Registry", registry)
    monkeypatch.setattr(sys, "argv", ["model_numbers.py", *args])
    return model_numbers.main()


class FailingRegistry:
    def get(self, path, params=None):
        raise model_numbers.RegistryError("registry timed out", "the registry timed out; stopped")


def test_main_exit_codes(monkeypatch, capsys) -> None:
    assert run_main(monkeypatch, SavedRegistry, "--model", "yolo26n") == 0
    assert run_main(monkeypatch, SavedRegistry, "--model", "no_such_model") == 2
    assert run_main(monkeypatch, SavedRegistry, "--task", "no_such_task") == 2
    capsys.readouterr()
    assert run_main(monkeypatch, FailingRegistry, "--model", "yolo26n") == 2
    assert capsys.readouterr().err.strip()


def test_timeout_cap_stops_every_later_request(monkeypatch) -> None:
    def urlopen(*args, **kwargs):
        raise AssertionError("the capped registry opened a connection")

    monkeypatch.setattr(model_numbers.urllib.request, "urlopen", urlopen)
    registry = model_numbers.Registry()
    registry.timeouts = model_numbers.MAX_TIMEOUTS
    with pytest.raises(model_numbers.RegistryError):
        registry.get("/v1/anything")


def test_separate_accuracy_route_is_tagged() -> None:
    parts = {p["component"]: p for p in row("clip_vit_b_16")["parts"]}
    tag = model_numbers.workload_tag(parts["image_encoder"]["workload"])
    assert "one still image in 1280x720" in tag
    assert "separate accuracy route" in tag
