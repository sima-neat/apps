"""The builder skill's model-numbers script reads saved registry responses correctly.

`data/model_numbers/` holds trimmed copies of real `sima-cli models list --json` entries and
registry responses, so the test needs no network.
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
    assert model_numbers.workload_tag(part["workload"]) == "one still image in 1280x720"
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
    assert messages[0].startswith("no_such_model: not in the Model Browser.")
    assert messages[1] == "yolo26n: no variant w4a4. Its variants: w8a8."


def test_missing_model_under_a_task_names_its_tasks() -> None:
    messages = model_numbers.missing_models(
        ["clip_vit_b_16"], LISTED, [], task="object_detection", variant=None
    )
    assert messages == [
        "clip_vit_b_16: not listed under the task object_detection. "
        "Its tasks: image_text_embedding."
    ]


def test_multi_component_model_reads_every_component() -> None:
    (part,) = row("rf_detr_nano")["parts"]
    assert part["preprocess"] is not None
    assert "backbone.Preproc:EV74" in part["runs_on"]
    assert "decoder.ModelFragment:MLA" in part["runs_on"]
    assert model_numbers.workload_tag(part["workload"]) == (
        "one still image in 1280x720, CPU work included, pipelined"
    )


def test_provenance_mismatch_withholds_the_numbers() -> None:
    result = row("qwen3_4b_dflash")
    assert result["withheld"] == model_numbers.WITHHELD
    assert result["parts"] == [] and result["generation"] == []
    assert model_numbers.accuracy_text(result) == model_numbers.WITHHELD


def test_partial_accuracy_shows_the_sample_count() -> None:
    assert model_numbers.accuracy_text(row("dinov3_convnext_base")) == (
        "knn_top1_accuracy 0.919 (imagenet-2012-val, n=5000/50000)"
    )


def test_workload_tag_on_a_prepared_input() -> None:
    workload = (
        "COCO val2017 000000365098.jpg, prepared 640x640 RGB /255, 80 cached BF16 CLIP vectors, "
        "all slots active; input quantization, detector, YOLOv8 GroupedByRoleProbability "
        "BoxDecode, top 10 above .25, NMS .7; CPU image preparation and prompt encoding excluded"
    )
    assert model_numbers.workload_tag(workload) == "some CPU work excluded"


def test_workload_tag_on_cpu_stages() -> None:
    workload = (
        "coco-2017-val 000000365098.jpg in a 1280x720 RGB frame, Neat preprocessing stretched "
        "to 640x640, backbone, top 300 queries on the CPU, and decoder, pipelined 4 frames deep"
    )
    assert model_numbers.workload_tag(workload) == (
        "one still image in 1280x720, CPU work included, pipelined"
    )


def test_workload_tag_on_an_image_pair() -> None:
    workload = (
        "the yfcc100m-keypoints-val pair a.jpg and b.jpg, 512 keypoints each, on the tensor "
        "route, then 20 Sinkhorn iterations and mutual-match extraction on the CPU"
    )
    assert model_numbers.workload_tag(workload) == "one still image pair, CPU work included"


def test_workload_tag_on_a_scene_the_script_builds() -> None:
    workload = "a fixed 1280x720 RGB outdoor scene the script builds, Neat preprocessing"
    assert model_numbers.workload_tag(workload) == "one still image in 1280x720"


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
    assert "older than 2.1.22" in capsys.readouterr().err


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
    assert run_main(monkeypatch, FailingRegistry, "--model", "yolo26n") == 2
    assert "yolo26n w8a8: registry timed out" in capsys.readouterr().err


def test_timeout_cap_stops_every_later_request(monkeypatch) -> None:
    def urlopen(*args, **kwargs):
        raise AssertionError("the capped registry opened a connection")

    monkeypatch.setattr(model_numbers.urllib.request, "urlopen", urlopen)
    registry = model_numbers.Registry()
    registry.timeouts = model_numbers.MAX_TIMEOUTS
    with pytest.raises(model_numbers.RegistryError, match="stopped"):
        registry.get("/v1/anything")


def test_separate_accuracy_route_is_tagged() -> None:
    parts = {p["component"]: p for p in row("clip_vit_b_16")["parts"]}
    tag = model_numbers.workload_tag(parts["image_encoder"]["workload"])
    assert tag == "one still image in 1280x720, separate accuracy route"
