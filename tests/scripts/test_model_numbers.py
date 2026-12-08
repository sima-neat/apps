"""The builder skill's model-numbers script reads saved registry responses correctly.

`data/model_numbers/` holds trimmed copies of real `sima-cli models list --json` entries and
registry responses, so the test needs no network.
"""

from __future__ import annotations

import importlib.util
import json
import urllib.parse
from pathlib import Path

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
    accuracy = row("lightstereo_s")["accuracy"]
    assert accuracy["lower_is_better"]
    assert "lower is better" in model_numbers.accuracy_text(accuracy)


def test_missing_model_and_variant_get_a_message() -> None:
    messages = model_numbers.missing_models(
        ["no_such_model", "yolo26n"], LISTED, [], task=None, variant="w4a4"
    )
    assert messages[0].startswith("no_such_model: not in the Model Browser.")
    assert messages[1] == "yolo26n: no variant w4a4. Its variants: w8a8."
