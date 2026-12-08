#!/usr/bin/env python3
"""Print the Model Browser numbers for compiled models.

It prints each variant's rate, latency, estimated SoM power, accuracy, and license. For an LLM
or VLM, it prints the time to first token and the token rates. With --json it adds each
workload's full text, the route's preprocessing and box decoding settings, and the processor
of each stage.
The Model Browser shows the public models registry, https://models-registry.neat.sima.ai, and
this script reads the same registry. It needs the network, sima-cli 2.1.22 or newer, and
Python's standard library.

Exit status: 0 when every requested model and variant was found and the registry answered.
2 when a model or variant is missing, nothing matched, the task is unknown, sima-cli failed,
or the registry failed. Each failure prints a message on stderr.

examples:
  python3 model_numbers.py --tasks
  python3 model_numbers.py --task object_detection --variant w8a8
  python3 model_numbers.py --model yolo26n --model yolo26m --json
"""

import argparse
import concurrent.futures
import http.client
import json
import os
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

REGISTRY = "https://models-registry.neat.sima.ai"
REPOSITORY = "/v1/repositories/sima-neat/models"
REQUEST_TIMEOUT_S = 10
MAX_TIMEOUTS = 3
SIMA_CLI_TIMEOUT_S = 300
FAILED = 2

# The accuracy metric the table shows for each task. Higher is better for each of them.
MAIN_METRIC = {
    "image_classification": "top1_accuracy",
    "image_text_embedding": "top1_accuracy",
    "image_embedding": "knn_top1_accuracy",
    "object_detection": "coco_map",
    "instance_segmentation": "coco_mask_map",
    "pose_estimation": "coco_keypoint_map",
    "oriented_object_detection": "dota_obb_map",
    "semantic_segmentation": "miou",
    "video_object_segmentation": "jf_mean",
    "depth_estimation": "delta1",
    "feature_matching": "pose_auc_10",
    "feature_point_detection": "homography_accuracy",
    "loop_closure": "recall_at_1",
}
# Metrics where a lower value is better. They are never shown as accuracy.
LOWER_IS_BETTER = ("epe", "d1_all", "abs_rel")

# The table shows the items in flight (rate x latency / 1000) only above this count.
IN_FLIGHT_SHOWN_ABOVE = 1.5
# A depth the workload states itself, such as "pipelined 4 frames deep".
STATED_DEPTH = re.compile(r"pipelined (\d+) frames deep|up to (\d+) \w+ in flight")

WITHHELD = "numbers withheld: the benchmark measured other builds than the listed ones"

NOTE = (
    "Each rate and latency comes from the registry's benchmark workload for that row. The "
    "workload column tags it, and --json gives its full text. Power is the SoM power that "
    "Sentinel estimates. The registry records no MLA clock. Keep a margin in the plan, and "
    "measure on the DevKit."
)


class RegistryError(Exception):
    """The registry could not answer. `short` goes in the table, the message in --json."""

    def __init__(self, short, detail):
        super().__init__(detail)
        self.short = short


class Withheld:
    """A registry result that measured other builds than the listed ones."""


class Registry:
    """Reads the public registry. Stops the run after MAX_TIMEOUTS timeouts."""

    def __init__(self):
        self.timeouts = 0

    def get(self, path, params=None):
        """GET a registry path. Returns None for 404. Retries 429 and 5xx three times."""
        if self.timeouts >= MAX_TIMEOUTS:
            raise RegistryError("registry timed out", "the registry timed out; stopped")
        url = REGISTRY + path + ("?" + urllib.parse.urlencode(params) if params else "")
        request = urllib.request.Request(
            url, headers={"Accept": "application/json", "User-Agent": "neat-model-numbers/1"}
        )
        for delay in (0.5, 1, 2, None):
            try:
                with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_S) as response:
                    return json.load(response)
            except urllib.error.HTTPError as error:
                if error.code == 404:
                    return None
                if not (error.code == 429 or error.code >= 500) or delay is None:
                    raise RegistryError(
                        f"registry HTTP {error.code}", f"{url}: HTTP {error.code}"
                    ) from error
            except (socket.timeout, TimeoutError, urllib.error.URLError) as error:
                reason = getattr(error, "reason", error)
                if isinstance(reason, (socket.timeout, TimeoutError)):
                    self.timeouts += 1
                    if self.timeouts >= MAX_TIMEOUTS:
                        raise RegistryError(
                            "registry timed out", f"{url}: timed out {self.timeouts} times"
                        ) from error
                if delay is None:
                    raise RegistryError("registry unreachable", f"{url}: {reason}") from error
            except (http.client.HTTPException, OSError, ValueError) as error:
                raise RegistryError("registry answer unreadable", f"{url}: {error}") from error
            time.sleep(delay)


def fail(message):
    print(message, file=sys.stderr)
    sys.exit(FAILED)


def list_models(branch):
    command = ["sima-cli", "models", "list", "--json", "--branch", branch]
    # Without this, sima-cli can stop at an update prompt that a script cannot answer.
    env = dict(os.environ, SIMA_CLI_CHECK_FOR_UPDATE="0")
    shown = " ".join(command)
    try:
        done = subprocess.run(
            command, env=env, capture_output=True, text=True, check=True, timeout=SIMA_CLI_TIMEOUT_S
        )
        payload = json.loads(done.stdout)
    except FileNotFoundError:
        fail("sima-cli is not installed. Install sima-cli 2.1.22 or newer.")
    except subprocess.TimeoutExpired:
        fail(f"{shown} did not finish in {SIMA_CLI_TIMEOUT_S} s.")
    except subprocess.CalledProcessError as error:
        fail(f"{shown} failed: {sima_cli_error(error.stdout) or error.stderr.strip()}")
    except ValueError:
        fail(f"{shown} printed no JSON.")
    if not isinstance(payload, dict) or not isinstance(payload.get("models"), list):
        fail(f"{shown} failed: {sima_cli_error(done.stdout) or 'it printed no model list.'}")
    models = payload["models"]
    if models and not any("downloadable" in entry for entry in models):
        fail("sima-cli is older than 2.1.22. Upgrade it.")
    return models


def sima_cli_error(stdout):
    """The message of sima-cli's JSON error, such as an unknown branch."""
    try:
        return json.loads(stdout)["error"]["message"]
    except (ValueError, KeyError, TypeError):
        return None


def tasks_of(entry):
    return (entry.get("model_categories") or {}).get("tasks") or []


def model_result(registry, stage, fingerprint, component_run_ids=None):
    """The newest model result summary for a benchmark fingerprint, as sima-cli reads it."""
    if not fingerprint:
        return None
    resolved = registry.get(
        REPOSITORY + "/resolve", {"run_type": "model_" + stage, "fingerprint": fingerprint}
    )
    run_id = ((resolved or {}).get("run") or {}).get("id")
    if not run_id:
        return None
    if component_run_ids is not None:
        # A promotion can replace the listed builds before the catalog's fingerprints refresh.
        provenance = registry.get(f"/v1/runs/{run_id}/provenance") or {}
        measured = {
            item["metadata"]["compile_run_id"]
            for item in provenance.get("inputs") or []
            if isinstance(item, dict)
            and isinstance(item.get("metadata"), dict)
            and item["metadata"].get("compile_run_id")
        }
        if measured != set(component_run_ids):
            return Withheld()
    results = (registry.get(f"/v1/runs/{run_id}/test-results") or {}).get("test_results") or []
    # A result keeps its metrics whatever its status says, "skipped" included.
    models = [
        r
        for r in results
        if isinstance(r, dict) and r.get("suite") == stage and r.get("name") == "model"
    ]
    return (models[-1].get("summary") or {}) if models else None


def workload_tag(workload):
    """A short label for the table. --json keeps the full workload text."""
    if not workload:
        return "-"
    text = workload.lower()
    tags = []
    still = ("rgb frame", "letterboxed", "rgb outdoor")
    if "1280x720" in workload and any(word in text for word in still):
        tags.append("one still image in 1280x720")
    if " pair " in text:
        tags.append("one still image pair")
    if "excluded" in text:
        tags.append("some CPU work excluded")
    elif "on the cpu" in text:
        tags.append("CPU work included")
    if "accuracy uses a separate" in text:
        tags.append("separate accuracy route")
    load = stated_load(workload)
    if load:
        tags.append(load)
    return ", ".join(tags) or "see --json"


def stated_load(workload):
    """The load the workload text states: its depth, or a latency taken one item at a time."""
    text = (workload or "").lower()
    depth = STATED_DEPTH.search(text)
    if depth:
        return f"{depth.group(1) or depth.group(2)} in flight"
    if "at a time" in text:
        return "latency unloaded"
    return None


def in_flight(rate_per_s, latency_ms):
    """How many items the rate keeps in flight, when that is well above one."""
    if not rate_per_s or not latency_ms:
        return None
    count = round(rate_per_s * latency_ms / 1000, 1)
    return f"{count:.1f} in flight" if count > IN_FLIGHT_SHOWN_ABOVE else None


def route_of(components):
    """Preproc and SimaBoxDecode settings and each stage's processor, over every component."""
    named = len(components) > 1
    settings, runs_on = {}, []
    for name, component in components.items():
        for node in ((component or {}).get("execution_plan") or {}).get("nodes") or []:
            if node.get("kind") in ("Preproc", "SimaBoxDecode"):
                settings.setdefault(node["kind"], node.get("settings"))
            stage = f"{node.get('kind')}:{node.get('runs_on')}"
            runs_on.append(f"{name}.{stage}" if named else stage)
    return settings.get("Preproc"), settings.get("SimaBoxDecode"), runs_on


def performance_parts(summary):
    """One entry per measured part: the whole model, or each component."""
    if not summary:
        return []
    components = summary.get("components") or {}
    if summary.get("scope") == "components":
        parts = [(name, part, {name: part}) for name, part in components.items()]
    else:
        parts = [(None, summary, components)]
    rows = []
    for name, part, route in parts:
        metrics = part.get("metrics") or {}
        preprocess, box_decode, runs_on = route_of(route)
        rows.append(
            {
                "component": name,
                "rate_per_s": metrics.get("throughput_fps"),
                "latency_ms": metrics.get("latency_avg_ms"),
                "latency_p99_ms": metrics.get("latency_p99_ms"),
                "som_power_w": metrics.get("avg_power_watts"),
                "workload": part.get("workload"),
                "preprocess": preprocess,
                "box_decode": box_decode,
                "runs_on": runs_on,
            }
        )
    return rows


def generation_workloads(summary):
    """Time to first token, token rates, and SoM power of an LLM or VLM, per workload."""
    rows = []
    for workload in ((summary or {}).get("generation") or {}).get("workloads") or []:
        metrics = workload.get("metrics") or {}
        power = ((workload.get("telemetry") or {}).get("power_som_watts") or {}).get("mean")
        rows.append(
            {
                "workload": workload.get("id"),
                "ttft_ms": (metrics.get("ttft_ms") or {}).get("value"),
                "decode_tokens_per_s": (metrics.get("decode_tps") or {}).get("value"),
                "prefill_tokens_per_s": (metrics.get("prefill_tps") or {}).get("value"),
                "som_power_w": power,
            }
        )
    return rows


def main_accuracy(summary, tasks):
    """The task's main metric. A lower-is-better metric is marked, and never shown as accuracy."""
    for dataset, values in ((summary or {}).get("datasets") or {}).items():
        metrics = values.get("metrics") or {}
        if not metrics:
            continue
        result = {
            "dataset": dataset,
            "all": metrics,
            "evaluated": values.get("evaluated_samples"),
            "available": values.get("available_samples"),
        }
        name = next((MAIN_METRIC[t] for t in tasks if MAIN_METRIC.get(t) in metrics), None)
        if name:
            return {**result, "metric": name, "value": metrics[name], "lower_is_better": False}
        name = next((m for m in LOWER_IS_BETTER if m in metrics), None)
        if name:
            return {**result, "metric": name, "value": metrics[name], "lower_is_better": True}
        return {**result, "metric": None, "value": None, "lower_is_better": False}
    return None


def numbers(registry, entry):
    metadata = entry["metadata"]
    fingerprints = entry.get("benchmark_fingerprints") or {}
    license_ = metadata.get("license") or {}
    row = {
        "model": metadata["model_id"],
        "variant": metadata["variant_id"],
        "tasks": tasks_of(entry),
        "license": license_.get("spdx"),
        "redistribution": license_.get("redistribution"),
        "downloadable": entry.get("downloadable"),
        "download_block_reason": entry.get("download_block_reason"),
    }
    run_ids = entry.get("benchmark_component_run_ids")
    try:
        performance = model_result(
            registry, "performance", fingerprints.get("performance"), run_ids
        )
        accuracy = model_result(registry, "accuracy", fingerprints.get("accuracy"), run_ids)
    except RegistryError as error:
        return {**row, "error": str(error), "error_short": error.short}
    if isinstance(performance, Withheld) or isinstance(accuracy, Withheld):
        return {**row, "withheld": WITHHELD, "parts": [], "generation": [], "accuracy": None}
    return {
        **row,
        "parts": performance_parts(performance),
        "generation": generation_workloads(performance),
        "runtime": ((performance or {}).get("runtime") or {}).get("build"),
        "accuracy": main_accuracy(accuracy, row["tasks"]),
    }


def missing_models(requested, listed, rows, task, variant):
    """A message for each requested model that has no row."""
    variants = {}
    for entry in listed:
        variants.setdefault(entry["metadata"]["model_id"], []).append(entry)
    shown = {row["model"] for row in rows}
    messages = []
    for model in requested:
        if model in shown:
            continue
        entries = variants.get(model)
        if not entries:
            messages.append(
                f"{model}: not in the Model Browser. If you have it compiled, "
                "measure it with Model::benchmark on the DevKit. Otherwise "
                "compile it in the Palette SDK first."
            )
        elif task and not any(task in tasks_of(e) for e in entries):
            messages.append(
                f"{model}: not listed under the task {task}. Its tasks: "
                f"{', '.join(sorted({t for e in entries for t in tasks_of(e)}))}."
            )
        else:
            names = ", ".join(sorted(e["metadata"]["variant_id"] for e in entries))
            messages.append(f"{model}: no variant {variant}. Its variants: {names}.")
    return messages


def number(value, digits):
    return "-" if value is None else f"{value:.{digits}f}"


def accuracy_text(row):
    if row.get("withheld"):
        return row["withheld"]
    accuracy = row["accuracy"]
    if not accuracy:
        return "not measured"
    if accuracy["metric"] is None:
        return f"no main metric ({accuracy['dataset']})"
    text = f"{accuracy['metric']} {accuracy['value']:.3f}"
    if accuracy["lower_is_better"]:
        text += ", lower is better"
    text += f" ({accuracy['dataset']}"
    evaluated, available = accuracy["evaluated"], accuracy["available"]
    if evaluated and available and evaluated < available:
        text += f", n={evaluated}/{available}"
    return text + ")"


def table(lines, right=()):
    widths = [max(len(line[c]) for line in lines) for c in range(len(lines[0]))]
    for line in lines:
        cells = [
            cell.rjust(widths[c]) if c in right else cell.ljust(widths[c])
            for c, cell in enumerate(line)
        ]
        print("  ".join(cells).rstrip())


def license_text(row):
    text = f"{row['license']} ({row['redistribution']})"
    return text if row["downloadable"] else text + ", no download"


def print_tables(rows):
    vision = [
        ("model", "variant", "part", "per s", "ms", "SoM W", "accuracy", "license", "workload")
    ]
    genai = [
        (
            "model",
            "variant",
            "workload",
            "first token ms",
            "decode tokens/s",
            "prefill tokens/s",
            "SoM W",
            "license",
        )
    ]
    for row in rows:
        if "error" in row:
            vision.append(
                (
                    row["model"],
                    row["variant"],
                    "-",
                    "-",
                    "-",
                    "-",
                    row["error_short"],
                    license_text(row),
                    "-",
                )
            )
            continue
        for gen in row["generation"]:
            genai.append(
                (
                    row["model"],
                    row["variant"],
                    gen["workload"] or "-",
                    number(gen["ttft_ms"], 1),
                    number(gen["decode_tokens_per_s"], 1),
                    number(gen["prefill_tokens_per_s"], 1),
                    number(gen["som_power_w"], 1),
                    license_text(row),
                )
            )
        parts = [p for p in row["parts"] if p["rate_per_s"] is not None] or [{}]
        if row["generation"] and parts == [{}]:
            continue
        for part in parts:
            vision.append(
                (
                    row["model"],
                    row["variant"],
                    part.get("component") or "-",
                    number(part.get("rate_per_s"), 1),
                    number(part.get("latency_ms"), 2),
                    number(part.get("som_power_w"), 1),
                    accuracy_text(row),
                    license_text(row),
                    ", ".join(
                        tag
                        for tag in (
                            workload_tag(part.get("workload")),
                            None
                            if stated_load(part.get("workload"))
                            else in_flight(part.get("rate_per_s"), part.get("latency_ms")),
                        )
                        if tag
                    ),
                )
            )
    if len(vision) > 1 or len(genai) > 1:
        print(NOTE)
    if len(vision) > 1:
        table(vision, right=(3, 4, 5))
    if len(genai) > 1:
        print()
        table(genai, right=(3, 4, 5, 6))


def main():
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("\n", 2)[2],
    )
    parser.add_argument("--tasks", action="store_true", help="list the task names and stop")
    parser.add_argument("--task", help="a task name from --tasks, such as object_detection")
    parser.add_argument("--model", action="append", default=[], help="a model ID, repeatable")
    parser.add_argument("--variant", help="a variant, such as w8a8")
    parser.add_argument("--branch", default="main", help="the models branch (default: main)")
    parser.add_argument("--json", action="store_true", help="print JSON with every field")
    args = parser.parse_args()

    listed = list_models(args.branch)
    task_names = sorted({task for entry in listed for task in tasks_of(entry)})
    if args.tasks:
        for task in task_names:
            count = len({e["metadata"]["model_id"] for e in listed if task in tasks_of(e)})
            print(f"{task:32} {count} model{'' if count == 1 else 's'}")
        return 0
    if args.task and args.task not in task_names:
        print(f"Unknown task {args.task}. The tasks: {', '.join(task_names)}.", file=sys.stderr)
        return FAILED

    entries = [
        entry
        for entry in listed
        if (not args.task or args.task in tasks_of(entry))
        and (not args.model or entry["metadata"]["model_id"] in args.model)
        and (not args.variant or entry["metadata"]["variant_id"] == args.variant)
    ]
    registry = Registry()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(lambda entry: numbers(registry, entry), entries))
    messages = missing_models(args.model, listed, rows, args.task, args.variant)
    if not entries and not messages:
        messages.append("No model matched.")
    # The table and stderr keep errors short. --json keeps the URL that failed.
    detail = "error" if args.json else "error_short"
    messages += [
        f"{row['model']} {row['variant']}: {row[detail]}" for row in rows if "error" in row
    ]

    if args.json:
        json.dump({"note": NOTE, "models": rows, "messages": messages}, sys.stdout, indent=1)
        print()
    else:
        print_tables(rows)
    for message in messages:
        print(message, file=sys.stderr)
    return FAILED if messages else 0


if __name__ == "__main__":
    sys.exit(main())
