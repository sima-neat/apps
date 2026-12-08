#!/usr/bin/env python3
"""Print the Model Browser's numbers for compiled models.

It prints each variant's rate, latency, estimated SoM power, accuracy, and license, and for an
LLM or VLM its time to first token and decode rate. With --json it adds each workload's full
text, the route's preprocessing and box decoding settings, and the processor of each stage.
The Model Browser shows the public models registry, https://models-registry.neat.sima.ai, and
this script reads the same registry. It needs the network, sima-cli 2.1.20 or newer, and
Python's standard library.

Exit status: 0 when every requested model and variant was found, and 2 when one is missing,
nothing matched, or the registry failed.

examples:
  python3 model_numbers.py --tasks
  python3 model_numbers.py --task object_detection --variant w8a8
  python3 model_numbers.py --model yolo26n --model yolo26m --json
"""

import argparse
import concurrent.futures
import json
import os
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

NOTE = (
    "Each rate and latency comes from the registry's benchmark workload for that row: the "
    "workload column names it, and --json gives its full text. Power is the SoM power that "
    "Sentinel estimates. The registry records no MLA clock. Keep a margin in the plan, and "
    "measure on the DevKit."
)


class RegistryError(Exception):
    """The registry could not answer."""


class Registry:
    """Reads the public registry. Gives up after MAX_TIMEOUTS timeouts in one run."""

    def __init__(self):
        self.timeouts = 0

    def get(self, path, params=None):
        """GET a registry path. Returns None for 404. Retries 429 and 5xx three times."""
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
                    raise RegistryError(f"{url}: HTTP {error.code}") from error
            except (TimeoutError, urllib.error.URLError) as error:
                reason = getattr(error, "reason", error)
                if isinstance(error, TimeoutError) or isinstance(reason, TimeoutError):
                    self.timeouts += 1
                    if self.timeouts >= MAX_TIMEOUTS:
                        raise RegistryError(f"the registry timed out {self.timeouts} times") from error
                if delay is None:
                    raise RegistryError(f"{url}: {reason}") from error
            except (OSError, ValueError) as error:
                raise RegistryError(f"{url}: {error}") from error
            time.sleep(delay)


def list_models(branch):
    command = ["sima-cli", "models", "list", "--json", "--branch", branch]
    # Without this, sima-cli can stop at an update prompt that a script cannot answer.
    env = dict(os.environ, SIMA_CLI_CHECK_FOR_UPDATE="0")
    try:
        done = subprocess.run(command, env=env, capture_output=True, text=True, check=True,
                              timeout=300)
        models = json.loads(done.stdout)["models"]
    except FileNotFoundError:
        sys.exit("sima-cli is not installed. Install sima-cli 2.1.20 or newer.")
    except subprocess.TimeoutExpired:
        sys.exit(f"{' '.join(command)} did not finish in 300 s.")
    except subprocess.CalledProcessError as error:
        sys.exit(f"{' '.join(command)} failed:\n{error.stderr.strip()}")
    except (ValueError, KeyError):
        sys.exit(f"{' '.join(command)} printed no model list.")
    if models and not any("benchmark_fingerprints" in entry for entry in models):
        sys.exit("sima-cli is older than 2.1.20. Upgrade it.")
    return models


def tasks_of(entry):
    return (entry.get("model_categories") or {}).get("tasks") or []


def model_result(registry, stage, fingerprint, component_run_ids=None):
    """The newest model result summary for a benchmark fingerprint, as sima-cli reads it."""
    if not fingerprint:
        return None
    resolved = registry.get(REPOSITORY + "/resolve",
                            {"run_type": "model_" + stage, "fingerprint": fingerprint})
    run_id = ((resolved or {}).get("run") or {}).get("id")
    if not run_id:
        return None
    if component_run_ids is not None:
        # A promotion can replace the listed builds before the catalog's fingerprints refresh.
        provenance = registry.get(f"/v1/runs/{run_id}/provenance") or {}
        measured = {
            (item.get("metadata") or {}).get("compile_run_id")
            for item in provenance.get("inputs") or []
            if isinstance(item, dict) and (item.get("metadata") or {}).get("compile_run_id")
        }
        if measured != set(component_run_ids):
            return None
    results = (registry.get(f"/v1/runs/{run_id}/test-results") or {}).get("test_results") or []
    # A result keeps its metrics whatever its status says, "skipped" included.
    models = [r for r in results if r.get("suite") == stage and r.get("name") == "model"]
    return (models[-1].get("summary") or {}) if models else None


def workload_tag(workload):
    """A short label for the table. --json keeps the full workload text."""
    if not workload:
        return "-"
    tags = []
    if "1280x720" in workload and ("RGB frame" in workload or "letterboxed into" in workload):
        tags.append("one still image in 1280x720")
    if "excluded" in workload.lower():
        tags.append("some CPU work excluded")
    return ", ".join(tags) or "see --json"


def performance_parts(summary):
    """One entry per measured part: the whole model, or each component."""
    if not summary:
        return []
    components = summary.get("components") or {}
    if summary.get("scope") == "components":
        parts = [(name, part, part.get("execution_plan")) for name, part in components.items()]
    else:
        parts = [(None, summary, (components.get("model") or {}).get("execution_plan"))]
    rows = []
    for name, part, plan in parts:
        metrics = part.get("metrics") or {}
        nodes = (plan or {}).get("nodes") or []
        settings = {node.get("kind"): node.get("settings") for node in nodes}
        rows.append({
            "component": name,
            "rate_per_s": metrics.get("throughput_fps"),
            "latency_ms": metrics.get("latency_avg_ms"),
            "latency_p99_ms": metrics.get("latency_p99_ms"),
            "som_power_w": metrics.get("avg_power_watts"),
            "workload": part.get("workload"),
            "preprocess": settings.get("Preproc"),
            "box_decode": settings.get("SimaBoxDecode"),
            "runs_on": [f"{node.get('kind')}:{node.get('runs_on')}" for node in nodes],
        })
    return rows


def generation_workloads(summary):
    """Time to first token and token rates of an LLM or VLM, one entry per workload."""
    rows = []
    for workload in ((summary or {}).get("generation") or {}).get("workloads") or []:
        metrics = workload.get("metrics") or {}
        rows.append({
            "workload": workload.get("id"),
            "ttft_ms": (metrics.get("ttft_ms") or {}).get("value"),
            "decode_tokens_per_s": (metrics.get("decode_tps") or {}).get("value"),
            "prefill_tokens_per_s": (metrics.get("prefill_tps") or {}).get("value"),
        })
    return rows


def main_accuracy(summary, tasks):
    """The task's main metric. A lower-is-better metric is marked, and never shown as accuracy."""
    for dataset, values in ((summary or {}).get("datasets") or {}).items():
        metrics = values.get("metrics") or {}
        if not metrics:
            continue
        result = {"dataset": dataset, "all": metrics,
                  "evaluated": values.get("evaluated_samples"),
                  "available": values.get("available_samples")}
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
        "model": metadata["model_id"], "variant": metadata["variant_id"],
        "tasks": tasks_of(entry), "license": license_.get("spdx"),
        "redistribution": license_.get("redistribution"),
        "downloadable": entry.get("downloadable"),
        "download_block_reason": entry.get("download_block_reason"),
    }
    run_ids = entry.get("benchmark_component_run_ids")
    try:
        performance = model_result(registry, "performance", fingerprints.get("performance"), run_ids)
        accuracy = model_result(registry, "accuracy", fingerprints.get("accuracy"), run_ids)
    except RegistryError as error:
        return {**row, "error": str(error)}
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
            messages.append(f"{model}: not in the Model Browser. If you have its compiled "
                            "archive, measure it with Model::benchmark on the DevKit. "
                            "Otherwise compile it in the Palette SDK first.")
        elif task and not any(task in tasks_of(e) for e in entries):
            messages.append(f"{model}: not a {task} model. Its tasks: "
                            f"{', '.join(sorted({t for e in entries for t in tasks_of(e)}))}.")
        else:
            names = ", ".join(sorted(e["metadata"]["variant_id"] for e in entries))
            messages.append(f"{model}: no variant {variant}. Its variants: {names}.")
    return messages


def number(value, digits):
    return "-" if value is None else f"{value:.{digits}f}"


def accuracy_text(accuracy):
    if not accuracy:
        return "not measured"
    if accuracy["metric"] is None:
        return f"no main metric ({accuracy['dataset']})"
    text = f"{accuracy['metric']} {accuracy['value']:.3f}"
    if accuracy["lower_is_better"]:
        text += ", lower is better"
    text += f" ({accuracy['dataset']}"
    if accuracy["evaluated"] and accuracy["available"] and accuracy["evaluated"] < accuracy["available"]:
        text += f", n={accuracy['evaluated']}/{accuracy['available']}"
    return text + ")"


def table(lines, right=()):
    widths = [max(len(line[c]) for line in lines) for c in range(len(lines[0]))]
    for line in lines:
        cells = [cell.rjust(widths[c]) if c in right else cell.ljust(widths[c])
                 for c, cell in enumerate(line)]
        print("  ".join(cells).rstrip())


def print_tables(rows, messages):
    vision = [("model", "variant", "part", "per s", "ms", "SoM W", "accuracy", "license",
               "workload")]
    genai = [("model", "variant", "workload", "first token ms", "decode tokens/s",
              "prefill tokens/s")]
    for row in rows:
        license_text = f"{row['license']} ({row['redistribution']})"
        if not row["downloadable"]:
            license_text += ", no download"
        if "error" in row:
            vision.append((row["model"], row["variant"], "-", "-", "-", "-", row["error"],
                           license_text, "-"))
            continue
        for gen in row["generation"]:
            genai.append((row["model"], row["variant"], gen["workload"] or "-",
                          number(gen["ttft_ms"], 1), number(gen["decode_tokens_per_s"], 1),
                          number(gen["prefill_tokens_per_s"], 1)))
        parts = [p for p in row["parts"] if p["rate_per_s"] is not None] or [None]
        if row["generation"] and parts == [None]:
            continue
        for part in parts:
            part = part or {}
            vision.append((row["model"], row["variant"], part.get("component") or "-",
                           number(part.get("rate_per_s"), 1), number(part.get("latency_ms"), 2),
                           number(part.get("som_power_w"), 1), accuracy_text(row["accuracy"]),
                           license_text, workload_tag(part.get("workload"))))
    if len(vision) > 1 or len(genai) > 1:
        print(NOTE)
    if len(vision) > 1:
        table(vision, right=(3, 4, 5))
    if len(genai) > 1:
        print()
        table(genai, right=(3, 4, 5))
    for message in messages:
        print(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter,
                                     epilog=__doc__.split("\n", 2)[2])
    parser.add_argument("--tasks", action="store_true", help="list the task names and stop")
    parser.add_argument("--task", help="a task name from --tasks, such as object_detection")
    parser.add_argument("--model", action="append", default=[], help="a model ID, repeatable")
    parser.add_argument("--variant", help="a build profile, such as w8a8")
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
        print(f"Unknown task {args.task}. The tasks: {', '.join(task_names)}.")
        return 2

    entries = [
        entry for entry in listed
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

    if args.json:
        json.dump({"note": NOTE, "models": rows, "messages": messages}, sys.stdout, indent=1)
        print()
    else:
        print_tables(rows, messages)
    failed = messages or not rows or any("error" in row for row in rows)
    return 2 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
