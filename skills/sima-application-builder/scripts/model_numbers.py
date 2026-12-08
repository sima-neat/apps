#!/usr/bin/env python3
"""Print the Model Browser's numbers for compiled models.

It prints each variant's frame rate, latency, board power, accuracy, and license. With
--json it adds the route's preprocessing and box decoding settings and the processor of each
stage. The numbers come from the public models registry, https://models-registry.neat.sima.ai,
which the Model Browser reads. sima-cli 2.1.20 or newer lists the models, and Python's
standard library does the rest.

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

# The metric the table shows for each task's dataset, in order of preference.
MAIN_METRICS = (
    "top1_accuracy", "knn_top1_accuracy", "coco_map", "coco_keypoint_map", "coco_mask_map",
    "dota_obb_map", "miou", "jf_mean", "delta1", "pose_auc_10", "recall_at_1",
    "homography_accuracy",
)

NOTE = (
    "Each number comes from the registry's benchmark workload, which --json shows. For an "
    "image model, that is one still image in a 1280x720 RGB frame, with no video decode. The "
    "registry records no MLA clock. Keep a margin in the plan, and measure on the DevKit."
)


def get_json(path, params=None):
    """GET a registry path. Returns None for 404. Retries a busy registry (429) three times."""
    url = REGISTRY + path + ("?" + urllib.parse.urlencode(params) if params else "")
    request = urllib.request.Request(
        url, headers={"Accept": "application/json", "User-Agent": "neat-model-numbers/1"}
    )
    for delay in (0.5, 1, 2, None):
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return None
            if error.code != 429 or delay is None:
                raise
        time.sleep(delay)


def list_models(branch, query):
    command = ["sima-cli", "models", "list", "--json", "--branch", branch]
    if query:
        command += ["--query", query]
    # Without this, sima-cli can stop at an update prompt that a script cannot answer.
    env = dict(os.environ, SIMA_CLI_CHECK_FOR_UPDATE="0")
    try:
        done = subprocess.run(command, env=env, capture_output=True, text=True, check=True)
    except FileNotFoundError:
        sys.exit("sima-cli is not installed. Install sima-cli 2.1.20 or newer.")
    except subprocess.CalledProcessError as error:
        sys.exit(f"{' '.join(command)} failed:\n{error.stderr.strip()}")
    return json.loads(done.stdout)["models"]


def tasks_of(entry):
    return (entry.get("model_categories") or {}).get("tasks") or []


def latest_result(stage, fingerprint):
    """The summary of the newest model result for a benchmark fingerprint, or None."""
    if not fingerprint:
        return None
    resolved = get_json(REPOSITORY + "/resolve",
                        {"run_type": "model_" + stage, "fingerprint": fingerprint})
    run_id = ((resolved or {}).get("run") or {}).get("id")
    if not run_id:
        return None
    results = (get_json(f"/v1/runs/{run_id}/test-results") or {}).get("test_results") or []
    # A result keeps its metrics whatever its status says, "skipped" included.
    models = [r for r in results if r.get("suite") == stage and r.get("name") == "model"]
    return (models[-1].get("summary") or {}) if models else None


def main_accuracy(summary):
    for dataset, values in ((summary or {}).get("datasets") or {}).items():
        metrics = values.get("metrics") or {}
        name = next((m for m in MAIN_METRICS if m in metrics), next(iter(sorted(metrics)), None))
        if name:
            return {"dataset": dataset, "metric": name, "value": metrics[name], "all": metrics}
    return None


def numbers(entry):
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
    try:
        performance = latest_result("performance", fingerprints.get("performance")) or {}
        accuracy = latest_result("accuracy", fingerprints.get("accuracy"))
    except (urllib.error.URLError, TimeoutError) as error:
        return {**row, "error": f"registry unavailable: {error}"}
    metrics = performance.get("metrics") or {}
    plan = ((performance.get("components") or {}).get("model") or {}).get("execution_plan") or {}
    nodes = plan.get("nodes") or []
    settings = {node.get("kind"): node.get("settings") for node in nodes}
    return {
        **row,
        "fps": metrics.get("throughput_fps"),
        "latency_ms": metrics.get("latency_avg_ms"),
        "latency_p99_ms": metrics.get("latency_p99_ms"),
        "board_power_w": metrics.get("avg_power_watts"),
        "accuracy": main_accuracy(accuracy),
        "preprocess": settings.get("Preproc"),
        "box_decode": settings.get("SimaBoxDecode"),
        "runs_on": [f"{node.get('kind')}:{node.get('runs_on')}" for node in nodes],
        "workload": performance.get("workload"),
        "runtime": (performance.get("runtime") or {}).get("build"),
    }


def number(value, digits):
    return "-" if value is None else f"{value:.{digits}f}"


def print_table(rows, missing, branch):
    print(NOTE)
    lines = [("model", "variant", "per s", "ms", "W", "accuracy", "license")]
    for row in rows:
        if "error" in row:
            lines.append((row["model"], row["variant"], "-", "-", "-", row["error"], ""))
            continue
        accuracy = row["accuracy"]
        accuracy_text = (f"{accuracy['metric']} {accuracy['value']:.3f} ({accuracy['dataset']})"
                         if accuracy else "not measured")
        license_text = f"{row['license']} ({row['redistribution']})"
        if not row["downloadable"]:
            license_text += ", no download"
        lines.append((row["model"], row["variant"], number(row["fps"], 1),
                      number(row["latency_ms"], 2), number(row["board_power_w"], 1),
                      accuracy_text, license_text))
    if rows:
        widths = [max(len(line[column]) for line in lines) for column in range(6)]
        for line in lines:
            cells = [line[0].ljust(widths[0]), line[1].ljust(widths[1])]
            cells += [line[column].rjust(widths[column]) for column in (2, 3, 4)]
            cells += [line[5].ljust(widths[5]), line[6]]
            print("  ".join(cells))
    for model in missing:
        print(f"{model}: not in the Model Browser on branch {branch}. Compile it, "
              "then measure it on the DevKit.")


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

    entries = list_models(args.branch, args.task)
    if args.tasks:
        counts = {}
        for entry in entries:
            for task in tasks_of(entry):
                counts.setdefault(task, set()).add(entry["metadata"]["model_id"])
        for task in sorted(counts):
            count = len(counts[task])
            print(f"{task:32} {count} model{'' if count == 1 else 's'}")
        return

    listed = {entry["metadata"]["model_id"] for entry in entries}
    missing = [model for model in args.model if model not in listed]
    entries = [
        entry for entry in entries
        if (not args.task or args.task in tasks_of(entry))
        and (not args.model or entry["metadata"]["model_id"] in args.model)
        and (not args.variant or entry["metadata"]["variant_id"] == args.variant)
    ]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(numbers, entries))

    if args.json:
        json.dump({"note": NOTE, "models": rows, "not_in_model_browser": missing},
                  sys.stdout, indent=1)
        print()
    else:
        print_table(rows, missing, args.branch)


if __name__ == "__main__":
    main()
