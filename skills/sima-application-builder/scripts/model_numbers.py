#!/usr/bin/env python3
"""Print the Model Browser numbers for compiled models, from the public models registry.

Per model and variant: the rate, latency, SoM power, accuracy, license, and workload, or the
token rates of an LLM or VLM. --json adds the route's preprocessing and box decoding. Exit
status 2: a requested model is missing, or sima-cli or the registry failed.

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
import urllib.error
import urllib.parse
import urllib.request

REGISTRY = "https://models-registry.neat.sima.ai"
REPOSITORY = "/v1/repositories/sima-neat/models"
TIMEOUT_S = 10
SIMA_CLI_TIMEOUT_S = 300
FAILED = 2
WITHHELD = "numbers withheld: the benchmark measured other builds than the listed ones"

# The accuracy metric shown for each task. Higher is better for each of them.
MAIN_METRIC = {
    "image_classification": "top1_accuracy", "image_text_embedding": "top1_accuracy",
    "image_embedding": "knn_top1_accuracy", "object_detection": "coco_map",
    "instance_segmentation": "coco_mask_map", "pose_estimation": "coco_keypoint_map",
    "oriented_object_detection": "dota_obb_map", "semantic_segmentation": "miou",
    "video_object_segmentation": "jf_mean", "depth_estimation": "delta1",
    "feature_matching": "pose_auc_10", "feature_point_detection": "homography_accuracy",
    "loop_closure": "recall_at_1",
}  # fmt: skip
LOWER_IS_BETTER = ["epe", "d1_all", "abs_rel"]


def fail(message):
    print(message, file=sys.stderr)
    sys.exit(FAILED)


class RegistryError(Exception):
    pass


class Registry:
    """Reads the public registry. After one failure, every later request fails at once."""

    failed = None

    def get(self, path, params=None):
        url = REGISTRY + path + ("?" + urllib.parse.urlencode(params) if params else "")
        try:
            if not self.failed:
                with urllib.request.urlopen(url, timeout=TIMEOUT_S) as response:
                    return json.load(response)
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return None
            self.failed = f"The registry failed: {url}: HTTP {error.code}"
            # sima-cli reads both as the registry limiting requests.
            cdn_block = error.code == 403 and error.headers.get("X-Cache", "").lower() == (
                "error from cloudfront")
            if error.code == 429 or cdn_block:
                self.failed += ". It may be limiting requests: wait a few minutes and run again"
        except Exception as error:  # a timeout, no network, or an unreadable answer
            self.failed = f"The registry failed: {url}: {getattr(error, 'reason', error)}"
        raise RegistryError(self.failed)


def list_models(branch):
    command = ["sima-cli", "models", "list", "--json", "--branch", branch]
    # Without this, sima-cli can stop at an update prompt that a script cannot answer.
    env = dict(os.environ, SIMA_CLI_CHECK_FOR_UPDATE="0")
    try:
        done = subprocess.run(
            command, env=env, capture_output=True, text=True, timeout=SIMA_CLI_TIMEOUT_S
        )
        if done.returncode:
            raise ValueError  # reported below with sima-cli's output
        models = json.loads(done.stdout)["models"]
    except FileNotFoundError:
        fail(
            "sima-cli is not installed. Ask the customer to install sima-cli 2.1.22 or newer, "
            "then run this again."
        )
    except subprocess.TimeoutExpired:
        fail(f"{' '.join(command)} did not finish in {SIMA_CLI_TIMEOUT_S} s.")
    except (ValueError, KeyError, TypeError):
        fail(f"{' '.join(command)} failed: {done.stderr.strip() or done.stdout.strip()}")
    if models and not any("downloadable" in entry for entry in models):
        fail(
            "sima-cli is older than 2.1.22. Ask the customer to upgrade it "
            "(`sima-cli selfupdate`), then run this again."
        )
    return models


def tasks_of(entry):
    return (entry.get("model_categories") or {}).get("tasks") or []


def model_result(registry, stage, fingerprint, builds):
    """The newest model summary for a benchmark fingerprint, or WITHHELD when its benchmark
    did not measure every listed build. sima-cli also hides a benchmark that measured more
    builds, such as a speculative-decoding LLM's, which this function keeps."""
    params = {"run_type": "model_" + stage, "fingerprint": fingerprint}
    resolved = (fingerprint and registry.get(REPOSITORY + "/resolve", params)) or {}
    run_id = (resolved.get("run") or {}).get("id")
    if not run_id:
        return None
    if builds:
        # A promotion can replace the listed builds before the fingerprints refresh. A
        # speculative-decoding LLM's benchmark also measured its base model, so allow more.
        inputs = (registry.get(f"/v1/runs/{run_id}/provenance") or {}).get("inputs") or []
        measured = {(item.get("metadata") or {}).get("compile_run_id") for item in inputs}
        if not set(builds) <= measured:
            return WITHHELD
    results = (registry.get(f"/v1/runs/{run_id}/test-results") or {}).get("test_results") or []
    models = [r for r in results if r.get("suite") == stage and r.get("name") == "model"]
    return (models[-1].get("summary") or {}) if models else None


def accuracy_text(summary, tasks):
    for dataset, values in ((summary or {}).get("datasets") or {}).items():
        metrics = values.get("metrics") or {}
        names = [MAIN_METRIC.get(task) for task in tasks] + LOWER_IS_BETTER
        name = next((n for n in names if isinstance(metrics.get(n), (int, float))), None)
        if name:
            text = f"{name} {metrics[name]:.3f}"
            text += ", lower is better" if name in LOWER_IS_BETTER else ""
            done, total = values.get("evaluated_samples"), values.get("available_samples")
            text += f", n={done}/{total}" if done and total and done < total else ""
            return f"{text} ({dataset})"
    return "accuracy not measured"


def rows_of(registry, entry):
    """One row per measured part, or per LLM or VLM workload."""
    meta, fingerprints = entry["metadata"], entry.get("benchmark_fingerprints") or {}
    license_ = meta.get("license") or {}
    license_ = f"{license_.get('spdx')} ({license_.get('redistribution')})"
    license_ += "" if entry.get("downloadable") else ", no download"
    row = {"model": meta["model_id"], "variant": meta["variant_id"], "license": license_}
    builds = entry.get("benchmark_component_run_ids")
    performance = model_result(registry, "performance", fingerprints.get("performance"), builds)
    accuracy = model_result(registry, "accuracy", fingerprints.get("accuracy"), builds)
    if WITHHELD in (performance, accuracy):
        return [{**row, "accuracy": WITHHELD}]
    row["accuracy"], performance = accuracy_text(accuracy, tasks_of(entry)), performance or {}
    rows = []
    for load in (performance.get("generation") or {}).get("workloads") or []:
        value = {k: (v or {}).get("value") for k, v in (load.get("metrics") or {}).items()}
        power = ((load.get("telemetry") or {}).get("power_som_watts") or {}).get("mean")
        rows.append({**row, "part": load.get("id"), "som_power_w": power, "ttft_ms":
                     value.get("ttft_ms"), "decode_tps": value.get("decode_tps"),
                     "prefill_tps": value.get("prefill_tps")})  # fmt: skip
    components = performance.get("components") or {}
    if performance.get("scope") == "components":
        parts = [(name, part, [part]) for name, part in components.items()]
    else:
        parts = [(None, performance, list(components.values()))]
    for name, part, route in parts:
        metrics = part.get("metrics") or {}
        if rows and metrics.get("throughput_fps") is None:
            continue
        nodes = [n for c in route for n in ((c or {}).get("execution_plan") or {}).get("nodes", [])]
        settings = {node.get("kind"): node.get("settings") for node in reversed(nodes)}
        rows.append({**row, "part": name, "per_s": metrics.get("throughput_fps"),
                     "latency_ms": metrics.get("latency_avg_ms"),
                     "som_power_w": metrics.get("avg_power_watts"),
                     "workload": part.get("workload"), "preprocess": settings.get("Preproc"),
                     "box_decode": settings.get("SimaBoxDecode")})  # fmt: skip
    return rows


def show(row):
    def number(key, digits, unit):
        value = row.get(key)
        return f"{f'{value:.{digits}f}' if isinstance(value, (int, float)) else '-'} {unit}"

    name = " ".join(str(row[key]) for key in ("model", "variant", "part") if row.get(key))
    if "ttft_ms" in row:
        cells = [number("ttft_ms", 1, "ms to first token"), number("decode_tps", 1,
                 "decode tokens/s"), number("prefill_tps", 1, "prefill tokens/s")]  # fmt: skip
    else:
        cells = [number("per_s", 1, "inferences/s"), number("latency_ms", 2, "ms")]
    cells += [number("som_power_w", 1, "W SoM"), row["accuracy"], row["license"]]
    print(f"{name}: " + ", ".join(cells))
    if row.get("workload"):
        print(f"  workload: {row['workload']}")


def numbers():
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        epilog=__doc__.split("\n", 2)[2],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--tasks", action="store_true", help="list the task names and stop")
    parser.add_argument("--task", help="a task name from --tasks, such as object_detection")
    parser.add_argument("--model", action="append", default=[], help="a model ID, repeatable")
    parser.add_argument("--variant", help="a variant, such as w8a8")
    parser.add_argument("--json", action="store_true", help="print JSON with every field")
    args = parser.parse_args()

    listed = list_models("main")
    if args.tasks:
        print("\n".join(sorted({task for entry in listed for task in tasks_of(entry)})))
        return 0
    entries = [e for e in listed if (not args.task or args.task in tasks_of(e))
               and (not args.model or e["metadata"]["model_id"] in args.model)
               and (not args.variant or e["metadata"]["variant_id"] == args.variant)]  # fmt: skip
    registry = Registry()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        try:
            rows = [r for rows in pool.map(lambda e: rows_of(registry, e), entries) for r in rows]
        except RegistryError as error:
            pool.shutdown(cancel_futures=True)
            fail(error)
    found = {e["metadata"]["model_id"] for e in entries}
    known = {e["metadata"]["model_id"] for e in listed}
    lacks = "not in the Model Browser. Measure it on the DevKit"

    def unknown(model):
        key = "".join(c for c in model.lower() if c.isalnum())
        near = sorted(k for k in known if key and key in k.replace("_", "").replace("-", ""))
        return f"not a model id. Ids that contain it: {', '.join(near)}" if near else lacks

    messages = [f"{m}: {'no variant or task matched' if m in known else unknown(m)}"
                for m in args.model if m not in found]  # fmt: skip
    messages += [] if entries or messages else ["No model matched."]
    if args.json:
        print(json.dumps(rows, indent=1))
    else:
        for row in rows:
            show(row)
    for message in messages:
        print(message, file=sys.stderr)
    return FAILED if messages else 0


def main():
    try:
        return numbers()
    except (KeyError, TypeError, AttributeError) as error:
        fail(f"sima-cli or the registry answered in an unexpected form: {error!r}")


if __name__ == "__main__":
    sys.exit(main())
