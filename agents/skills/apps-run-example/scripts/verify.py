"""Check an example's run by its output files, its streams in Insight, or its results."""

from __future__ import annotations

import argparse
import sys
import time
from typing import Any

import run
import yaml
from bundle import BUNDLE, REPO, Example, UsageError, reads_images, run_main, sources
from insight_api import call_json

# The customer skill owns the counting, because customers get only skills/.
sys.path.insert(0, str(REPO / "skills/sima-run-example/scripts"))
from count_results import Receiver, summarize

IMAGES = {".jpg", ".jpeg", ".png", ".bmp"}
COUNT_CONFIG = "config.count.yaml"
COUNT_VIDEO_PORT, COUNT_METADATA_PORT = 19000, 19100


def check(passed: bool, text: str) -> bool:
    print(f"{'PASS' if passed else 'FAIL'}  {text}")
    return passed


def check_files(config: dict[str, Any], state: dict[str, Any]) -> bool:
    if run.running(state):
        raise UsageError("the example still runs. Wait for its end with: run.py wait <example>")
    passed = check(run.exit_code(state) == 0, f"exit code {run.exit_code(state)}")
    inputs = [p for p in (BUNDLE / sources(config)[0]).iterdir() if p.suffix.lower() in IMAGES]
    folder = BUNDLE / config["output"]["dir"]
    files = [p for p in folder.rglob("*") if p.is_file()] if folder.is_dir() else []
    written = [p for p in files if p.stat().st_mtime >= state["started"]]
    images = [p for p in written if p.suffix.lower() in IMAGES]
    reports = [p for p in written if p not in images]
    empty = [p.name for p in written if p.stat().st_size == 0]
    passed &= check(
        len(images) == len(inputs) or (bool(reports) and not images),
        f"{folder}: {len(images)} images and {len(reports)} other files for {len(inputs)} inputs",
    )
    return check(not empty, f"empty files: {', '.join(empty) or 'none'}") and passed


def channel_counters(insight: str) -> dict[int, dict[str, Any]]:
    return {c["channel"]: c for c in call_json(insight, "/api/ingest/stats?all=1")["channels"]}


def check_insight(
    config: dict[str, Any], state: dict[str, Any], args: argparse.Namespace
) -> bool:
    if not check(run.running(state), "the example runs"):
        return False
    output, first = config["output"], args.first_channel
    if first is None:
        first = output["insight"]["video_port_base"] - 9000
    counters = [("metadata", "messages_received")]
    if output.get("video_enabled", True):
        counters.insert(0, ("rtp", "packets_received"))

    channels = range(first, first + max(1, len(sources(config))))

    def read() -> dict[str, int]:
        stats = channel_counters(args.insight)
        return {
            f"channel {channel}: {name}": ((stats.get(channel) or {}).get(group) or {}).get(name, 0)
            for channel in channels
            for group, name in counters
        }

    while True:
        before = read()
        time.sleep(args.seconds)
        after = read()
        rising = all(after[name] > before[name] for name in before)
        # An example loads its models before it sends.
        loading = time.time() < state["started"] + args.startup
        if rising or not loading or not run.running(state):
            break
    passed = True
    for name, old in before.items():
        passed &= check(after[name] > old, f"{name} {old} -> {after[name]}")
    return check(run.running(state), "the example still runs") and passed


def check_results(example: Example, config: dict[str, Any], args: argparse.Namespace) -> bool:
    """Run the example with its metadata sent here, and count the messages that hold results."""
    if "insight" not in (config.get("output") or {}):
        raise UsageError(f"{example.name} sends nothing to Insight. Read the counts in its log")
    config["output"]["insight"] = {
        **config["output"]["insight"],
        "host": "127.0.0.1",
        "video_port_base": COUNT_VIDEO_PORT,
        "metadata_port_base": COUNT_METADATA_PORT,
    }
    path = example.config_dir / COUNT_CONFIG
    receiver = Receiver(COUNT_VIDEO_PORT, COUNT_METADATA_PORT, max(1, len(sources(config))))
    try:
        path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        state = run.start(example, args.language, args.python, COUNT_CONFIG)
        try:
            receiver.receive(args.seconds, lambda: run.running(state), args.startup)
        finally:
            stopped = run.stop(state)
    finally:
        receiver.close()
        path.unlink(missing_ok=True)
    passed = check(stopped and run.exit_code(state) == 0, f"exit code {run.exit_code(state)}")
    if not passed:
        run.print_log(state)
    for channel, messages in enumerate(receiver.messages):
        share, lines = summarize(messages)
        text = f"stream {channel}: {share:.0%} of messages hold results"
        passed &= check(share >= args.min_share and share > 0, text)
        print("      " + "\n      ".join(lines))
    return passed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    output = actions.add_parser("output", help="check the files or the Insight streams of the run")
    output.add_argument("--insight", default="https://127.0.0.1:9900", help="Insight's URL")
    output.add_argument("--first-channel", type=int, help="default: video_port_base - 9000")
    output.add_argument("--seconds", type=float, default=5, help="between two readings (5)")
    results = actions.add_parser("results", help="run the example once more and count its results")
    results.add_argument("--language", choices=("cpp", "python"), default="cpp")
    results.add_argument("--python", default="~/pyneat/bin/python3", help="interpreter")
    results.add_argument("--seconds", type=float, default=40, help="how long to count (40)")
    results.add_argument("--min-share", type=float, default=0.5, help="of messages (0.5)")
    for sub in (output, results):
        sub.add_argument(
            "--startup", type=float, default=180, help="how long the first output may take (180)"
        )
        sub.add_argument("example", help="example folder name")
    args = parser.parse_args()

    example = Example(args.example)
    config = example.load_run_config()
    if args.action == "results":
        passed = check_results(example, config, args)
    elif reads_images(config):
        passed = check_files(config, run.read_state(example))
    else:
        passed = check_insight(config, run.read_state(example), args)
    return 0 if passed else 1


if __name__ == "__main__":
    run_main(main)
