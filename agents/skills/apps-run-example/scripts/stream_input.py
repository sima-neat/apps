"""Stream a video from Insight over RTSP as an example's input, and stop it again."""

from __future__ import annotations

import argparse
import re
from typing import Any

from bundle import UsageError, run_main
from insight_api import call, call_json

# An import downloads the video, and prepare can encode it at another frame rate.
SLOW_SECONDS = 1800


def library_file(insight: str, video: str) -> str:
    """`video` in Insight's media library, imported from the catalog when it names an asset."""
    library = call_json(insight, "/api/mediasrc/videos")
    if video in library:
        return video
    catalog = call_json(insight, "/api/media-catalog")["assets"]
    asset = next((asset for asset in catalog if asset["path"] == video), None)
    if asset is None:
        raise UsageError(f"'{video}' is neither in Insight's media library nor in its catalog")
    # Insight names an imported asset this way, and a second import would download it again.
    source, suffix = asset["source_id"], asset.get("container") or video.rpartition(".")[2]
    name = f"{source}_{asset['profile']}_{asset['fps']}fps_{asset['codec']}.{suffix}"
    if f"catalog/{source}/{name}" in library:
        return f"catalog/{source}/{name}"
    output = call(insight, "/api/import/media-catalog", {"path": video}, SLOW_SECONDS)
    saved = re.search(r"^Saved catalog asset to (.+)$", output, re.MULTILINE)
    if not saved:
        raise UsageError(f"Insight did not import {video}:\n{output[-500:]}")
    return saved.group(1)


def slots(insight: str) -> list[dict[str, Any]]:
    return call_json(insight, "/api/mediasrc")


def start(insight: str, video: str, fps: int | None, count: int) -> list[dict[str, Any]]:
    file = library_file(insight, video)
    free = [s["index"] for s in slots(insight) if not s["file"] and s["state"] == "stopped"]
    if len(free) < count:
        raise UsageError(f"Insight has {len(free)} free source slots, and the run needs {count}")
    chosen = free[:count]
    for index in chosen:
        body = {"index": index, "file": file, "transport": "rtsp", "fps": fps}
        call(insight, "/api/mediasrc/assign", body)
        output = call(insight, "/api/mediasrc/prepare", {"index": index}, SLOW_SECONDS)
        if "Error:" in output:
            raise UsageError(f"Insight did not prepare slot {index}:\n{output[-500:]}")
        call(insight, "/api/mediasrc/start", {"index": index}, SLOW_SECONDS)
    started = [slot for slot in slots(insight) if slot["index"] in chosen]
    for slot in started:
        if slot["state"] != "playing":
            raise UsageError(f"slot {slot['index']} is '{slot['state']}', not playing: {slot}")
    return started


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    starting = actions.add_parser("start", help="stream a video from free source slots")
    starting.add_argument("--video", required=True, help="catalog asset path, or a library file")
    starting.add_argument("--fps", type=int, help="frame rate (default: the video's own)")
    starting.add_argument("--slots", type=int, default=1, help="number of streams (default: 1)")
    stopping = actions.add_parser("stop", help="stop source slots and clear them")
    stopping.add_argument("slot", type=int, nargs="+", help="slot that start printed")
    for sub in (starting, stopping):
        sub.add_argument("--insight", default="https://127.0.0.1:9900", help="Insight's URL")
    args = parser.parse_args()

    if args.action == "stop":
        for index in args.slot:
            call(args.insight, "/api/mediasrc/stop", {"index": index})
            call(args.insight, "/api/mediasrc/assign", {"index": index, "file": ""})
            print(f"stopped slot {index}")
        return 0

    for slot in start(args.insight, args.video, args.fps, args.slots):
        print(f"slot {slot['index']}: {slot['urls']['rtsp']} codec {slot['codec']}")
    return 0


if __name__ == "__main__":
    run_main(main)
