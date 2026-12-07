#!/usr/bin/env python3
"""Fail in seconds when Apps cannot get a PCIe host-and-card runner, instead of queueing."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from urllib.error import HTTPError, URLError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plan_runtime_shards import discover_runners, github_get, label_set


def check_access(get, repository, private, group, labels, workflow=None):
    """Returns the online runners Apps can use, or raises ValueError naming what is missing."""
    required = {label.casefold() for label in labels}
    try:
        runners = discover_runners(get, repository, group, private, workflow)
        online = [r for r in runners if r["status"] == "online" and required <= label_set(r)]
        if not online:
            raise ValueError("no online runner has all the labels")
    except (ValueError, HTTPError, URLError) as error:
        raise ValueError(
            f"{repository} cannot run on PCIe runner group {group} "
            f"with labels {labels}: {error}"
        ) from error
    return online


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", required=True)
    parser.add_argument("--labels", required=True, help="JSON array of runner labels")
    args = parser.parse_args()
    labels = json.loads(args.labels)
    try:
        runners = check_access(
            github_get(),
            os.environ["GITHUB_REPOSITORY"],
            os.environ.get("REPOSITORY_PRIVATE", "true") == "true",
            args.group,
            labels,
            # "<owner>/<repo>/.github/workflows/<file>@<ref>", as a restricted group lists it.
            os.environ.get("GITHUB_WORKFLOW_REF", "").split("@", 1)[0] or None,
        )
    except ValueError as error:
        raise SystemExit(f"ERROR: {error}") from error
    idle = sum(not runner["busy"] for runner in runners)
    print(f"{len(runners)} online PCIe runners in {args.group}, {idle} idle.")


if __name__ == "__main__":
    main()
