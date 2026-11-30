#!/usr/bin/env python3
"""Discover schedulable runners and partition every enabled suite exactly once."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tests.utils.test_scope import discover_scope, is_enabled, validate_scope

MAX_SHARDS = 8


def collect(get, path, key):
    result = []
    for page in range(1, 1001):
        data = get(f"{path}?per_page=100&page={page}")[key]
        if not isinstance(data, list):
            raise TypeError(f"Invalid GitHub inventory: {key}")
        result.extend(data)
        if len(data) < 100:
            return result
    raise ValueError("GitHub inventory pagination exceeded limit")


def discover_runners(get, repository, group_name, private):
    base = f"/orgs/{quote(repository.split('/')[0], safe='')}/actions/runner-groups"
    groups = [g for g in collect(get, base, "runner_groups") if g["name"] == group_name]
    if len(groups) != 1:
        raise ValueError(f"Expected one accessible runner group: {group_name}")
    group = groups[0]
    if not private and not group.get("allows_public_repositories", False):
        raise ValueError("Runner group does not allow public repositories")
    if group["visibility"] == "selected":
        repos = collect(get, f"{base}/{group['id']}/repositories", "repositories")
        if not any(r["full_name"].casefold() == repository.casefold() for r in repos):
            raise ValueError("Repository has no access to the runner group")
    if group.get("restricted_to_workflows"):
        raise ValueError(
            "Workflow-restricted runner groups require explicit workflow admission"
        )
    return collect(get, f"{base}/{group['id']}/runners", "runners")


def label_set(runner):
    return {label["name"].casefold() for label in runner["labels"]}


def safe_candidates(runners, required, excluded_names=()):
    """Each online runner whose label selector matches no excluded runner, by name."""
    required = {label.casefold() for label in required}
    if "rtsp" in required:
        raise ValueError("Base runner selector must not require the legacy RTSP label")
    excluded_names = {name.casefold() for name in excluded_names}
    excluded = [r for r in runners if r["name"].casefold() in excluded_names]
    eligible = [
        r for r in runners if r["status"] == "online" and required <= label_set(r)
    ]
    if not eligible:
        raise ValueError("No online runner matches the required platform/environment")

    safe = []
    for runner in eligible:
        labels = label_set(runner) - {"rtsp"}
        # GitHub runs-on has no negative runner-name filter. Include offline
        # registrations in the check because they can come back while jobs queue.
        if any(labels <= label_set(r) for r in excluded):
            continue
        safe.append((runner, sorted(labels)))
    if not safe:
        raise ValueError(
            "No safe label selector excluding unready runners; "
            "configure a dedicated ready-runner label/group"
        )
    return sorted(safe, key=lambda candidate: candidate[0]["name"])


def select_fleet(runners, required, maximum, excluded_names=(), suites=()):
    safe = safe_candidates(runners, required, excluded_names)
    idle = [candidate for candidate in safe if not candidate[0]["busy"]]
    selected = idle[:maximum]
    needs = sorted({tuple(s["runner_labels"]) for s in suites if s["runner_labels"]})
    uncovered = [need for need in needs if not covers(selected, need)]

    def generality(candidate):
        # A selector that more runners match lets GitHub start the job on any of them.
        return sum(has_labels(labels, candidate[1]) for _, labels in safe)

    while uncovered:
        candidates = [
            c for c in safe
            if c not in selected and any(has_labels(c[1], need) for need in uncovered)
        ]
        if not candidates:
            break
        ranked = sorted(
            candidates,
            key=lambda c: (
                c[0]["busy"],
                -sum(has_labels(c[1], need) for need in uncovered),
                -generality(c),
                len(c[1]),
                c[0]["name"],
            ),
        )
        best = ranked[0]
        if len(selected) == maximum:
            # A lower-ranked runner may keep a set that the best one would lose, so try each.
            swap = next(
                (
                    (c, spare)
                    for c in ranked
                    if (spare := spare_shard(selected, needs, c, uncovered)) is not None
                ),
                None,
            )
            if swap is None:
                break
            best, spare = swap
            selected.remove(spare)
        selected.append(best)
        # Each step covers more label sets than before, so the loop ends.
        uncovered = [need for need in needs if not covers(selected, need)]
    # With every runner busy and no shard chosen to cover a label set, one queued shard
    # takes all suites.
    return [
        {
            "labels": labels,
            "candidate": runner["name"],
            "idle_at_planning": not runner["busy"],
        }
        for runner, labels in selected or safe[:1]
    ]


def has_labels(selector, need):
    return set(need) <= set(selector)


def covers(candidates, need):
    return any(has_labels(labels, need) for _, labels in candidates)


def spare_shard(selected, needs, incoming, uncovered):
    """The shard to drop so that incoming can join, or None when the swap covers less."""
    covered = [need for need in needs if covers(selected, need)]

    def lost(candidate, joining):
        rest = [c for c in selected if c is not candidate] + joining
        return sum(not covers(rest, need) for need in covered)

    # Drop a shard the rest already covers first, so idle shards keep their label sets.
    for candidate in reversed(selected):
        if not lost(candidate, []):
            return candidate
    # Otherwise swap only when incoming covers more sets than the drop loses.
    gained = sum(has_labels(incoming[1], need) for need in uncovered)
    candidate = min(reversed(selected), key=lambda c: lost(c, [incoming]))
    return candidate if lost(candidate, [incoming]) < gained else None


def unmet_reason(runners, required, excluded_names, need):
    required = {label.casefold() for label in required}
    with_labels = [r for r in runners if has_labels(label_set(r), need)]
    if not with_labels:
        return (
            "no DevKit in the runner group has them, so check the label spelling "
            "and the DevKit labels"
        )
    if not any(r["status"] == "online" and required <= label_set(r) for r in with_labels):
        return (
            "every DevKit with them is offline or lacks this run's platform or "
            "firmware labels"
        )
    if not covers(safe_candidates(runners, required, excluded_names), need):
        return "every selector with them also matches a DevKit in APPS_UNREADY_RUNNERS"
    return "other label sets take every shard the fleet cap allows"


def unmet_label_warning(suite, labels, reason):
    return (
        f"No planned DevKit has the runner labels {suite} requires "
        f"({', '.join(labels)}): {reason}. The suite runs on any DevKit."
    )


def enumerate_suites(scope, weights):
    suites = [
        {
            "id": "python:unit:harness",
            "needs_media_fixtures": False,
            "runner_labels": [],
            "seconds": weights.get("python:unit:harness", 30),
        }
    ]
    for example, entry in sorted(scope["examples"].items()):
        for language in ("cpp", "python"):
            for kind in ("unit", "e2e"):
                if not is_enabled(entry, language, kind):
                    continue
                identifier = f"{language}:{kind}:{example}"
                e2e = entry["e2e"][language] if kind == "e2e" else {}
                suites.append(
                    {
                        "id": identifier,
                        "needs_media_fixtures": kind == "e2e"
                        and e2e.get("requires_rtsp", True),
                        "runner_labels": sorted(
                            {label.casefold() for label in e2e.get("runner_labels", [])}
                        ),
                        "seconds": weights.get(
                            identifier, 180 if kind == "e2e" else 30
                        ),
                    }
                )
    return suites


def make_plan(
    scope,
    runners,
    required,
    weights,
    sha,
    excluded_names=(),
):
    suites = enumerate_suites(scope, weights)
    fleet = select_fleet(
        runners, required, min(MAX_SHARDS, len(suites)), excluded_names, suites
    )
    shards = [
        {
            "id": f"devkit-{i + 1}",
            **runner,
            "tasks": [],
            "estimated_seconds": 0,
            "needs_media_fixtures": False,
        }
        for i, runner in enumerate(fleet)
    ]
    # A suite whose labels no shard has still runs, and main warns about it.
    unmet = {
        s["id"]: s["runner_labels"]
        for s in suites
        if s["runner_labels"]
        and not any(has_labels(shard["labels"], s["runner_labels"]) for shard in shards)
    }
    placement = {s["id"]: [] if s["id"] in unmet else s["runner_labels"] for s in suites}
    # Constrained suites go first, so each gets the least-loaded shard it may use.
    order = sorted(suites, key=lambda s: (not placement[s["id"]], -s["seconds"], s["id"]))
    for task in order:
        eligible = [s for s in shards if has_labels(s["labels"], placement[task["id"]])]
        # A queued shard waits for a busy DevKit: give it only suites no idle shard can run.
        idle = [s for s in eligible if s["idle_at_planning"]]
        shard = min(idle or eligible, key=lambda s: (s["estimated_seconds"], s["id"]))
        shard["tasks"].append(task["id"])
        shard["estimated_seconds"] += task["seconds"]
        shard["needs_media_fixtures"] |= task["needs_media_fixtures"]
    # More idle DevKits than suites that may use them leave shards without tasks.
    shards = [shard for shard in shards if shard["tasks"]]
    for i, shard in enumerate(shards):
        shard["id"] = f"devkit-{i + 1}"
    plan = {
        "sha": sha,
        "expected": sorted(s["id"] for s in suites),
        "shards": shards,
        "unmet_runner_labels": unmet,
    }
    validate_plan(plan, scope)
    return plan


def validate_plan(plan, scope):
    suites = {s["id"]: s for s in enumerate_suites(scope, {})}
    unmet = plan.get("unmet_runner_labels", {})
    for task, labels in unmet.items():
        if task not in suites or labels != suites[task]["runner_labels"]:
            raise ValueError(f"Unmet runner labels do not match the scope: {task}")
        if any(has_labels(shard["labels"], labels) for shard in plan["shards"]):
            raise ValueError(f"A shard has the runner labels listed as unmet: {task}")
    expected = sorted(suites)
    assigned = [task for shard in plan["shards"] for task in shard["tasks"]]
    if plan["expected"] != expected or sorted(assigned) != expected:
        raise ValueError(
            "Shard coverage does not match every enabled suite exactly once"
        )
    ids = [shard["id"] for shard in plan["shards"]]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate shard IDs")
    if not 1 <= len(ids) <= MAX_SHARDS:
        raise ValueError("Shard plan exceeds fleet cap")
    for shard in plan["shards"]:
        if not shard["tasks"] or not shard["labels"]:
            raise ValueError("Empty shard or runner selector")
        if any(label.casefold() == "rtsp" for label in shard["labels"]):
            raise ValueError("Shard selectors must not require the legacy RTSP label")
        if shard["needs_media_fixtures"] != any(
            suites[t]["needs_media_fixtures"] for t in shard["tasks"]
        ):
            raise ValueError("Shard media fixture setup does not match its assigned suites")
        for task in shard["tasks"]:
            need = suites[task]["runner_labels"]
            if task not in unmet and not has_labels(shard["labels"], need):
                raise ValueError(
                    f"Shard {shard['id']} lacks the runner labels {task} requires: "
                    + ", ".join(need)
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", required=True)
    parser.add_argument(
        "--labels", required=True, help="JSON array of required runner labels"
    )
    parser.add_argument("--output", type=Path, default=Path("runtime-shard-plan.json"))
    args = parser.parse_args()
    token = os.environ.get("RUNNER_DISCOVERY_TOKEN")
    if not token:
        raise ValueError(
            "Runner discovery requires the existing App's self-hosted-runners read token"
        )

    def get(path):
        request = Request(
            os.environ.get("GITHUB_API_URL", "https://api.github.com") + path,
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
            },
        )
        with urlopen(request, timeout=30) as response:
            return json.load(response)

    scope = discover_scope(ROOT / "examples", ROOT)
    errors = validate_scope(scope, ROOT)
    if errors:
        raise ValueError("; ".join(errors))
    runners = discover_runners(
        get,
        os.environ["GITHUB_REPOSITORY"],
        args.group,
        os.environ.get("REPOSITORY_PRIVATE", "true") == "true",
    )
    labels = json.loads(args.labels)
    weights = json.loads((ROOT / "tests/ci-durations.json").read_text())[
        "suite_seconds"
    ]
    excluded = json.loads(os.environ.get("APPS_UNREADY_RUNNERS") or "[]")
    if not isinstance(excluded, list) or any(
        not isinstance(name, str) for name in excluded
    ):
        raise ValueError("APPS_UNREADY_RUNNERS must be a JSON array of runner names")
    plan = make_plan(
        scope,
        runners,
        labels,
        weights,
        os.environ["GITHUB_SHA"],
        excluded_names=excluded,
    )
    args.output.write_text(json.dumps(plan, indent=2) + "\n")
    matrix = {
        "include": [
            {
                "shard": s["id"],
                "labels": s["labels"],
                "needs_media_fixtures": s["needs_media_fixtures"],
            }
            for s in plan["shards"]
        ]
    }
    with open(os.environ["GITHUB_OUTPUT"], "a") as output:
        output.write(f"matrix={json.dumps(matrix)}\n")
    warnings = [
        unmet_label_warning(suite, need, unmet_reason(runners, labels, excluded, need))
        for suite, need in plan["unmet_runner_labels"].items()
    ]
    for warning in warnings:
        print(f"::warning::{warning}")
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as summary:
        summary.writelines(f"> [!WARNING]\n> {warning}\n\n" for warning in warnings)
        summary.write(
            "| Shard | Idle at planning | Estimated tests | Suites |\n|---|---|---:|---:|\n"
        )
        summary.writelines(
            f"| {shard['id']} | {shard['idle_at_planning']} | "
            f"{shard['estimated_seconds'] / 60:.1f} min | {len(shard['tasks'])} |\n"
            for shard in plan["shards"]
        )
    print(json.dumps(matrix))


if __name__ == "__main__":
    main()
