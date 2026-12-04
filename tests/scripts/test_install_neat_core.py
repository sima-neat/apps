"""Behavior of scripts/install-neat-core.sh, run through build.sh.

A fake sima-cli answers `neat install --json core@REF:SPEC` from a table of
published Core branches and logs each install target, and serves each Core's
published metadata as a local file. Each test checks what got installed and
recorded, and whether the run failed.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

APPS_ROOT = Path(__file__).resolve().parents[2]
BUILD_SH = APPS_ROOT / "build.sh"

# Core branch or tag -> the revision its latest.tag names.
PUBLISHED = {"develop": "devsha1", "main": "mainsha1", "v0.6.0": "relsha1",
             "feature/core": "featsha1"}
# An exact revision that is published but is not the latest one.
PINNED = ("feature/core", "pinsha1")

FAKE_SIMA_CLI = r'''#!/usr/bin/env python3
import json
import os
import sys

args = sys.argv[1:]
ref, spec = args[-1].removeprefix("core@").rsplit(":", 1)
# A newer sima-cli is published: sima-cli asks first and aborts without an answer.
if (os.environ.get("FAKE_UPDATE_AVAILABLE") and os.environ.get("SIMA_CLI_CHECK_FOR_UPDATE", "1") != "0"
        and not sys.stdin.readline()):
    sys.exit("Aborted!")
if "--json" in args:
    if ref == os.environ.get("FAKE_SERVER_ERROR_REF"):
        sys.exit(f"Error: GET .../core/{ref}/latest.tag failed: 503 Server Error")
    published = json.loads(os.environ["FAKE_PUBLISHED"])
    if spec == "latest":
        if ref not in published:
            sys.exit(f"Error: GET .../core/{ref}/latest.tag failed: "
                     f"{os.environ.get('FAKE_MISSING_STATUS', '403')} Client Error")
        spec = published[ref]
    url = f"file://{os.environ['FAKE_ARTIFACTS']}/{ref.replace('/', '_')}/{spec}/metadata-minimal.json"
    print("Environment: sdk")
    print(json.dumps({"repository": "core", "ref": ref, "resolved_spec": spec, "metadata_url": url}))
    sys.exit(0)
with open(os.environ["FAKE_INSTALLS"], "a", encoding="utf-8") as log:
    log.write(args[-1] + "\n")
print(os.environ.get("FAKE_INSTALL_OUTPUT", "Installation completed successfully."))
sys.exit(int(os.environ.get("FAKE_INSTALL_STATUS", "0")))
'''


def _run(tmp_path: Path, neat_core: object = "", args: list[str] | None = None,
         env: dict[str, str] | None = None,
         metadata: dict[str, object] | None = None) -> subprocess.CompletedProcess[str]:
    """`metadata` gives a Core ref its published metadata; None publishes none."""
    deps = tmp_path / "deps"
    deps.mkdir(exist_ok=True)
    (deps / "manifest.json").write_text(
        json.dumps({"neat-core": neat_core, "platform-version": "3.0.0"}), encoding="utf-8")
    artifacts = tmp_path / "artifacts"
    for ref, spec in [*PUBLISHED.items(), PINNED]:
        body = (metadata or {}).get(ref, {})
        if body is None:
            continue
        metadata_file = artifacts / ref.replace("/", "_") / spec / "metadata-minimal.json"
        metadata_file.parent.mkdir(parents=True, exist_ok=True)
        metadata_file.write_text(json.dumps(body), encoding="utf-8")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    # The fake git reports no checkout, so the real checkout's tag or branch never applies.
    for name, text in (("sima-cli", FAKE_SIMA_CLI), ("git", "#!/bin/sh\nexit 1\n")):
        (bin_dir / name).write_text(text, encoding="utf-8")
        (bin_dir / name).chmod(0o755)
    run_env = {key: value for key, value in os.environ.items()
               if not key.startswith(("GITHUB_", "NEAT_", "SIMA_"))}
    run_env.update({
        "PATH": f"{bin_dir}:{run_env['PATH']}",
        "NEAT_APPS_TEST_DEPS_DIR": str(deps),
        "NEAT_APPS_DEPENDENCY_BRANCH": "develop",
        "FAKE_PUBLISHED": json.dumps(PUBLISHED),
        "FAKE_ARTIFACTS": str(artifacts),
        "FAKE_INSTALLS": str(tmp_path / "installs.log"),
        **(env or {}),
    })
    return subprocess.run([str(BUILD_SH), *(args or ["--only-install-neat-core"])],
                          cwd=APPS_ROOT, env=run_env, text=True, capture_output=True,
                          stdin=subprocess.DEVNULL, check=False)


def _installed(tmp_path: Path) -> list[str]:
    log = tmp_path / "installs.log"
    return log.read_text(encoding="utf-8").splitlines() if log.exists() else []


def _recorded(tmp_path: Path) -> str | None:
    record = tmp_path / "deps/neat-core.json"
    if not record.exists():
        return None
    core = json.loads(record.read_text(encoding="utf-8"))["neat-core"]
    return f"core@{core['ref']}:{core['spec']}"


def _assert_installed(tmp_path: Path, proc: subprocess.CompletedProcess[str], target: str) -> None:
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert _installed(tmp_path) == [target]
    assert _recorded(tmp_path) == target


def _assert_failed_without_install(tmp_path: Path, proc: subprocess.CompletedProcess[str]) -> None:
    assert proc.returncode != 0, proc.stdout
    assert _installed(tmp_path) == []
    assert _recorded(tmp_path) is None


def test_snap_on_an_apps_branch_installs_the_core_branch_of_that_name(tmp_path):
    proc = _run(tmp_path, env={"NEAT_APPS_DEPENDENCY_BRANCH": "feature/core"})

    _assert_installed(tmp_path, proc, "core@feature/core:featsha1")


def test_snap_on_an_apps_tag_installs_the_core_release_of_that_name(tmp_path):
    proc = _run(tmp_path, env={"GITHUB_REF_TYPE": "tag", "GITHUB_REF_NAME": "v0.6.0"})

    _assert_installed(tmp_path, proc, "core@v0.6.0:relsha1")


def test_snap_on_an_apps_tag_without_its_core_release_fails(tmp_path):
    proc = _run(tmp_path, env={"GITHUB_REF_TYPE": "tag", "GITHUB_REF_NAME": "v9.9.9"})

    _assert_failed_without_install(tmp_path, proc)


@pytest.mark.parametrize("status", ["403", "404"])
def test_snap_on_a_branch_core_never_published_installs_develop(tmp_path, status):
    proc = _run(tmp_path, env={"NEAT_APPS_DEPENDENCY_BRANCH": "feature/apps-only",
                               "FAKE_MISSING_STATUS": status})

    _assert_installed(tmp_path, proc, "core@develop:devsha1")


@pytest.mark.parametrize(
    "env",
    [{"NEAT_APPS_DEPENDENCY_BRANCH": "feature/core", "FAKE_SERVER_ERROR_REF": "feature/core"},
     {"NEAT_APPS_DEPENDENCY_BRANCH": "main", "FAKE_PUBLISHED": json.dumps({"develop": "devsha1"})}],
    ids=["server-error", "main-unpublished"],
)
def test_snap_fails_without_fallback_unless_a_branch_is_unpublished(tmp_path, env):
    proc = _run(tmp_path, env=env)

    _assert_failed_without_install(tmp_path, proc)


@pytest.mark.parametrize(
    ("neat_core", "target"),
    [({"ref": "main"}, "core@main:mainsha1"),
     ("feature/core-pinsha1", "core@feature/core:pinsha1")],
    ids=["latest", "exact"],
)
def test_manifest_core_installs_that_artifact(tmp_path, neat_core, target):
    proc = _run(tmp_path, neat_core=neat_core)

    _assert_installed(tmp_path, proc, target)


def test_neat_core_version_overrides_the_manifest(tmp_path):
    proc = _run(tmp_path, neat_core={"ref": "main"},
                args=["--only-install-neat-core", "--neat-core-version", "feature/core-pinsha1"])

    _assert_installed(tmp_path, proc, "core@feature/core:pinsha1")


def test_unpublished_revision_fails_and_removes_an_earlier_record(tmp_path):
    (tmp_path / "deps").mkdir()
    (tmp_path / "deps/neat-core.json").write_text(
        json.dumps({"neat-core": {"ref": "develop", "spec": "devsha1"}}), encoding="utf-8")

    proc = _run(tmp_path, neat_core={"ref": "develop", "spec": "deadbeef"})

    _assert_failed_without_install(tmp_path, proc)


@pytest.mark.parametrize(
    "env",
    [{"FAKE_INSTALL_STATUS": "3"},
     {"FAKE_INSTALL_OUTPUT": "Installation script exited with code 255\n"
                             "Installation completed successfully."},
     {"FAKE_INSTALL_OUTPUT": "No installation script to run."}],
    ids=["sima-cli-fails", "installer-aborts", "no-installer"],
)
def test_core_install_that_does_not_complete_fails(tmp_path, env):
    proc = _run(tmp_path, env=env)

    assert proc.returncode != 0


def test_install_without_a_terminal_completes_when_a_newer_sima_cli_is_published(tmp_path):
    proc = _run(tmp_path, env={"FAKE_UPDATE_AVAILABLE": "1"})

    _assert_installed(tmp_path, proc, "core@develop:devsha1")


def test_only_resolve_records_and_prints_the_target_without_installing(tmp_path):
    proc = _run(tmp_path, neat_core={"ref": "main"}, args=["--only-resolve-neat-core"])

    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == "main-mainsha1\n"
    assert _recorded(tmp_path) == "core@main:mainsha1"
    assert _installed(tmp_path) == []


# What the resolved Core's published metadata says about the platform it targets.
# "version" is the Core release; a "palette" or "board" entry's "version" is the
# platform release spec, in the grammar sima-cli's own compatibility gate accepts.
def _core_metadata(version: str, platform_spec: str | None, platform_type: str = "palette"):
    metadata: dict[str, object] = {"version": version}
    if platform_spec is not None:
        metadata["platforms"] = [{"type": platform_type, "version": platform_spec}]
    return metadata


def test_fallback_to_develop_fails_when_its_core_targets_another_platform(tmp_path):
    proc = _run(tmp_path, env={"NEAT_APPS_DEPENDENCY_BRANCH": "feature/apps-only"},
                metadata={"develop": _core_metadata("0.7.0+develop.devsha1", "3.0.2")})

    _assert_failed_without_install(tmp_path, proc)
    assert "3.0.2" in proc.stderr and "platform-version 3.0.0" in proc.stderr, proc.stderr
    assert "--neat-core-version" in proc.stderr, proc.stderr


def test_fallback_to_develop_names_the_branch_that_has_no_core(tmp_path):
    proc = _run(tmp_path, args=["--only-resolve-neat-core"],
                env={"NEAT_APPS_DEPENDENCY_BRANCH": "feature/apps-only"},
                metadata={"develop": _core_metadata("0.7.0+develop.devsha1", "3.0.2")})

    assert proc.returncode != 0, proc.stdout
    assert "feature/apps-only" in proc.stderr, proc.stderr
    assert _recorded(tmp_path) is None


@pytest.mark.parametrize(
    "metadata",
    [_core_metadata("0.6.2+develop.devsha1", "3.0.0"),
     _core_metadata("0.6.2+develop.devsha1", ">=3.0.0,<3.1"),
     _core_metadata("0.6.2+develop.devsha1", "3.0.0", platform_type="board"),
     _core_metadata("0.6.2+develop.devsha1", None),
     {}],
    ids=["exact", "range", "board-entry", "no-platforms", "no-metadata-fields"],
)
def test_fallback_to_develop_installs_a_core_that_supports_the_pinned_platform(tmp_path, metadata):
    proc = _run(tmp_path, env={"NEAT_APPS_DEPENDENCY_BRANCH": "feature/apps-only"},
                metadata={"develop": metadata})

    _assert_installed(tmp_path, proc, "core@develop:devsha1")


def test_fallback_to_develop_warns_but_installs_when_the_metadata_is_unreadable(tmp_path):
    proc = _run(tmp_path, env={"NEAT_APPS_DEPENDENCY_BRANCH": "feature/apps-only"},
                metadata={"develop": None})

    _assert_installed(tmp_path, proc, "core@develop:devsha1")
    assert "WARNING" in proc.stderr, proc.stderr


@pytest.mark.parametrize(
    ("neat_core", "env", "target"),
    [({"ref": "main"}, {}, "core@main:mainsha1"),
     ("", {"NEAT_APPS_DEPENDENCY_BRANCH": "develop"}, "core@develop:devsha1"),
     ("", {"GITHUB_REF_TYPE": "tag", "GITHUB_REF_NAME": "v0.6.0"}, "core@v0.6.0:relsha1")],
    ids=["manifest-ref", "develop", "tag"],
)
def test_a_core_nobody_fell_back_to_is_installed_whatever_platform_it_targets(
        tmp_path, neat_core, env, target):
    ref = target.removeprefix("core@").rsplit(":", 1)[0]

    proc = _run(tmp_path, neat_core=neat_core, env=env,
                metadata={ref: _core_metadata("0.7.0", "3.0.2")})

    _assert_installed(tmp_path, proc, target)
