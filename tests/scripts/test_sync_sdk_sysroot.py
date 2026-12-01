"""Behavior of scripts/ci/sync-sdk-sysroot.sh.

Fakes stand in for sima-cli, curl, dpkg-deb, sysroot and sudo. A local bare git repository
stands in for Core, and its stub tools/ci/scheduler_sdk_policy.py accepts or rejects the
policy, because the policy checks themselves belong to Core.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import textwrap
from pathlib import Path

import pytest

SYNC = Path(__file__).resolve().parents[2] / "scripts/ci/sync-sdk-sysroot.sh"
REF = "develop"
PIN = "3.0.1~pre9999"
RELEASE = "3.0.1"

STUB_VALIDATOR = """\
import json, os, sys
args = sys.argv[1:]
if "--check-release-sdk" in args:
    sys.exit(1 if os.environ.get("TEST_OTHER_SYSROOT") else 0)
if os.environ.get("TEST_REJECT_POLICY"):
    sys.exit(1)
print(json.loads(args[args.index("--policy-json") + 1])["sysroot-version"])
"""

FAKES = {
    # It answers with the revision it was asked for, or TEST_RESOLVED_SPEC.
    "sima-cli": """\
        target="${@: -1}"
        echo "Environment: host (linux)"
        printf '{"resolved_spec": "%s", "metadata_url": "https://vulcan.test/core/metadata-minimal.json"}\\n' \\
          "${TEST_RESOLVED_SPEC:-${target##*:}}"
        """,
    "curl": 'cp "${TEST_FILES}/${2##*/}" "$4"',
    # The test package holds only the policy file.
    "dpkg-deb": """\
        mkdir -p "$3/usr/share/SimaScheduler"
        cp "$2" "$3/usr/share/SimaScheduler/dependency-policy.json"
        """,
    "sysroot": """\
        case "$1" in
          update) printf '%s' "${@: -1}" > "${TEST_FILES}/updated-to" ;;
          status)
            echo "Sysroot overlay state: active"
            echo "Sysroot overlay revision: ${TEST_REVISION:-$(cat "${TEST_FILES}/updated-to")}" ;;
        esac
        """,
    "sudo": 'exec "$@"',
}


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=test", "-c", "user.email=test@example.invalid",
         "-c", "commit.gpgsign=false", *args],
        check=True, capture_output=True, text=True,
    ).stdout.strip()


@pytest.fixture
def sync(tmp_path):
    """Set up a CI step whose Core ships a Scheduler policy pinned to `version`."""
    work = tmp_path / "core"
    (work / "tools/ci").mkdir(parents=True)
    (work / "tools/ci/scheduler_sdk_policy.py").write_text(STUB_VALIDATOR, encoding="utf-8")
    _git(work, "init", "-q", "-b", REF)
    _git(work, "add", ".")
    _git(work, "commit", "-q", "-m", "core")
    _git(tmp_path, "init", "-q", "--bare", "core.git")
    _git(tmp_path / "core.git", "config", "uploadpack.allowFilter", "true")

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, body in FAKES.items():
        (bin_dir / name).write_text("#!/usr/bin/env bash\n" + textwrap.dedent(body), encoding="utf-8")
        (bin_dir / name).chmod(0o755)
    # The script finds deps/ next to its own scripts/ci/, so the test runs a copy.
    (tmp_path / "scripts/ci").mkdir(parents=True)
    shutil.copy2(SYNC, tmp_path / "scripts/ci/sync-sdk-sysroot.sh")
    (tmp_path / "deps").mkdir()
    (tmp_path / "files").mkdir()
    (tmp_path / "sdk-release").write_text("SDK Version = 3.0.1\neLXr Version = 3.0.1\n", encoding="utf-8")

    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "TMPDIR": str(tmp_path),
        "TEST_FILES": str(tmp_path / "files"),
        "ELXR_SDK_RELEASE_FILE": str(tmp_path / "sdk-release"),
        "SYSROOT": str(tmp_path / "sysroot"),
        # Send the public Core URL to the local bare repository.
        "GIT_CONFIG_COUNT": "1",
        "GIT_CONFIG_KEY_0": f"url.{tmp_path / 'core.git'}.insteadOf",
        "GIT_CONFIG_VALUE_0": "https://github.com/sima-neat/core.git",
    }

    def run(version: str = PIN, checksum: str | None = None, core: str = "", **test_env: str):
        policy = json.dumps({"sysroot-version": version}).encode()
        (tmp_path / "files/simaai-scheduler.deb").write_bytes(policy)
        (tmp_path / "files/metadata-minimal.json").write_text(json.dumps({
            "resources": ["simaai-scheduler.deb"],
            "resources-checksum": {
                "simaai-scheduler.deb": checksum or hashlib.sha256(policy).hexdigest()
            },
        }), encoding="utf-8")
        _git(work, "push", "-q", "--mirror", str(tmp_path / "core.git"))
        # A policy from an earlier run, which a failed run must remove.
        policy_output = tmp_path / "deps/scheduler-sdk-policy.json"
        policy_output.write_text("{}", encoding="utf-8")
        proc = subprocess.run(
            [str(tmp_path / "scripts/ci/sync-sdk-sysroot.sh"),
             core or f"{REF}-{_git(work, 'rev-parse', '--short=12', 'HEAD')}"],
            env={**env, **test_env}, text=True, capture_output=True, check=False,
        )
        written = policy_output.read_bytes() if policy_output.exists() else None
        assert written in (None, policy), written
        return proc.returncode, written is not None, (tmp_path / "files/updated-to").exists()

    run.core = work
    return run


def test_pin_updates_the_sysroot_and_writes_the_policy(sync):
    assert sync(PIN) == (0, True, True)


@pytest.mark.parametrize(("other_sysroot", "expected"), [("", (0, True, False)), ("1", (1, False, False))])
def test_official_release_updates_nothing_and_fails_on_a_different_sysroot(sync, other_sysroot, expected):
    assert sync(RELEASE, TEST_OTHER_SYSROOT=other_sysroot) == expected


@pytest.mark.parametrize(
    ("test_env", "updated"),
    [({"TEST_REJECT_POLICY": "1"}, False), ({"TEST_REVISION": "3.0.1~pre1"}, True)],
)
def test_rejected_policy_or_sysroot_not_at_the_pin_leaves_no_policy(sync, test_env, updated):
    assert sync(PIN, **test_env) == (1, False, updated)


@pytest.mark.parametrize("mismatch", [{"checksum": "0" * 64}, {"TEST_RESOLVED_SPEC": "0123456789ab"}])
def test_wrong_scheduler_checksum_or_core_revision_is_rejected(sync, mismatch):
    assert sync(PIN, **mismatch) == (1, False, False)


def test_commit_of_a_deleted_branch_is_found_through_its_pull_request_head(sync):
    _git(sync.core, "checkout", "-q", "-b", "merged-feature")
    _git(sync.core, "commit", "-q", "--allow-empty", "-m", "feature")
    spec = _git(sync.core, "rev-parse", "HEAD")[:12]
    _git(sync.core, "update-ref", "refs/pull/7/head", "HEAD")
    _git(sync.core, "checkout", "-q", REF)
    _git(sync.core, "branch", "-q", "-D", "merged-feature")

    assert sync(PIN, core=f"merged-feature-{spec}") == (0, True, True)
