"""Exercise SDK package preparation without Docker or package mutations."""

import json
import io
import os
import re
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest
import yaml


APPS_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "missing,operation,status,expected",
    [
        ("", "", 0, ["configure", "build"]),
        # build.sh no longer builds the portal, so a missing npm installs nothing.
        ("npm", "", 0, ["configure", "build"]),
        ("rg", "", 0, ["configure", "update", "install", "build"]),
        ("npm rg", "", 0, ["configure", "update", "install", "build"]),
        ("rg", "configure", 2, ["configure"]),
        ("rg", "update", 100, ["configure", "update"]),
        ("rg", "install", 100, ["configure", "update", "install"]),
    ],
)
def test_sdk_package_operations_precede_build(
    tmp_path, missing, operation, status, expected
):
    workflow = yaml.safe_load(
        (APPS_ROOT / ".github/workflows/vulcan-ci.yml").read_text()
    )
    script = workflow["jobs"]["build"]["with"]["build_command"]
    script = re.sub(r"\$\{\{.*?\}\}", "fixture", script)
    log = tmp_path / "commands.jsonl"
    docker = tmp_path / "docker"
    docker.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "args = sys.argv[1:]\n"
        "if args[0] == 'ps':\n"
        "    print('selected-sdk')\n"
        "elif args[:4] == ['exec', 'selected-sdk', 'bash', '-lc']:\n"
        "    tool = args[4].split()[2]\n"
        "    sys.exit(int(tool in os.environ['MISSING_TOOLS'].split()))\n"
        "elif args[0] == 'exec' and 'selected-sdk' in args:\n"
        "    with open(os.environ['COMMAND_LOG'], 'a') as stream:\n"
        "        stream.write(json.dumps(['build']) + '\\n')\n"
        "else:\n"
        "    raise AssertionError(args)\n"
    )
    docker.chmod(0o755)
    helper = tmp_path / "sdk-package"
    helper.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "args = sys.argv[1:]\n"
        "assert args[0] == 'selected-sdk', args\n"
        "with open(os.environ['COMMAND_LOG'], 'a') as stream:\n"
        "    stream.write(json.dumps(args[1:]) + '\\n')\n"
        "if args[1] == os.environ['FAIL_OPERATION']:\n"
        "    print('fixture package failure', file=sys.stderr)\n"
        "    sys.exit(int(os.environ['FAIL_STATUS']))\n"
    )
    helper.chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{tmp_path}:/usr/bin:/bin",
        "SDK_PACKAGE_HELPER": str(helper),
        "COMMAND_LOG": str(log),
        "MISSING_TOOLS": missing,
        "FAIL_OPERATION": operation,
        "FAIL_STATUS": str(status),
    }
    env.pop("GITHUB_WORKSPACE", None)
    result = subprocess.run(
        ["/bin/bash", "-c", script], env=env, text=True, capture_output=True
    )
    assert result.returncode == status, result.stderr
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    assert [call[0] for call in calls] == expected
    if "install" in expected:
        assert calls[2] == ["install", "-y", "--no-install-recommends", "ripgrep"]
    if status:
        assert "fixture package failure" in result.stderr


@pytest.mark.parametrize(
    "broken",
    [None, "missing-policy", "fifteen-scene-images", "no-goldfish", "missing-container-image"],
)
def test_build_artifact_has_one_root_and_resolver_policy(tmp_path, broken):
    workflow = yaml.safe_load(
        (APPS_ROOT / ".github/workflows/vulcan-ci.yml").read_text()
    )
    build = workflow["jobs"]["build"]["with"]
    # The shared uploader prefixes artifact_path once, so it must be one root.
    assert build["artifact_path"] == "_vulcan-build-artifacts"
    runtime_name = "neat-apps-fixture.tar.gz"
    (tmp_path / runtime_name).write_bytes(b"runtime fixture")
    scene_count = 15 if broken == "fifteen-scene-images" else 16
    test_members = [
        "neat-apps-tests/tests/test.sh",
        *(f"neat-apps-tests/assets/datasets/scenes/{i}.jpg" for i in range(scene_count)),
    ]
    if broken != "no-goldfish":
        test_members.append("neat-apps-tests/assets/datasets/goldfish/goldfish.jpg")
    with tarfile.open(tmp_path / "neat-apps-tests.tar.gz", "w:gz") as archive:
        for name in test_members:
            member = tarfile.TarInfo(name)
            member.size = 4
            archive.addfile(member, io.BytesIO(b"test"))
    policy = tmp_path / "deps/scheduler-sdk-policy.json"
    policy.parent.mkdir()
    if broken != "missing-policy":
        policy.write_text('{"elxr_version":"3.0.0_master_B2499"}\n')
    # Archive-content validation has its own tests; exercise staging here.
    validator = tmp_path / "scripts/ci/validate_apps_runtime_archive.sh"
    validator.parent.mkdir(parents=True)
    validator.write_text("#!/bin/sh\nexit 0\n")
    validator.chmod(0o755)
    # The container images: one per row of the Docker example's app table.
    table = tmp_path / "examples/docker/parallel-apps/src/common/parallel-apps.sh"
    table.parent.mkdir(parents=True)
    table.write_text("#!/bin/sh\nprintf 'neat-a a/a\\nneat-b b/b\\n'\n")
    (tmp_path / "_container-images").mkdir()
    for name in ("neat-a", "neat-b"):
        if not (broken == "missing-container-image" and name == "neat-b"):
            (tmp_path / "_container-images" / f"{name}.tar").write_bytes(b"image")
    result = subprocess.run(
        [shutil.which("bash"), "-c", build["post_build_command"]],
        cwd=tmp_path, text=True, capture_output=True,
    )
    staged = tmp_path / build["artifact_path"]
    if broken:
        assert result.returncode != 0
        assert not staged.exists()
        if broken == "fifteen-scene-images":
            assert "expected 16 scene test images, found 15" in result.stderr
        if broken == "no-goldfish":
            assert "goldfish.jpg" in result.stderr
        if broken == "missing-container-image":
            assert "no container image for neat-b" in result.stderr
        return
    assert result.returncode == 0, result.stderr
    resolver_path = workflow["jobs"]["resolve-test-runner"]["with"]["manifest_path"]
    assert (staged / resolver_path).read_bytes() == policy.read_bytes()
    assert sorted(str(p.relative_to(staged)) for p in staged.rglob("*") if p.is_file()) == [
        "containers/neat-a.tar", "containers/neat-b.tar", "deps/scheduler-sdk-policy.json",
        runtime_name, "neat-apps-tests.tar.gz",
    ]
    assert (staged / runtime_name).read_bytes() == (tmp_path / runtime_name).read_bytes()
