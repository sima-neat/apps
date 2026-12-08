"""Host-side behavior of the PCIe job's scripts in scripts/ci/pcie, with fake system tools."""

from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import time
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
PCIE = ROOT / "scripts/ci/pcie"
NEEDED = 8 << 20
PASSWORD = "host-secret"

# Every fake logs the command line of itself and each ancestor up to pytest, so the log shows
# every argv a password could leak into.
PRELUDE = """#!/usr/bin/env bash
set -euo pipefail
pid=$$
while [[ "${pid}" -gt 1 && "${pid}" != "${FAKE_STOP_PID}" ]]; do
  printf 'cmdline %s: %s\\n' "${pid}" "$(tr '\\0' ' ' </proc/${pid}/cmdline)" >>"${FAKE_LOG}"
  stat="$(</proc/${pid}/stat)" || break
  read -r _ pid _ <<<"${stat##*) }"
done
need_root() {
  [[ "${FAKE_ROOT:-}" == 1 ]] || { echo "$1: permission denied" >&2; exit 1; }
}
"""

FAKES = {
    # Reports every package installed except those listed in FAKE_MISSING.
    "dpkg-query": """
package="${*: -1}"
grep -qx -- "${package}" "${FAKE_MISSING}" && exit 1
printf 'install ok installed'
""",
    "dpkg": """
need_root dpkg
echo "run: dpkg $*" >>"${FAKE_LOG}"
""",
    # Records each run, writes the install's arguments to FAKE_INSTALL, and marks its packages
    # installed.
    "apt-get": """
need_root apt-get
echo "run: apt-get $*" >>"${FAKE_LOG}"
if [[ " $* " == *" install "* ]]; then
  printf '%s\\n' "$@" >"${FAKE_INSTALL}"
  for package in "$@"; do
    sed -i "/^${package}\\$/d" "${FAKE_MISSING}"
  done
fi
""",
    # Reads and writes net.core.rmem_max in FAKE_RMEM, and records each write.
    "sysctl": """
case "$1" in
  -n) cat "${FAKE_RMEM}" ;;
  -w) need_root sysctl; echo "run: sysctl $2" >>"${FAKE_LOG}"; echo "${2#*=}" >"${FAKE_RMEM}" ;;
esac
""",
    # Asks for the password on stdin, as sudo -S does, and runs the command as root.
    "sudo": """
password=0
while [[ "$1" == -* ]]; do
  case "$1" in
    -n) exit 1 ;;
    -S) password=1; shift ;;
    -p) shift 2 ;;
    *) shift ;;
  esac
done
[[ "${password}" == 1 ]] || { echo "sudo: a password is required" >&2; exit 1; }
IFS= read -r line
[[ "${line}" == "${FAKE_PASSWORD}" ]] || { echo "sudo: wrong password" >&2; exit 1; }
export FAKE_ROOT=1
exec "$@"
""",
    "gst-inspect-1.0": "exit 0\n",
}


@pytest.fixture
def host(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, body in FAKES.items():
        tool = bin_dir / name
        tool.write_text(PRELUDE + body)
        tool.chmod(0o755)
    # A bracket in the job folder must not break the pattern that finds the job's programs.
    job = tmp_path / "job[1]"
    job.mkdir()
    (tmp_path / "missing").write_text("")
    (tmp_path / "rmem").write_text("212992\n")
    (tmp_path / "log").write_text("")
    (tmp_path / "os-release").write_text('ID=ubuntu\nVERSION_ID="24.04"\n')
    env = {
        "PATH": f"{bin_dir}:/usr/bin:/bin",
        "HOME": str(tmp_path),
        "SIMANEAT_APPS_PCIE_CARD_HOST": "card.invalid",
        "APPS_PCIE_JOB_DIR": str(job),
        "APPS_PCIE_JOB_ID": "1",
        "APPS_PCIE_HOST_SUDO_PASSWORD": PASSWORD,
        "APPS_PCIE_HOST_DEVICE": str(tmp_path / "sima_mla_c0"),
        "APPS_PCIE_COLO_CONFIG": str(tmp_path / "colo-services.json"),
        "APPS_PCIE_OS_RELEASE": str(tmp_path / "os-release"),
        "FAKE_MISSING": str(tmp_path / "missing"),
        "FAKE_RMEM": str(tmp_path / "rmem"),
        "FAKE_LOG": str(tmp_path / "log"),
        "FAKE_INSTALL": str(tmp_path / "install-args"),
        "FAKE_PASSWORD": PASSWORD,
        "FAKE_STOP_PID": str(os.getpid()),
    }
    return tmp_path, env


def run(env, command, timeout=60):
    return subprocess.run(
        ["bash", "-c", command], env=env, capture_output=True, text=True, timeout=timeout
    )


def runs(tmp_path):
    return [line[len("run: "):] for line in (tmp_path / "log").read_text().splitlines() if line.startswith("run: ")]


def reported_missing(check):
    match = re.search(r"missing host packages: (.*)", check.stderr)
    return set(match.group(1).split()) if match else set()


def installed_packages(tmp_path):
    args = (tmp_path / "install-args").read_text().split("\n")
    packages, skip = set(), False
    for arg in args:
        if skip:
            skip = False
        elif arg == "-o":
            skip = True
        elif arg and not arg.startswith("-") and arg != "install":
            packages.add(arg)
    return packages


def test_install_step_installs_what_the_host_check_reports_missing(host):
    tmp_path, env = host
    (tmp_path / "missing").write_text("libyaml-cpp-dev\nffmpeg\nnot-a-host-package\n")

    before = run(env, f"{PCIE}/check_host.sh")
    assert before.returncode == 1
    assert reported_missing(before) == {"libyaml-cpp-dev", "ffmpeg"}

    installed = run(env, f"{PCIE}/install_host_prereqs.sh")
    assert installed.returncode == 0, installed.stderr
    assert installed_packages(tmp_path) == reported_missing(before)
    commands = runs(tmp_path)
    assert commands[0] == "dpkg --configure -a"
    assert [c.split()[0:2] for c in commands[1:3]] == [["apt-get", "update"], ["apt-get", "-o"]]
    assert int((tmp_path / "rmem").read_text()) == NEEDED
    assert PASSWORD not in (tmp_path / "log").read_text()

    after = run(env, f"{PCIE}/check_host.sh")
    assert reported_missing(after) == set()
    assert "rmem_max" not in after.stderr

    (tmp_path / "log").write_text("")
    again = run(env, f"{PCIE}/install_host_prereqs.sh")
    assert again.returncode == 0, again.stderr
    assert runs(tmp_path) == []


@pytest.mark.parametrize(
    ("current", "expected"),
    [(212992, NEEDED), (NEEDED, NEEDED), (NEEDED * 4, NEEDED * 4)],
)
def test_rmem_max_is_raised_when_lower_and_never_lowered(host, current, expected):
    tmp_path, env = host
    (tmp_path / "rmem").write_text(f"{current}\n")
    result = run(env, f"source {PCIE}/common.sh; raise_rmem_max")
    assert result.returncode == 0, result.stderr
    assert int((tmp_path / "rmem").read_text()) == expected
    assert runs(tmp_path) == ([f"sysctl net.core.rmem_max={NEEDED}"] if current < NEEDED else [])
    assert PASSWORD not in (tmp_path / "log").read_text()


def supported_distro():
    try:
        release = dict(
            line.split("=", 1) for line in Path("/etc/os-release").read_text().splitlines() if "=" in line
        )
    except OSError:
        return False
    return release.get("ID") == "ubuntu" and release.get("VERSION_ID", "").strip('"') in {"22.04", "24.04"}


needs_ubuntu = pytest.mark.skipif(
    not supported_distro(), reason="the PCIe scripts run on Ubuntu 22.04 and 24.04 only"
)


@needs_ubuntu
def test_host_check_names_the_colo_config_the_host_lacks(host):
    tmp_path, env = host
    (tmp_path / "rmem").write_text(f"{NEEDED}\n")
    missing = run(env, f"{PCIE}/check_host.sh")
    assert missing.returncode == 1
    assert f"the Colo step reads {tmp_path / 'colo-services.json'}, which this host does not have" in missing.stderr

    (tmp_path / "colo-services.json").write_text("{}")
    present = run(env, f"{PCIE}/check_host.sh")
    assert present.returncode == 1
    assert "colo-services.json" not in present.stderr
    assert "the Colo step exports nothing unless all four stream groups resolve" in present.stderr


def hold_device(tmp_path, folder, ignore_int=False):
    """Starts a copy of sleep from the folder, holding the fake device open."""
    folder.mkdir(parents=True, exist_ok=True)
    program = folder / "sleep"
    shutil.copy(shutil.which("sleep"), program)
    device = tmp_path / "sima_mla_c0"
    device.touch()
    with device.open() as handle:
        return subprocess.Popen(
            [str(program), "300"],
            stdin=handle,
            preexec_fn=(lambda: signal.signal(signal.SIGINT, signal.SIG_IGN)) if ignore_int else None,
        )


def wait_for_holders(tmp_path, count):
    deadline = time.monotonic() + 10
    while len(subprocess.run(["fuser", str(tmp_path / "sima_mla_c0")], capture_output=True, text=True).stdout.split()) < count:
        assert time.monotonic() < deadline, "the holders did not open the device"
        time.sleep(0.1)


def left_running(result):
    return {
        int(pid)
        for pid in re.findall(r"held by a program this job did not start, left running: +(\d+)", result.stderr)
    }


@pytest.mark.parametrize("ignore_int", [False, True], ids=["stops-on-int", "ignores-int"])
def test_stop_host_programs_stops_only_the_job_programs(host, ignore_int):
    tmp_path, env = host
    ours = hold_device(tmp_path, Path(env["APPS_PCIE_JOB_DIR"]) / "build", ignore_int)
    other = hold_device(tmp_path, tmp_path / "other")
    try:
        wait_for_holders(tmp_path, 2)
        result = run(env, f"source {PCIE}/common.sh; stop_host_programs")
        assert result.returncode == 0, result.stderr
        assert ours.wait(timeout=15) is not None
        assert other.poll() is None
        assert left_running(result) == {other.pid}
        dirty = "DIRTY: an Apps host program did not stop after SIGINT and was killed"
        assert (dirty in result.stdout.splitlines()) == ignore_int
        assert PASSWORD not in (tmp_path / "log").read_text()
    finally:
        for process in (ours, other):
            process.kill()
            process.wait()


def test_pcie_workflow_installs_host_prerequisites_before_the_host_check():
    workflow = yaml.load((ROOT / ".github/workflows/vulcan-ci.yml").read_text(), Loader=yaml.BaseLoader)
    steps = [step.get("name") for step in workflow["jobs"]["test-pcie-host"]["steps"]]
    order = [
        "Install the host prerequisites",
        "Check the PCIe host",
        "Prepare the card",
        "Run the PCIe host tests",
        "Release the card",
    ]
    assert [steps.index(name) for name in order] == sorted(steps.index(name) for name in order)
