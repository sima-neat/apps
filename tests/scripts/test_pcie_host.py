"""Host-side behavior of the PCIe job's scripts in scripts/ci/pcie, with fake system tools."""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
PCIE = ROOT / "scripts/ci/pcie"
NEEDED = 8 << 20

FAKES = {
    # Reports every package installed except those listed in FAKE_MISSING.
    "dpkg-query": """
package="${*: -1}"
grep -qx -- "${package}" "${FAKE_MISSING}" && exit 1
printf 'install ok installed'
""",
    # Records each install and marks its packages installed.
    "apt-get": """
echo "apt-get $*" >>"${FAKE_LOG}"
if [[ " $* " == *" install "* ]]; then
  for package in "$@"; do
    sed -i "/^${package}\\$/d" "${FAKE_MISSING}"
  done
fi
""",
    # Reads and writes net.core.rmem_max in FAKE_RMEM, and records each write.
    "sysctl": """
case "$1" in
  -n) cat "${FAKE_RMEM}" ;;
  -w) echo "sysctl $2" >>"${FAKE_LOG}"; echo "${2#*=}" >"${FAKE_RMEM}" ;;
esac
""",
    # Asks for a password: takes it from stdin, and records its own command line.
    "sudo": """
echo "sudo $*" >>"${FAKE_LOG}"
password=0
while [[ "$1" == -* ]]; do
  case "$1" in
    -n) exit 1 ;;
    -S) password=1; shift ;;
    -p) shift 2 ;;
    *) shift ;;
  esac
done
if [[ "${password}" == 1 ]]; then
  IFS= read -r line
  [[ "${line}" == "${FAKE_PASSWORD}" ]] || exit 1
fi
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
        tool.write_text("#!/usr/bin/env bash\nset -euo pipefail\n" + body)
        tool.chmod(0o755)
    job = tmp_path / "job"
    job.mkdir()
    (tmp_path / "missing").write_text("")
    (tmp_path / "rmem").write_text("212992\n")
    (tmp_path / "log").write_text("")
    env = {
        "PATH": f"{bin_dir}:/usr/bin:/bin",
        "HOME": str(tmp_path),
        "SIMANEAT_APPS_PCIE_CARD_HOST": "card.invalid",
        "APPS_PCIE_JOB_DIR": str(job),
        "APPS_PCIE_JOB_ID": "1",
        "APPS_PCIE_HOST_SUDO_PASSWORD": "host-secret",
        "APPS_PCIE_HOST_DEVICE": str(tmp_path / "sima_mla_c0"),
        "APPS_PCIE_COLO_CONFIG": str(tmp_path / "colo-services.json"),
        "FAKE_MISSING": str(tmp_path / "missing"),
        "FAKE_RMEM": str(tmp_path / "rmem"),
        "FAKE_LOG": str(tmp_path / "log"),
        "FAKE_PASSWORD": "host-secret",
    }
    return tmp_path, env


def run(env, command, timeout=60):
    return subprocess.run(
        ["bash", "-c", command], env=env, capture_output=True, text=True, timeout=timeout
    )


def host_packages(env):
    listed = run(env, f'source {PCIE}/common.sh; printf "%s\\n" "${{HOST_PACKAGES[@]}}"')
    assert listed.returncode == 0, listed.stderr
    return listed.stdout.split()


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
def test_install_step_installs_what_the_host_check_reports_missing(host):
    tmp_path, env = host
    packages = host_packages(env)
    assert {"libyaml-cpp-dev", "ffmpeg", "psmisc"} <= set(packages)
    (tmp_path / "missing").write_text("libyaml-cpp-dev\nffmpeg\nnot-a-host-package\n")
    (tmp_path / "rmem").write_text(f"{NEEDED}\n")

    before = run(env, f"{PCIE}/check_host.sh")
    assert before.returncode == 1
    assert "missing host packages: libyaml-cpp-dev ffmpeg\n" in before.stderr

    installed = run(env, f"{PCIE}/install_host_prereqs.sh")
    assert installed.returncode == 0, installed.stderr
    log = (tmp_path / "log").read_text()
    installs = [line for line in log.splitlines() if line.startswith("apt-get") and " install " in line]
    assert installs == [
        "apt-get -o DPkg::Lock::Timeout=300 install -y --no-install-recommends libyaml-cpp-dev ffmpeg"
    ]
    assert "DEBIAN_FRONTEND=noninteractive" in log
    assert "host-secret" not in log

    after = run(env, f"{PCIE}/check_host.sh")
    assert "missing host packages" not in after.stderr

    (tmp_path / "log").write_text("")
    again = run(env, f"{PCIE}/install_host_prereqs.sh")
    assert again.returncode == 0, again.stderr
    assert "apt-get" not in (tmp_path / "log").read_text()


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
    writes = [line for line in (tmp_path / "log").read_text().splitlines() if line.startswith("sysctl")]
    assert writes == ([f"sysctl net.core.rmem_max={NEEDED}"] if current < NEEDED else [])
    assert "host-secret" not in (tmp_path / "log").read_text()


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


def test_release_host_device_stops_only_the_job_programs_that_hold_it(host):
    if not shutil.which("fuser"):
        pytest.skip("fuser (psmisc) is not installed")
    tmp_path, env = host
    device = tmp_path / "sima_mla_c0"
    device.write_text("")
    holders = {}
    for name, folder in (("ours", tmp_path / "job/build"), ("other", tmp_path / "other")):
        folder.mkdir(parents=True)
        program = folder / "sleep"
        shutil.copy(shutil.which("sleep"), program)
        with device.open() as handle:
            holders[name] = subprocess.Popen([str(program), "300"], stdin=handle)
    try:
        deadline = time.monotonic() + 10
        while len(subprocess.run(["fuser", str(device)], capture_output=True, text=True).stdout.split()) < 2:
            assert time.monotonic() < deadline, "the holders did not open the device"
            time.sleep(0.1)

        result = run(env, f"source {PCIE}/common.sh; release_host_device")
        assert result.returncode == 0, result.stderr
        assert holders["ours"].wait(timeout=15) is not None
        assert holders["other"].poll() is None
        assert str(holders["other"].pid) in result.stderr
        assert f"{device} is held by a program this job did not start, left running" in result.stderr
        assert str(holders["ours"].pid) not in result.stderr
    finally:
        for process in holders.values():
            process.kill()
            process.wait()


def test_pcie_job_cleans_the_host_device_before_the_install_and_the_tests():
    for script in ("prepare_card.sh", "run_pcie_host_tests.sh", "release_card.sh"):
        assert "release_host_device\n" in (PCIE / script).read_text(), script
    tests = (PCIE / "run_pcie_host_tests.sh").read_text()
    assert tests.index("stop_card_programs") < tests.index("ctest --test-dir")
    assert "packages=(" not in (PCIE / "check_host.sh").read_text()
    assert "missing_host_packages" in (PCIE / "check_host.sh").read_text()


def test_pcie_workflow_installs_host_prerequisites_before_the_host_check():
    workflow = yaml.load((ROOT / ".github/workflows/vulcan-ci.yml").read_text(), Loader=yaml.BaseLoader)
    job = workflow["jobs"]["test-pcie-host"]
    steps = [step.get("name") for step in job["steps"]]
    install = job["steps"][steps.index("Install the host prerequisites")]
    assert install["run"] == "scripts/ci/pcie/install_host_prereqs.sh"
    assert install["env"]["APPS_PCIE_HOST_SUDO_PASSWORD"] == "${{ secrets.PCIEHOST_SUDO_PASSWORD }}"
    assert (
        steps.index("Set up Colo media fixtures")
        < steps.index("Install the host prerequisites")
        < steps.index("Check the PCIe host")
        < steps.index("Prepare the card")
    )
    colo = job["steps"][steps.index("Set up Colo media fixtures")]
    assert colo["with"]["config-path"] == "${{ env.APPS_PCIE_COLO_CONFIG }}"
    assert job["env"]["APPS_PCIE_COLO_CONFIG"] == "/etc/colo-services.json"
    limits = sum(int(step.get("timeout-minutes", 0)) for step in job["steps"])
    assert limits <= int(job["timeout-minutes"])
