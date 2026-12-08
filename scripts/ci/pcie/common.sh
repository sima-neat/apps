#!/usr/bin/env bash
# Settings and helpers the PCIe host-and-card job scripts source. The workflow sets the card's
# address and the job folders. Every call to the card has a time limit, so no step can hang.
# shellcheck disable=SC2034 # The scripts that source this file read these settings.

APPS_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
# shellcheck source=scripts/ci/runtime_candidate.sh
source "${APPS_ROOT}/scripts/ci/runtime_candidate.sh"
# The e2e test reads the same variable.
CARD_HOST="${SIMANEAT_APPS_PCIE_CARD_HOST:?names the SSH address of the card}"
# The user the e2e test (kCardUser) and run.sh log in as.
CARD_USER=sima
# The key the PCIe host package's installer provisions, which run.sh and the e2e test use.
CARD_KEY="${HOME}/.ssh/sima_neat_pcie_ed25519"
JOB_DIR="${APPS_PCIE_JOB_DIR:?names the job folder on the host}"
export TMPDIR="${JOB_DIR}/tmp"
mkdir -p "${TMPDIR}"
# Relative to the card user's home. Every job's folder sits under one parent the job clears.
CARD_JOBS_DIR="tmp/apps-pcie-ci"
CARD_JOB_DIR="${CARD_JOBS_DIR}/${APPS_PCIE_JOB_ID:?names this job}"
CARD_READY_TIMEOUT="${APPS_PCIE_CARD_READY_TIMEOUT:-300}"
CARD_PASSWORD="${APPS_PCIE_CARD_PASSWORD:-}"
HOST_SUDO_PASSWORD="${APPS_PCIE_HOST_SUDO_PASSWORD:-}"
# Any Apps card program, whichever bundle it was started from.
CARD_PROGRAM_PATTERN='[p]rebuilt-apps/examples/.*/src/cpp/pre-built/'
# The messages sima-cli prints when a package's installer finishes, and when it fails.
SIMA_CLI_SUCCESS="Installation completed successfully."
SIMA_CLI_FAILURE="Installation script exited"
# Reads the sudo password from the first line of a script's stdin.
SUDO_READ='IFS= read -r SUDO_PASSWORD; export SUDO_PASSWORD'
# The example README's host prerequisites and this job's tools, on Ubuntu 22.04 and 24.04. The
# PCIe host package brings the GStreamer and JSON development packages.
HOST_PACKAGES=(cmake g++ libyaml-cpp-dev gstreamer1.0-tools ffmpeg python3-yaml openssh-client psmisc)
# The e2e test asks for an 8 MiB video receive buffer, and Linux caps it at rmem_max.
RMEM_MAX_NEEDED=$((8 << 20))
# The card's device on the host. Core's PCIe programs open it too.
HOST_DEVICE="${APPS_PCIE_HOST_DEVICE:-/dev/sima_mla_c0}"
OS_RELEASE="${APPS_PCIE_OS_RELEASE:-/etc/os-release}"
# The file the Colo step reads. Without it the step exports no stream.
COLO_CONFIG="${APPS_PCIE_COLO_CONFIG:-/etc/colo-services.json}"

die() {
  echo "ERROR: $*" >&2
  exit 1
}

ssh_options() {
  printf '%s\n' -i "${CARD_KEY}" -o BatchMode=yes -o IdentitiesOnly=yes -o ConnectTimeout=10 \
    -o ServerAliveInterval=10 -o ServerAliveCountMax=3 -o StrictHostKeyChecking=accept-new
}

# card <seconds> <command>: runs a command on the card, killed after the given time.
card() {
  local seconds="$1"
  shift
  local options
  mapfile -t options < <(ssh_options)
  timeout --kill-after=10 "${seconds}" ssh "${options[@]}" "${CARD_USER}@${CARD_HOST}" "$@"
}

# Wraps the script on stdin so that a sudo first on PATH answers with SUDO_PASSWORD, for the
# script and every installer it runs. Braces make bash read the whole script before it runs.
sudo_script() {
  cat <<'PRELUDE'
{
set -euo pipefail
SUDO_BIN="$(mktemp -d)"
trap 'rm -rf "${SUDO_BIN}"' EXIT
cat >"${SUDO_BIN}/sudo" <<'SUDO'
#!/usr/bin/env bash
PATH="${PATH//"$(dirname "$0")":/}"
if sudo -n true 2>/dev/null || [[ -z "${SUDO_PASSWORD:-}" ]]; then
  exec sudo "$@"
fi
printf '%s\n' "${SUDO_PASSWORD}" | sudo -S -p '' "$@"
SUDO
chmod 0700 "${SUDO_BIN}/sudo"
export PATH="${SUDO_BIN}:${PATH}"
PRELUDE
  cat
  printf '\n}\n'
}

# card_script <seconds> [name=value...] < script: runs a bash script on the card, where sudo
# answers with the card password. The password travels on stdin, never in a command line.
card_script() {
  local seconds="$1"
  shift
  local remote="${SUDO_READ}" assignment
  for assignment in "$@"; do
    remote+="; export $(printf '%q' "${assignment}")"
  done
  { printf '%s\n' "${CARD_PASSWORD}"; sudo_script; } | card "${seconds}" "${remote}; exec bash -s"
}

# host_script <seconds> < script: runs a bash script on the host, where sudo answers with the
# host's sudo password.
host_script() {
  { printf '%s\n' "${HOST_SUDO_PASSWORD}"; sudo_script; } |
    timeout --kill-after=10 "$1" bash -c "${SUDO_READ}; exec bash -s"
}

card_upload() {
  local seconds="$1" source="$2" destination="$3"
  local options
  mapfile -t options < <(ssh_options)
  timeout --kill-after=10 "${seconds}" scp -q "${options[@]}" "${source}" \
    "${CARD_USER}@${CARD_HOST}:${destination}"
}

card_home() {
  # shellcheck disable=SC2016 # HOME expands on the card.
  card 30 'printf %s "${HOME}"'
}

boot_id() {
  card 30 cat /proc/sys/kernel/random/boot_id
}

# Reboots the card and waits until it answers with a new boot ID.
reboot_card() {
  local old_boot_id new_boot_id
  old_boot_id="$(boot_id)" || die "card ${CARD_HOST} does not answer SSH"
  echo "Rebooting the card."
  card_script 30 <<'REBOOT' || true
sudo systemctl reboot
REBOOT
  local deadline=$((SECONDS + CARD_READY_TIMEOUT))
  until new_boot_id="$(boot_id 2>/dev/null)" && [[ "${new_boot_id}" != "${old_boot_id}" ]]; do
    [[ "${SECONDS}" -lt "${deadline}" ]] ||
      die "card ${CARD_HOST} did not come back from its reboot within ${CARD_READY_TIMEOUT} s"
    sleep 10
  done
  echo "Card rebooted."
}

# Stops Apps card programs as run.sh does and Core's queue pipelines as Core's cleanup does.
# Prints "DIRTY: <reason>" for each unclean stop in this boot, and removes older markers.
stop_card_programs() {
  card_script 120 "PATTERN=${CARD_PROGRAM_PATTERN}" <<'STOP' ||
boot_id="$(cat /proc/sys/kernel/random/boot_id)"
if pkill -INT -f "${PATTERN}"; then
  for _ in $(seq 30); do
    pgrep -f "${PATTERN}" >/dev/null || break
    sleep 1
  done
  if pkill -KILL -f "${PATTERN}"; then
    echo "DIRTY: an Apps card program did not stop after SIGINT and was killed"
  fi
fi
queue='[p]cie-pipeline-builder.*--queue'
if pkill -f "${queue}"; then
  sleep 1
  pkill -KILL -f "${queue}" || true
fi
rm -f /run/sima-neat/pcie/q*.pid /run/sima-neat/pcie/q*.status /tmp/q*-card.gst.log 2>/dev/null || true
if [[ -d tmp ]]; then
  find tmp -maxdepth 2 -name card.dirty | while IFS= read -r marker; do
    if grep -qx "boot_id=${boot_id}" "${marker}"; then
      echo "DIRTY: ${marker}: $(head -n1 "${marker}")"
    else
      rm -f "${marker}"
    fi
  done
fi
STOP
    die "card ${CARD_HOST} does not answer SSH, so the job cannot clean it"
}

# reboot_if_dirty <stop output>: prints its DIRTY lines and reboots the card when it has any.
reboot_if_dirty() {
  if grep '^DIRTY:' <<<"$1"; then
    reboot_card
  fi
}

# Prints each package of HOST_PACKAGES the host does not have installed.
missing_host_packages() {
  local package
  for package in "${HOST_PACKAGES[@]}"; do
    if [[ "$(dpkg-query -W -f='${Status}' "${package}" 2>/dev/null)" != *" ok installed" ]]; then
      printf '%s\n' "${package}"
    fi
  done
}

# Installs the packages missing_host_packages prints.
install_host_packages() {
  local missing
  mapfile -t missing < <(missing_host_packages)
  if [[ "${#missing[@]}" -eq 0 ]]; then
    echo "The host has every package the job needs."
    return 0
  fi
  echo "Installing ${missing[*]} on the host."
  {
    dpkg_repair
    printf 'packages=('
    printf ' %q' "${missing[@]}"
    printf ' )\n'
    cat <<'APT'
# DPkg::Lock::Timeout covers only the dpkg lock. fuser may come with this install, so the wait
# for the lists and archives locks reads the kernel's lock table.
for _ in $(seq 150); do
  held=0
  for lock in /var/lib/dpkg/lock-frontend /var/lib/apt/lists/lock /var/cache/apt/archives/lock; do
    inode="$(stat -c %i "${lock}" 2>/dev/null)" || continue
    if grep -Eq " [0-9a-f]+:[0-9a-f]+:${inode} " /proc/locks; then
      held=1
    fi
  done
  [[ "${held}" -eq 1 ]] || break
  sleep 2
done
sudo apt-get update ||
  echo "WARNING: apt-get update failed, so the install uses the package lists the host has." >&2
if ! sudo env DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=300 \
  -o Dpkg::Options::=--force-confdef -o Dpkg::Options::=--force-confold \
  install -y --no-install-recommends "${packages[@]}"; then
  if [[ " ${packages[*]} " == *" ffmpeg "* ]] && ! apt-cache show ffmpeg >/dev/null 2>&1; then
    echo "ERROR: apt cannot find ffmpeg, which comes from Ubuntu's universe component: enable universe in the host's apt sources." >&2
  fi
  exit 1
fi
APT
  } | host_script 900
}

# Raises net.core.rmem_max to RMEM_MAX_NEEDED until the host reboots, and never lowers it.
raise_rmem_max() {
  local current
  current="$(sysctl -n net.core.rmem_max)"
  if [[ "${current}" -ge "${RMEM_MAX_NEEDED}" ]]; then
    echo "net.core.rmem_max is ${current}, at least ${RMEM_MAX_NEEDED}."
    return 0
  fi
  echo "Raising net.core.rmem_max from ${current} to ${RMEM_MAX_NEEDED}."
  printf 'sudo sysctl -w net.core.rmem_max=%d\n' "${RMEM_MAX_NEEDED}" | host_script 30
}

# Prints the PIDs of the runner user's programs whose command line names the job folder.
job_host_pids() {
  local pattern
  pattern="$(printf '%s' "${JOB_DIR}/" | sed 's/[][\\.^$*+?(){}|]/\\&/g')"
  pgrep -u "$(id -u)" -f -- "${pattern}" || true
}

# alive <pid...>: prints the PIDs that still run. A zombie has exited.
alive() {
  local pid state
  for pid in "$@"; do
    if state="$(ps -o stat= -p "${pid}")" && [[ "${state}" != Z* ]]; then
      printf '%s\n' "${pid}"
    fi
  done
}

# Stops the job folder's programs, prints a DIRTY line when one needed SIGKILL, and names every
# other holder of the card's device as root sees them, leaving them running.
stop_host_programs() {
  local pids left signal _ holders pid
  mapfile -t pids < <(job_host_pids)
  left=("${pids[@]}")
  for signal in INT KILL; do
    [[ "${#left[@]}" -gt 0 ]] || break
    [[ "${signal}" == INT ]] || echo "DIRTY: an Apps host program did not stop after SIGINT and was killed"
    kill "-${signal}" "${left[@]}" 2>/dev/null || true
    for _ in $(seq 10); do
      mapfile -t left < <(alive "${left[@]}")
      [[ "${#left[@]}" -gt 0 ]] || break
      sleep 1
    done
  done
  for pid in "${left[@]}"; do
    echo "WARNING: an Apps host program did not stop after SIGKILL: $(ps -o pid=,user=,args= -p "${pid}" || echo "${pid}")" >&2
  done

  [[ -e "${HOST_DEVICE}" ]] || return 0
  # Root may lack ptrace rights in a container, so the user's own view joins root's.
  holders="$(printf 'sudo fuser %q 2>/dev/null; fuser %q 2>/dev/null; true\n' \
    "${HOST_DEVICE}" "${HOST_DEVICE}" | host_script 30)" || true
  # shellcheck disable=SC2086 # Splits fuser's PIDs.
  for pid in $(printf '%s\n' ${holders} | sort -un); do
    [[ " ${pids[*]} " != *" ${pid} "* ]] || continue
    echo "WARNING: ${HOST_DEVICE} is held by a program this job did not start, left running: $(ps -o pid=,user=,args= -p "${pid}" || echo "${pid}")" >&2
  done
}

# Stops what an earlier job left on the host and the card, and reboots the card after an
# unclean stop.
clean_host_and_card() {
  local host card
  host="$(stop_host_programs)"
  card="$(stop_card_programs)"
  reboot_if_dirty "${host}"$'\n'"${card}"
}

# Prints a script that waits for the package manager's lock, then finishes an install a
# cancelled job interrupted. Feed it to card_script or host_script.
dpkg_repair() {
  cat <<'DPKG'
for _ in $(seq 60); do
  sudo fuser /var/lib/dpkg/lock-frontend /var/lib/dpkg/lock >/dev/null 2>&1 || break
  sleep 2
done
timeout 150 sudo dpkg --configure -a </dev/null
DPKG
}

# sima_cli_installed <log>: whether sima-cli finished the install the log records. sima-cli
# exits 0 when the installer exits 255 or the metadata has no script.
sima_cli_installed() {
  grep -Fq "${SIMA_CLI_SUCCESS}" "$1" && ! grep -Fq "${SIMA_CLI_FAILURE}" "$1"
}

# Prints the bundle's archive on one line and the Core it was built against as "<ref> <spec>"
# on the next.
job_candidate() {
  local archive core
  archive="$(runtime_archive "${JOB_DIR}/artifacts")" || exit 1
  core="$(bundle_core "${archive}")" || die "${archive} names no Core in prebuilt-apps/deps/neat-core.json"
  printf '%s\n%s\n' "${archive}" "${core}"
}

host_distro() {
  local id version
  # shellcheck source=/dev/null
  id="$(. "${OS_RELEASE}" && printf '%s' "${ID:-}")"
  # shellcheck source=/dev/null
  version="$(. "${OS_RELEASE}" && printf '%s' "${VERSION_ID:-}")"
  case "${id}:${version}" in
    ubuntu:22.04) echo ubuntu22 ;;
    ubuntu:24.04) echo ubuntu24 ;;
    *) die "the PCIe host runs ${id:-an unknown distribution} ${version}, and Core publishes the PCIe host package for Ubuntu 22.04 and 24.04 only" ;;
  esac
}

# Writes the PCIe job's scope to PCIE_SCOPE. Sets PCIE_EXAMPLES to the examples whose C++ e2e
# suite needs a PCIe card, at least one, and PCIE_MODELS to the model file each runs with.
load_pcie_scope() {
  local scope_tool="${APPS_ROOT}/tests/utils/test_scope.py" listed example file
  PCIE_SCOPE="${JOB_DIR}/pcie-scope.yaml"
  python3 "${scope_tool}" pcie-scope >"${PCIE_SCOPE}" ||
    die "tests/utils/test_scope.py cannot write the PCIe scope"
  listed="$(python3 "${scope_tool}" --scope-file "${PCIE_SCOPE}" model-files --language cpp)" ||
    die "tests/utils/test_scope.py cannot read the PCIe scope"
  [[ -n "${listed}" ]] || die "no test-scope.yaml sets e2e.cpp.requires_pcie_card"
  PCIE_EXAMPLES=()
  PCIE_MODELS=()
  while IFS=$'\t' read -r example file; do
    PCIE_EXAMPLES+=("${example}")
    PCIE_MODELS+=("${file}")
  done <<<"${listed}"
}
