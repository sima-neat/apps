#!/usr/bin/env bash
# Settings and helpers the PCIe host-and-card job scripts source. The workflow sets the card's
# address and the job folders. Every call to the card has a time limit, so no step can hang.
# shellcheck disable=SC2034 # The scripts that source this file read these settings.

APPS_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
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

# card_script <seconds> [name=value...] < script: runs a bash script on the card. The card
# password reaches it on stdin, never in a command line, as CARD_PASSWORD. A sudo first on PATH
# answers with it, for the script and every installer it runs.
# Braces make bash read the whole script before it runs, so no command in it reads the script.
card_script() {
  local seconds="$1"
  shift
  local remote="IFS= read -r CARD_PASSWORD; export CARD_PASSWORD"
  local assignment
  for assignment in "$@"; do
    remote+="; export $(printf '%q' "${assignment}")"
  done
  {
    printf '%s\n' "${CARD_PASSWORD}"
    cat <<'PRELUDE'
{
set -euo pipefail
CARD_BIN="$(mktemp -d)"
trap 'rm -rf "${CARD_BIN}"' EXIT
cat >"${CARD_BIN}/sudo" <<'SUDO'
#!/usr/bin/env bash
PATH="${PATH//"$(dirname "$0")":/}"
if sudo -n true 2>/dev/null || [[ -z "${CARD_PASSWORD:-}" ]]; then
  exec sudo "$@"
fi
printf '%s\n' "${CARD_PASSWORD}" | sudo -S -p '' "$@"
SUDO
chmod 0700 "${CARD_BIN}/sudo"
export PATH="${CARD_BIN}:${PATH}"
PRELUDE
    cat
    printf '\n}\n'
  } | card "${seconds}" "${remote}; exec bash -s"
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

# Reboots the card and waits until it answers with a new boot ID. run.sh's card.dirty markers
# are stale after that, so they go too.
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
  card 60 "if [ -d tmp ]; then find tmp -maxdepth 2 -name card.dirty -delete; fi" </dev/null
  echo "Card rebooted."
}

# Stops what an earlier run left on the card, and reboots it only when a program stopped
# uncleanly in this boot. Apps card programs get SIGINT, then SIGKILL, as run.sh stops them.
# A forced kill leaves a card.dirty marker, as run.sh does. Core's PCIe test pipelines are
# stopped as Core's own cleanup stops them, which needs no reboot. Markers from an earlier
# boot are stale and go.
clean_card() {
  local dirty
  dirty="$(card_script 120 "PATTERN=${CARD_PROGRAM_PATTERN}" "MARKER=${CARD_JOBS_DIR}/card.dirty" <<'CLEAN'
boot_id="$(cat /proc/sys/kernel/random/boot_id)"
if pkill -INT -f "${PATTERN}"; then
  for _ in $(seq 30); do
    pgrep -f "${PATTERN}" >/dev/null || break
    sleep 1
  done
  if pkill -KILL -f "${PATTERN}"; then
    mkdir -p "$(dirname "${MARKER}")"
    printf 'an Apps card program did not stop after SIGINT and was killed\nboot_id=%s\n' \
      "${boot_id}" >"${MARKER}"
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
      echo "${marker}: $(head -n1 "${marker}")"
    else
      rm -f "${marker}"
    fi
  done
fi
CLEAN
)" || die "card ${CARD_HOST} does not answer SSH, so the job cannot clean it"
  if [[ -n "${dirty}" ]]; then
    echo "A card program stopped uncleanly in this boot:"
    printf '%s\n' "${dirty}"
    reboot_card
  fi
}

# sima_cli_installed <log>: whether sima-cli finished the install the log records. sima-cli
# exits 0 when a package's installer fails, so its exit status proves nothing.
sima_cli_installed() {
  grep -Fq "${SIMA_CLI_SUCCESS}" "$1" && ! grep -Fq "${SIMA_CLI_FAILURE}" "$1"
}

# Prints the job's runtime archive, the bundle the build job made.
runtime_archive() {
  local archives
  mapfile -t archives < <(find "${JOB_DIR}/artifacts" -maxdepth 1 -type f -name 'neat-apps-*.tar.gz' \
    ! -name 'neat-apps-tests.tar.gz' | sort)
  [[ "${#archives[@]}" -eq 1 ]] || die "expected one runtime archive in ${JOB_DIR}/artifacts, found ${#archives[@]}"
  printf '%s\n' "${archives[0]}"
}

# Prints the Core the bundle was built against as "<ref> <spec>".
bundle_core() {
  local archive
  archive="$(runtime_archive)" || exit 1
  tar -xOzf "${archive}" prebuilt-apps/deps/neat-core.json |
    python3 -c 'import json, sys; c = json.load(sys.stdin)["neat-core"]; print(c["ref"], c["spec"])'
}

host_distro() {
  local id version
  id="$(. /etc/os-release && printf '%s' "${ID:-}")"
  version="$(. /etc/os-release && printf '%s' "${VERSION_ID:-}")"
  case "${id}:${version}" in
    ubuntu:22.04) echo ubuntu22 ;;
    ubuntu:24.04) echo ubuntu24 ;;
    *) die "the PCIe host runs ${id:-an unknown distribution} ${version}; Core publishes the PCIe host package for Ubuntu 22.04 and 24.04 only" ;;
  esac
}

# Writes the PCIe job's scope to PCIE_SCOPE, and sets PCIE_EXAMPLES to the examples whose C++
# e2e suite needs a PCIe card, at least one, and PCIE_MODELS to the model file each runs with.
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
