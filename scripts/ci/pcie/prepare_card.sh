#!/usr/bin/env bash
# Brings the card to a known state before the job installs on it: it answers SSH in time, no
# Apps card program or Core PCIe test pipeline from an earlier run is left, it has rebooted since any
# unclean stop, and its platform is the one the bundle's Core was built for.
set -euo pipefail

# shellcheck source=scripts/ci/pcie/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

# Waits until the card answers SSH with the job's key, then prints its boot ID.
wait_for_card() {
  local deadline=$((SECONDS + CARD_READY_TIMEOUT))
  until timeout 5 bash -c "</dev/tcp/${CARD_HOST}/22" 2>/dev/null; do
    [[ "${SECONDS}" -lt "${deadline}" ]] ||
      die "card ${CARD_HOST} did not open SSH within ${CARD_READY_TIMEOUT} s"
    sleep 5
  done
  local current provisioned=0
  until current="$(boot_id 2>/dev/null)"; do
    # An earlier PCIe host package install leaves pcie-setup.sh, which provisions the key.
    if [[ "${provisioned}" -eq 0 ]] && command -v pcie-setup.sh >/dev/null 2>&1; then
      provisioned=1
      SIMAPCIE_SSH_PASSWORD="${CARD_PASSWORD}" timeout 120 pcie-setup.sh --user "${CARD_USER}" \
        --key "${CARD_KEY}" --hosts "${CARD_HOST}" --non-interactive --strict >&2 || true
      continue
    fi
    [[ "${SECONDS}" -lt "${deadline}" ]] ||
      die "card ${CARD_HOST} does not answer SSH as ${CARD_USER} with ${CARD_KEY} within ${CARD_READY_TIMEOUT} s"
    sleep 5
  done
  printf '%s\n' "${current}"
}

current_boot="$(wait_for_card)"

# run.sh writes card.dirty, with the boot ID, when it had to kill a card program.
leftovers="$(card_script 60 "PATTERN=${CARD_PROGRAM_PATTERN}" "BOOT_ID=${current_boot}" <<'INSPECT'
pgrep -af "${PATTERN}|[p]cie-pipeline-builder.*--queue" || true
find "${HOME}/tmp" -maxdepth 2 -name card.dirty 2>/dev/null | while IFS= read -r marker; do
  if grep -qx "boot_id=${BOOT_ID}" "${marker}"; then
    echo "${marker}: $(head -n1 "${marker}")"
  else
    rm -f "${marker}"
  fi
done
INSPECT
)"
if [[ -n "${leftovers}" ]]; then
  echo "The card was left dirty by an earlier run:"
  printf '%s\n' "${leftovers}"
  reboot_card
fi

core="$(bundle_core)"
read -r core_ref core_spec <<<"${core}"
metadata_url="$(sima-cli neat install --env "${NEAT_VULCAN_ENV:?}" -t minimal --json \
  "core@${core_ref}:${core_spec}" </dev/null |
  python3 -c 'import json, sys; t = sys.stdin.read(); print(json.loads(t[t.index("{"):])["metadata_url"])')" ||
  die "sima-cli cannot resolve the bundle's Core core@${core_ref}:${core_spec} in ${NEAT_VULCAN_ENV}"
expected="$(python3 - "${metadata_url}" <<'PY'
import json
import sys
from urllib.request import urlopen

with urlopen(sys.argv[1], timeout=60) as response:
    platforms = json.load(response)["platforms"]
print(next(p["version"] for p in platforms if p.get("type") == "board").split("+", 1)[0])
PY
)"
actual="$(card 30 "sed -n 's/^[[:space:]]*DISTRO_VERSION[[:space:]]*=[[:space:]]*//p' /etc/buildinfo" |
  head -n1 | tr -d '[:space:]')"
[[ "${actual}" == "${expected}" ]] ||
  die "card platform ${actual:-unknown} does not match platform ${expected} of Core core@${core_ref}:${core_spec}"

card 60 "rm -rf ${CARD_JOBS_DIR} && mkdir -p ${CARD_JOB_DIR}"
echo "Card ready: platform ${actual}, Core core@${core_ref}:${core_spec} to install."
