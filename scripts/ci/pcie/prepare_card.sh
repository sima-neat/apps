#!/usr/bin/env bash
# Brings the card to a known state before the job installs on it: it answers SSH in time, no
# program from an earlier run is left, it has rebooted since any unclean stop, an interrupted
# package install is finished, and its platform is the one the bundle's Core was built for.
set -euo pipefail

# shellcheck source=scripts/ci/pcie/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

# Waits until the card answers SSH with the job's key.
wait_for_card() {
  local deadline=$((SECONDS + CARD_READY_TIMEOUT))
  until timeout 5 bash -c "</dev/tcp/${CARD_HOST}/22" 2>/dev/null; do
    [[ "${SECONDS}" -lt "${deadline}" ]] ||
      die "card ${CARD_HOST} did not open SSH within ${CARD_READY_TIMEOUT} s"
    sleep 5
  done
  local provisioned=0
  until boot_id >/dev/null 2>&1; do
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
}

wait_for_card

clean_card

# A cancelled run can stop the card's package manager in the middle of Core's install.
card_script 600 <<'DPKG' || die "dpkg --configure -a on the card failed or took over 10 minutes"
timeout 540 sudo dpkg --configure -a </dev/null
DPKG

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
)" || die "the metadata of Core core@${core_ref}:${core_spec} names no board platform"
actual="$(card 30 "sed -n 's/^[[:space:]]*DISTRO_VERSION[[:space:]]*=[[:space:]]*//p' /etc/buildinfo" |
  head -n1 | tr -d '[:space:]')"
[[ "${actual}" == "${expected}" ]] ||
  die "card platform ${actual:-unknown} does not match platform ${expected} of Core core@${core_ref}:${core_spec}"

# release_card.sh copies only the card logs written after this marker.
card 60 "rm -rf ${CARD_JOBS_DIR} && mkdir -p ${CARD_JOB_DIR} && touch ${CARD_JOB_DIR}/started"
echo "Card ready: platform ${actual}, Core core@${core_ref}:${core_spec} to install."
