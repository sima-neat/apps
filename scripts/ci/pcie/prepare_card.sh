#!/usr/bin/env bash
# Brings the card to a known state before the job installs on it: it answers SSH in time, no
# program from an earlier run is left on the host or the card, it has rebooted since any
# unclean stop, an interrupted package install is finished, and its platform is the one the
# bundle was built for.
set -euo pipefail

# shellcheck source=scripts/ci/pcie/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

# The platform deps/scheduler-sdk-policy.json names for the bundle's Core.
expected="${APPS_PCIE_CARD_PLATFORM:?names the platform version the bundle was built for}"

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
    # A reflashed card loses the key, and pcie-setup.sh from an earlier host install restores it.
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

release_host_device
wait_for_card
state="$(stop_card_programs)"
reboot_if_dirty "${state}"

# A cancelled job can stop the card's package manager in the middle of Core's install.
dpkg_repair | card_script 300 || die "dpkg --configure -a on the card failed or took over 5 minutes"

actual="$(card 30 "sed -n 's/^[[:space:]]*DISTRO_VERSION[[:space:]]*=[[:space:]]*//p' /etc/buildinfo" </dev/null)" ||
  die "card ${CARD_HOST} does not answer SSH, so the job cannot read its platform"
actual="$(head -n1 <<<"${actual}" | tr -d '[:space:]')"
[[ "${actual}" == "${expected}" ]] ||
  die "card platform ${actual:-unknown} does not match platform ${expected} the bundle was built for"

# release_card.sh copies only the card logs written after this marker.
card 60 "rm -rf ${CARD_JOBS_DIR} && mkdir -p ${CARD_JOB_DIR} && touch ${CARD_JOB_DIR}/started" </dev/null
echo "Card ready: platform ${actual}."
