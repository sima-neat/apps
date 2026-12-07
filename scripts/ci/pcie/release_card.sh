#!/usr/bin/env bash
# Runs after every job, also a failed or cancelled one, and leaves the card and the host usable
# for the next job, often Core's. Never waits unbounded.
set -euo pipefail

# shellcheck source=scripts/ci/pcie/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

# The e2e test runs from the job's build folder, and so does the host program it starts.
if pkill -INT -f -- "${JOB_DIR}/"; then
  sleep 5
  pkill -KILL -f -- "${JOB_DIR}/" || true
fi

card 30 true </dev/null || die "card ${CARD_HOST} does not answer SSH, so the job cannot leave it clean"

state="$(stop_card_programs)"
# The example README says a card whose stream stalled or whose teardown timed out does not
# recover, and run.sh can still stop cleanly then. A failed or cancelled test run reboots it.
case "${APPS_PCIE_TESTS_OUTCOME:-}" in
  failure | cancelled)
    state+=$'\n'"DIRTY: the PCIe tests ended with ${APPS_PCIE_TESTS_OUTCOME}"
    ;;
esac

# Only the logs this job's card programs wrote: prepare_card.sh left the marker.
mkdir -p "${JOB_DIR}/logs/card"
if logs="$(card 60 "if [ -e ${CARD_JOB_DIR}/started ]; then find tmp -maxdepth 2 -name card.log -newer ${CARD_JOB_DIR}/started; fi" </dev/null)"; then
  copied=0
  while IFS= read -r log; do
    [[ -n "${log}" ]] || continue
    if card 60 "cat ${log}" </dev/null >"${JOB_DIR}/logs/card/$(basename "$(dirname "${log}")").log"; then
      copied=$((copied + 1))
    fi
  done <<<"${logs}"
  echo "Copied ${copied} card program logs."
else
  echo "Could not list the card's logs."
fi

reboot_if_dirty "${state}"
card 120 "rm -rf ${CARD_JOBS_DIR}" </dev/null || die "could not remove ${CARD_JOBS_DIR} on the card"

# A cancelled install leaves dpkg half-configured, and Core's next job does not repair it.
failed=()
dpkg_repair | card_script 300 || failed+=("the card")
dpkg_repair | host_script 300 || failed+=("the host")
[[ "${#failed[@]}" -eq 0 ]] || die "dpkg --configure -a failed or took over 5 minutes on ${failed[*]}"
echo "Card released."
