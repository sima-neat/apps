#!/usr/bin/env bash
# Runs after every job, also a failed or cancelled one, and leaves the card clean for the next:
# it keeps the card programs' logs, stops the job's programs on the host and the card, reboots
# the card after an unclean stop, and removes the job's folder on the card. Never waits unbounded.
set -euo pipefail

# shellcheck source=scripts/ci/pcie/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

# The e2e test runs from the job's build folder, and so does the host program it starts.
if pkill -INT -f -- "${JOB_DIR}/"; then
  sleep 5
  pkill -KILL -f -- "${JOB_DIR}/" || true
fi

card 30 true </dev/null || die "card ${CARD_HOST} does not answer SSH, so the job cannot leave it clean"

# Only the logs this job's card programs wrote: prepare_card.sh left the marker.
mkdir -p "${JOB_DIR}/logs/card"
card 60 "if [ -e ${CARD_JOB_DIR}/started ]; then find tmp -maxdepth 2 -name card.log -newer ${CARD_JOB_DIR}/started; fi" </dev/null |
  while IFS= read -r log; do
    card 60 "cat ${log}" </dev/null >"${JOB_DIR}/logs/card/$(basename "$(dirname "${log}")").log" || true
  done || echo "No card program logs from this job to copy."

clean_card
card 120 "rm -rf ${CARD_JOBS_DIR}" </dev/null
echo "Card released."
