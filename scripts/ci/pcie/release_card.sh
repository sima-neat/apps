#!/usr/bin/env bash
# Runs after every job, also a failed or cancelled one, and leaves the card clean for the next:
# it keeps the card programs' logs, stops the job's programs on the host and the card, reboots
# the card after an unclean stop, and removes the job's folder on the card. Never waits unbounded.
set -euo pipefail

# shellcheck source=scripts/ci/pcie/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

# The host program, its launcher, and the e2e test all run from the job's folder.
if pkill -INT -f -- "${JOB_DIR}/"; then
  sleep 5
  pkill -KILL -f -- "${JOB_DIR}/" || true
fi

card 30 true || die "card ${CARD_HOST} does not answer SSH, so the job cannot leave it clean"

mkdir -p "${JOB_DIR}/logs/card"
card 60 "find tmp -maxdepth 2 -name card.log" | while IFS= read -r log; do
  card 60 "cat ${log}" </dev/null >"${JOB_DIR}/logs/card/$(basename "$(dirname "${log}")").log" || true
done || echo "WARNING: could not copy the card programs' logs." >&2

# Stops the card programs as run.sh does: SIGINT, then SIGKILL, which leaves the card dirty.
state="$(card_script 120 "PATTERN=${CARD_PROGRAM_PATTERN}" <<'STOP'
pkill -INT -f "${PATTERN}" || true
for _ in $(seq 30); do
  pgrep -f "${PATTERN}" >/dev/null || break
  sleep 1
done
if pgrep -f "${PATTERN}" >/dev/null; then
  pkill -KILL -f "${PATTERN}" || true
  echo dirty
fi
boot_id="$(cat /proc/sys/kernel/random/boot_id)"
if grep -rqsx "boot_id=${boot_id}" --include=card.dirty "${HOME}/tmp"; then
  echo dirty
fi
STOP
)"

if [[ "${state}" == *dirty* ]]; then
  echo "A card program did not stop cleanly."
  reboot_card
fi

card 120 "rm -rf ${CARD_JOBS_DIR}"
echo "Card released."
