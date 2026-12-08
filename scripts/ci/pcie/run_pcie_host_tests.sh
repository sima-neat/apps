#!/usr/bin/env bash
# Builds each PCIe example's host program as its README says and runs the host build's unit and
# e2e tests against the card. Every test of both labels must run and pass: ctest counts a
# skipped test (exit 77) as passed, so the JUnit report is checked too.
set -euo pipefail

# shellcheck source=scripts/ci/pcie/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

# Fails unless the JUnit report lists at least one test and every test in it ran and passed.
require_all_ran() {
  python3 - "$1" <<'PY'
import sys
import xml.etree.ElementTree as ET

report = sys.argv[1]
cases = ET.parse(report).getroot().iter("testcase")
results = {case.get("name"): case.get("status") for case in cases}
not_run = sorted(name for name, status in results.items() if status != "run")
if not results or not_run:
    raise SystemExit(f"ERROR: {report}: tests that did not run: {not_run or 'no tests'}")
print(f"{report}: {', '.join(sorted(results))} ran.")
PY
}

# As Core's job does before its tests: no earlier program holds the card's device on the host,
# and no Apps program or Core queue pipeline runs on the card.
release_host_device
state="$(stop_card_programs)"
reboot_if_dirty "${state}"

load_pcie_scope
card_home="$(card_home)"
card_apps="${card_home}/${CARD_JOB_DIR}/prebuilt-apps"
mkdir -p "${JOB_DIR}/logs/test-output"

for index in "${!PCIE_EXAMPLES[@]}"; do
  example="${PCIE_EXAMPLES[${index}]}"
  name="${example#*/}"
  build="${JOB_DIR}/build/${name}"

  timeout 120 cmake -S "${APPS_ROOT}/examples/${example}/src/host" -B "${build}" -DCMAKE_BUILD_TYPE=Release
  timeout 600 cmake --build "${build}" --parallel

  ctest --test-dir "${build}" -L unit --no-tests=error --output-on-failure --timeout 300 \
    --output-junit "${JOB_DIR}/logs/${name}-unit.xml"
  require_all_ran "${JOB_DIR}/logs/${name}-unit.xml"

  SIMANEAT_APPS_TEST_REQUIRE_E2E=1 \
    SIMANEAT_APPS_TEST_OUTPUT_DIR="${JOB_DIR}/logs/test-output" \
    SIMANEAT_APPS_PCIE_CARD_MODEL="${card_home}/${CARD_JOB_DIR}/models/${PCIE_MODELS[${index}]}" \
    SIMANEAT_APPS_PCIE_CARD_BINARY="${card_apps}/examples/${example}/src/cpp/pre-built/${name}" \
    ctest --test-dir "${build}" -L e2e --no-tests=error --output-on-failure --timeout 1500 \
    --output-junit "${JOB_DIR}/logs/${name}-e2e.xml"
  require_all_ran "${JOB_DIR}/logs/${name}-e2e.xml"
done
