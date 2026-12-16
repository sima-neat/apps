#!/usr/bin/env bash
# Compare the Neat Core this checkout builds against with the Core installed where the build
# runs and on the DevKit. It installs nothing.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"

usage() {
  cat <<'EOT'
Usage: check_dependencies.sh [--branch <name>]

Run it in the Palette SDK that is paired with the DevKit, or on the DevKit.

  --branch <name>  Apps branch that selects the Core. Default: the branch git reports.
                   Required when git reports none: a detached checkout, or a copy without .git.

Exit codes: 0 every Core matches, 1 a Core differs, 2 the check could not run.
EOT
}

fail() {
  echo "ERROR: $*" >&2
  exit 2
}

BRANCH="${NEAT_APPS_DEPENDENCY_BRANCH:-}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --branch)
      [[ $# -ge 2 && -n "$2" ]] || fail "--branch takes a branch name."
      BRANCH="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; fail "unknown argument: $1" ;;
  esac
done

command -v neat >/dev/null 2>&1 ||
  fail "neat is not on PATH. Run this in the Palette SDK or on the DevKit."

if [[ -z "${BRANCH}" ]]; then
  BRANCH="$(git -C "${ROOT_DIR}" symbolic-ref --quiet --short HEAD 2>/dev/null)" ||
    fail "git reports no branch for ${ROOT_DIR}. Pass --branch <name>."
fi

CORE="$(cd "${ROOT_DIR}" && NEAT_APPS_DEPENDENCY_BRANCH="${BRANCH}" ./build.sh --only-resolve-neat-core)" ||
  fail "cannot resolve the Core for branch ${BRANCH}."
REF="${CORE%-*}"
SPEC="${CORE##*-}"
echo "checkout: branch ${BRANCH} builds against core@${REF}:${SPEC}"

# Reads `neat --json` on stdin. Prints one line, and returns 1 when the Core or PyNeat differs.
compare() {
  python3 -c '
import json, re, sys

place, ref, spec = sys.argv[1:]
text = sys.stdin.read()
try:
    parts = json.loads(text[text.index("{"):])["components"]
except (ValueError, KeyError):
    print(f"{place}: neat --json printed no components")
    raise SystemExit(2)
core = parts.get("core") or {}
origin = core.get("provenance") or {}
pyneat = (parts.get("pyneat") or {}).get("version")
version = core.get("version")
# A release has the version of its tag, and a branch build ends with its revision. The "tag" field
# is null for the Core an SDK image ships.
release = re.fullmatch(r"v([0-9].*)", ref)
same = origin.get("vulcanRef") == ref and bool(version) and (
    version == release.group(1) if release else version.endswith("." + spec))
# PyNeat can spell the "-" of a branch name as "_" or ".".
spelled = [re.sub("[-_]", ".", text or "") for text in (version, pyneat)]
same_pyneat = bool(version) and spelled[0] == spelled[1]
print("{}: core@{}, version {}, PyNeat {}: {}".format(
    place, origin.get("vulcanRef"), version, pyneat,
    "matches" if same and same_pyneat else "DIFFERS"))
raise SystemExit(0 if same and same_pyneat else 1)
' "$1" "${REF}" "${SPEC}"
}

STATUS=0
check() {
  local rc=0
  compare "$1" <<<"$2" || rc=$?
  [[ "${rc}" -ne 2 ]] || exit 2
  if [[ "${rc}" -ne 0 ]]; then
    STATUS=1
    echo "  install it there with: sima-cli neat install core@${REF}:${SPEC}"
  fi
}

LOCAL="$(neat --json 2>/dev/null)" || fail "neat --json failed."
MODE="$(python3 -c '
import json, sys
text = sys.stdin.read()
print(json.loads(text[text.index("{"):]).get("environment", {}).get("mode", ""))
' <<<"${LOCAL}")" || fail "neat --json printed no environment."

case "${MODE}" in
  modalix-board)
    check "DevKit" "${LOCAL}" ;;
  elxr-sdk)
    check "SDK" "${LOCAL}"
    RC="${HOME}/.devkit-sync.rc"
    [[ -f "${RC}" ]] ||
      fail "no DevKit is paired with this SDK. Pair one with: sima-cli sdk setup --devkit <ip>"
    # dk is a shell function that only this file defines.
    # shellcheck disable=SC1090
    REMOTE="$(set +eu; source "${RC}"; dk shell "neat --json" 2>/dev/null </dev/null)" ||
      fail "the paired DevKit did not answer dk shell \"neat --json\"."
    check "DevKit" "${REMOTE}" ;;
  *) fail "neat reports environment mode '${MODE}'. Run this in the Palette SDK or on the DevKit." ;;
esac

exit "${STATUS}"
