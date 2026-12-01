#!/usr/bin/env bash
# Aligns the eLxr SDK sysroot with the Scheduler package that the selected Core ships,
# and writes deps/scheduler-sdk-policy.json, which runner selection reads.
#
# Usage: scripts/ci/sync-sdk-sysroot.sh <ref>-<spec>
# The Vulcan build step runs it on the Core that scripts/install-neat-core.sh resolve selects,
# before build.sh, because a sysroot update replaces a Core install in the sysroot.
# Needs an eLxr SDK, sima-cli, curl and git.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DEPS_DIR="${ROOT_DIR}/deps"
APPS_MANIFEST="${DEPS_DIR}/manifest.json"
POLICY_OUTPUT="${DEPS_DIR}/scheduler-sdk-policy.json"
ELXR_SDK_RELEASE_FILE="${ELXR_SDK_RELEASE_FILE:-/etc/sdk-release}"
SYSROOT_DIR="${SYSROOT:-/opt/toolchain/aarch64/modalix}"
SIMA_CLI_BIN="${SIMA_CLI_BIN:-sima-cli}"
VULCAN_ENV="${NEAT_VULCAN_ENV:-production}"
CORE_GIT_URL="https://github.com/sima-neat/core.git"

case "${1:-}" in
  -h|--help) sed -n '2,8p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
esac
# Splits <ref>-<spec> as scripts/install-neat-core.sh does: the spec follows the last hyphen.
core_target="${1:-}"
ref="${core_target%-*}"
spec="${core_target##*-}"
if [[ $# -ne 1 || "${core_target}" != *-* || -z "${ref}" || -z "${spec}" ]]; then
  echo "Usage: scripts/ci/sync-sdk-sysroot.sh <ref>-<spec>" >&2
  exit 1
fi

# A run that fails after this point leaves no policy, so runner selection never reads a stale one.
rm -f "${POLICY_OUTPUT}"

fail() {
  echo "ERROR: $*" >&2
  exit 1
}

sdk_release_field() {
  sed -n "s/^$1[[:space:]]*=[[:space:]]*//p" "${ELXR_SDK_RELEASE_FILE}" | head -n1
}

if [[ ! -f "${ELXR_SDK_RELEASE_FILE}" || -z "$(sdk_release_field 'SDK Version')" ||
      -z "$(sdk_release_field 'eLXr Version')" ]]; then
  fail "The SDK sysroot sync needs an eLxr SDK, and ${ELXR_SDK_RELEASE_FILE} names none."
fi
command -v sysroot >/dev/null 2>&1 || fail "The SDK sysroot sync needs the sysroot command."
command -v "${SIMA_CLI_BIN}" >/dev/null 2>&1 || fail "The SDK sysroot sync needs sima-cli on PATH or SIMA_CLI_BIN."

tmp_dir="$(mktemp -d "${TMPDIR:-/tmp}/neat-apps-sysroot.XXXXXX")"
trap 'rm -rf "${tmp_dir}"' EXIT

# Without a terminal, sima-cli's question whether to update itself aborts the call.
if ! resolve_output="$(SIMA_CLI_CHECK_FOR_UPDATE="${SIMA_CLI_CHECK_FOR_UPDATE:-0}" \
    "${SIMA_CLI_BIN}" neat install --env "${VULCAN_ENV}" -t minimal --json \
    "core@${ref}:${spec}" </dev/null)"; then
  fail "sima-cli could not resolve core@${ref}:${spec}."
fi
# sima-cli prints status lines before its JSON. A URL of another revision would sync the
# sysroot to a Scheduler that build.sh does not install.
metadata_url="$(python3 -c '
import json, sys
text = sys.stdin.read()
answer = json.loads(text[text.index("{"):])
if answer["resolved_spec"] != sys.argv[1]:
    sys.exit(1)
print(answer["metadata_url"])' "${spec}" <<< "${resolve_output}")" ||
  fail "sima-cli printed no metadata URL for core@${ref}:${spec}."

metadata_file="${tmp_dir}/metadata-minimal.json"
curl -fsSL "${metadata_url}" -o "${metadata_file}" || fail "Failed to download ${metadata_url}."
expected_checksum="$(python3 -c '
import json, sys
metadata = json.load(open(sys.argv[1]))
if metadata["resources"].count("simaai-scheduler.deb") != 1:
    sys.exit(1)
print(metadata["resources-checksum"]["simaai-scheduler.deb"])' "${metadata_file}")" ||
  fail "Core metadata at ${metadata_url} must list simaai-scheduler.deb once in resources, with its checksum."
package_url="${metadata_url%/*}/simaai-scheduler.deb"
package_file="${tmp_dir}/simaai-scheduler.deb"
curl -fsSL "${package_url}" -o "${package_file}" || fail "Failed to download ${package_url}."
actual_checksum="$(sha256sum "${package_file}")"
if [[ "${actual_checksum%% *}" != "${expected_checksum}" ]]; then
  fail "The Scheduler package's SHA-256 is ${actual_checksum%% *}, but Core metadata says ${expected_checksum}."
fi
dpkg-deb -x "${package_file}" "${tmp_dir}/scheduler" || fail "Failed to extract the Core Scheduler package."
policy_file="${tmp_dir}/scheduler/usr/share/SimaScheduler/dependency-policy.json"
[[ -f "${policy_file}" ]] || fail "The Core Scheduler package has no dependency-policy.json."

# The validator and its published_artifact import come from the Core that Apps installs.
core_dir="${tmp_dir}/core"
# CI has no terminal, so git must fail instead of asking for credentials.
export GIT_TERMINAL_PROMPT=0
core_git() {
  git -C "${core_dir}" "$@"
}
core_commit() {
  core_git rev-parse -q --verify "${spec}^{commit}"
}
git init -q "${core_dir}"
core_git remote add origin "${CORE_GIT_URL}" || fail "Failed to add ${CORE_GIT_URL} as the Core remote."
ref_fetch=0
core_git fetch -q --filter=tree:0 --no-tags origin "${ref}" || ref_fetch=$?
# A Vulcan artifact outlives its branch, and a merged pull request keeps its head ref.
if ! commit="$(core_commit)"; then
  echo "Core ref ${ref} is missing or lacks commit ${spec}. Searching the Core pull request heads."
  pull_fetch=0
  core_git fetch -q --filter=tree:0 --no-tags origin '+refs/pull/*/head:refs/pull/*' || pull_fetch=$?
  if [[ "${pull_fetch}" -ne 0 && "${ref_fetch}" -ne 0 ]]; then
    fail "Could not fetch Core from ${CORE_GIT_URL}."
  elif [[ "${pull_fetch}" -ne 0 ]]; then
    fail "Could not fetch the Core pull request heads from ${CORE_GIT_URL}."
  fi
  commit="$(core_commit)" ||
    fail "Core commit ${spec} is in neither ${ref} nor any Core pull request head at ${CORE_GIT_URL}."
fi
core_git sparse-checkout set --cone tools/ci || fail "Failed to limit the Core checkout to tools/ci."
core_git -c advice.detachedHead=false checkout -q "${commit}" ||
  fail "Failed to check out Core tools/ci at ${commit}."
policy_tool="${core_dir}/tools/ci/scheduler_sdk_policy.py"
[[ -f "${policy_tool}" ]] || fail "Core ${commit} has no tools/ci/scheduler_sdk_policy.py."

policy="$(<"${policy_file}")"
check_policy() {
  python3 "${policy_tool}" --policy-json "${policy}" --core-manifest "${APPS_MANIFEST}" "$@"
}
# Exit status 2 is an argparse usage error, from a Core whose validator takes other options.
validator_failed() {
  if [[ "$1" -eq 2 ]]; then
    fail "Core ${commit}'s scheduler_sdk_policy.py does not accept the arguments this script passes."
  fi
  fail "$2"
}
sysroot_version="$(check_policy --field sysroot-version)" ||
  validator_failed $? "Core's scheduler_sdk_policy.py rejected the Scheduler SDK policy of core@${ref}:${spec}."

if [[ "${sysroot_version}" == *~* ]]; then
  # Core gap: no Core entry point applies a Scheduler SDK policy, so this copies prepare_scheduler_sdk.sh.
  pkg_list="$(tr -d '[:space:]' <<< "${SDK_PKG_LIST:-}" | sed 's/,,*/,/g; s/^,//; s/,$//')"
  update=(env "SDK_PKG_LIST=${pkg_list}" sysroot update --sysroot "${SYSROOT_DIR}" "${sysroot_version}")
  echo "Updating the SDK sysroot to ${sysroot_version}, the version Core's Scheduler was built for."
  if [[ "$(id -u)" -eq 0 ]]; then
    "${update[@]}" || fail "Failed to update the SDK sysroot to ${sysroot_version}."
  elif command -v sudo >/dev/null 2>&1; then
    sudo "${update[@]}" || fail "Failed to update the SDK sysroot to ${sysroot_version}."
  else
    fail "Updating the SDK sysroot to ${sysroot_version} needs root or sudo."
  fi
else
  check_policy --sysroot "${SYSROOT_DIR}" --check-release-sdk ||
    validator_failed $? "The active SDK sysroot is not official release ${sysroot_version}. Use an SDK image of that release."
fi
status="$(sysroot status --sysroot "${SYSROOT_DIR}")" || fail "Failed to read the SDK sysroot status."
echo "${status}"
if [[ "${sysroot_version}" == *~* ]]; then
  # sysroot status exits 0 even when an update left the overlay incomplete. Without an
  # overlay, the sysroot is the one the SDK image shipped, as Core's prepare_scheduler_sdk.sh reads it.
  state="$(sed -n 's/^Sysroot overlay state:[[:space:]]*//p' <<< "${status}")"
  if [[ "${state}" == "inactive" ]]; then
    revision="$(sed -n 's/^SDK image platform:[[:space:]]*//p' <<< "${status}")"
  else
    revision="$(sed -n 's/^Sysroot overlay revision:[[:space:]]*//p' <<< "${status}")"
  fi
  if [[ ( "${state}" != "active" && "${state}" != "inactive" ) || "${revision}" != "${sysroot_version}" ]]; then
    fail "The SDK sysroot is at ${revision:-unknown} (${state:-unknown}) after updating to ${sysroot_version}."
  fi
fi
cp "${policy_file}" "${POLICY_OUTPUT}"
