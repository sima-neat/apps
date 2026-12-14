#!/usr/bin/env bash
# Packages a finished build into the two CI archives:
#   neat-apps-<branch>-<version>.tar.gz  the customer runtime (prebuilt-apps/)
#   neat-apps-tests.tar.gz               the test bundle CI unpacks over it
# Both land in the repository root. build.sh --all calls this after the build,
# and the Vulcan post-build step validates the archives.
#
# Usage: scripts/ci/package-apps.sh [--build-dir <dir>]
#   <dir> is absolute or relative to the repository root (default: build, or
#   $BUILD_DIR), a configured CMake build. A missing <dir> is an error.
# Needs deps/neat-core.json, which build.sh --all writes when it resolves Core.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DEPS_DIR="${NEAT_APPS_TEST_DEPS_DIR:-${ROOT_DIR}/deps}"
NEAT_CORE_METADATA="${DEPS_DIR}/neat-core.json"
BUILD_DIR="${BUILD_DIR:-build}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --build-dir)
      if [[ -z "${2:-}" ]]; then
        echo "ERROR: --build-dir needs a directory" >&2
        exit 1
      fi
      BUILD_DIR="$2"; shift 2 ;;
    -h|--help) sed -n '2,11p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

# shellcheck source=scripts/artifact-refs.sh
source "${ROOT_DIR}/scripts/artifact-refs.sh"

git_short_sha() {
  if [[ -n "${NEAT_APPS_ARTIFACT_SHORT_SHA:-}" ]]; then
    printf '%.7s\n' "${NEAT_APPS_ARTIFACT_SHORT_SHA}"
    return 0
  fi
  if [[ -n "${GITHUB_SHA:-}" ]]; then
    printf '%.7s\n' "${GITHUB_SHA}"
    return 0
  fi
  if command -v git >/dev/null 2>&1 && git -C "${ROOT_DIR}" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    git -C "${ROOT_DIR}" rev-parse --short HEAD
    return 0
  fi
  echo "local"
}

git_branch_key() {
  local raw="local"
  if [[ -n "${NEAT_APPS_ARTIFACT_BRANCH_KEY:-}" ]]; then
    sanitize_branch_key "${NEAT_APPS_ARTIFACT_BRANCH_KEY}"
    return 0
  fi
  if [[ -n "${GITHUB_HEAD_REF:-}" ]]; then
    sanitize_branch_key "${GITHUB_HEAD_REF}"
    return 0
  fi
  if [[ -n "${GITHUB_REF_NAME:-}" ]]; then
    sanitize_branch_key "${GITHUB_REF_NAME}"
    return 0
  fi
  if command -v git >/dev/null 2>&1 && git -C "${ROOT_DIR}" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    raw="$(git -C "${ROOT_DIR}" rev-parse --abbrev-ref HEAD 2>/dev/null || echo local)"
  fi
  sanitize_branch_key "${raw}"
}

tag_version() {
  local tag
  tag="$(current_dependency_tag)"
  if [[ -z "${tag}" ]]; then
    return 1
  fi
  if [[ "${tag}" =~ ^v[0-9] ]]; then
    tag="${tag#v}"
  fi
  printf '%s\n' "${tag}"
}

artifact_version() {
  if tag_version; then
    return 0
  fi
  git_short_sha
}

package_distribution() {
  local build_path="${ROOT_DIR}/${BUILD_DIR}"
  if [[ "${BUILD_DIR}" = /* ]]; then
    build_path="${BUILD_DIR}"
  fi
  local stage_dir test_stage_dir
  local branch_key version archive_name archive_path apps_ref apps_spec
  local test_archive_path="${ROOT_DIR}/neat-apps-tests.tar.gz"

  if [[ ! -d "${build_path}" ]]; then
    echo "ERROR: build directory not found: ${build_path}" >&2
    return 1
  fi

  branch_key="$(git_branch_key)"
  version="$(artifact_version)"
  archive_name="neat-apps-${branch_key}-${version}.tar.gz"
  archive_path="${ROOT_DIR}/${archive_name}"
  stage_root="$(mktemp -d /tmp/neat-apps-package.XXXXXX)"
  trap 'rm -rf "${stage_root:-}"' EXIT
  stage_dir="${stage_root}/prebuilt-apps"
  test_stage_dir="${stage_root}/neat-apps-tests"

  # cmake/Packaging.cmake, examples/CMakeLists.txt, and cmake/ExampleModule.cmake declare
  # what each archive ships.
  cmake --install "${build_path}" --component runtime --prefix "${stage_dir}" >/dev/null
  cmake --install "${build_path}" --component tests --prefix "${test_stage_dir}" >/dev/null
  # FILES_MATCHING creates the folders whose files it skips.
  find "${stage_root}" -mindepth 1 -type d -empty -delete

  if [[ ! -f "${NEAT_CORE_METADATA}" ]]; then
    echo "ERROR: missing resolved Core metadata: ${NEAT_CORE_METADATA}" >&2
    return 1
  fi
  mkdir -p "${stage_dir}/deps"
  cp "${NEAT_CORE_METADATA}" "${stage_dir}/deps/neat-core.json"
  apps_ref="${NEAT_APPS_ARTIFACT_BRANCH_KEY:-${GITHUB_HEAD_REF:-${GITHUB_REF_NAME:-}}}"
  if [[ -z "${apps_ref}" ]] && command -v git >/dev/null 2>&1; then
    apps_ref="$(git -C "${ROOT_DIR}" rev-parse --abbrev-ref HEAD 2>/dev/null || true)"
  fi
  if [[ -z "${apps_ref}" ]]; then
    echo "ERROR: unable to determine the Apps source ref." >&2
    return 1
  fi
  apps_spec="${GITHUB_SHA:-}"
  if [[ -z "${apps_spec}" ]] && command -v git >/dev/null 2>&1; then
    apps_spec="$(git -C "${ROOT_DIR}" rev-parse HEAD 2>/dev/null || true)"
  fi
  if [[ -z "${apps_spec}" ]]; then
    echo "ERROR: unable to determine the Apps source commit." >&2
    return 1
  fi
  python3 - "${stage_dir}" "${apps_ref}" "${apps_spec}" <<'PY'
import json
import sys
from pathlib import Path

stage = Path(sys.argv[1])
ref, spec = sys.argv[2:]
with (stage / "deps/neat-apps.json").open("w", encoding="utf-8") as handle:
    json.dump({"neat-apps": {"ref": ref, "spec": spec}}, handle, indent=2)
    handle.write("\n")

# The bundle omits the portal. Link each diagram and preview to the revision we built.
assets = f"https://raw.githubusercontent.com/sima-neat/apps/{spec}/portal/assets/examples/"
for readme in stage.glob("examples/*/*/README.md"):
    text = readme.read_text(encoding="utf-8")
    readme.write_text(text.replace("../../../portal/assets/examples/", assets), encoding="utf-8")
PY

  # Each binary ctest runs ships in the test bundle under a name tests/test.sh runs, or the
  # CI test run misses it.
  python3 - "${build_path}" "${test_stage_dir}" <<'PY'
import json
import subprocess
import sys
from pathlib import Path

build, stage = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
listing = subprocess.run(
    ["ctest", "--show-only=json-v1"], cwd=build, check=True, capture_output=True, text=True
).stdout
missing = []
for test in json.loads(listing)["tests"]:
    command = Path(test["command"][0]).resolve()
    if build not in command.parents:
        continue
    shipped = stage / command.parent.relative_to(build) / "tests/cpp" / command.name
    if not command.name.endswith(("_unit_test", "_e2e_test")) or not shipped.is_file():
        missing.append(command.name)
if missing:
    sys.exit("ERROR: tests/test.sh cannot run these test binaries from the test bundle: "
             + ", ".join(sorted(missing)))
PY

  tar -czf "${archive_path}" -C "${stage_root}" "$(basename "${stage_dir}")"
  tar -czf "${test_archive_path}" -C "${stage_root}" "$(basename "${test_stage_dir}")"

  echo ""
  echo "Distribution packages created:"
  echo "  ${archive_path}"
  echo "  ${test_archive_path}"
}

package_distribution
