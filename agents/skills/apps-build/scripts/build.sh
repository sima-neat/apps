#!/usr/bin/env bash
# Build this checkout and stage the runtime bundle customers get in prebuilt-apps/.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
BUNDLE="${ROOT_DIR}/prebuilt-apps"

usage() {
  cat <<'EOT'
Usage: build.sh [--clean]

  --clean  Remove build/ first. Required after the installed Core changed, because CMake keeps
           the Core it found first.

Run it in the Palette SDK or on the DevKit. It runs ./build.sh, then installs the runtime
bundle to prebuilt-apps/. It replaces the bundle's files and keeps prebuilt-apps/models/ and
prebuilt-apps/sandbox/.
EOT
}

ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --clean) ARGS+=(--clean); shift ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; echo "ERROR: unknown argument: $1" >&2; exit 2 ;;
  esac
done

cd "${ROOT_DIR}"
BUILD_DIR=build ./build.sh "${ARGS[@]+"${ARGS[@]}"}"

# cmake --install never deletes, so a file the checkout no longer has would stay. deps/ names the
# release and the Core of a bundle sima-cli installed here before, which this build replaces.
rm -rf "${BUNDLE}/deps" "${BUNDLE}/assets" "${BUNDLE}/examples" "${BUNDLE}/scripts" "${BUNDLE}/support"
cmake --install build --component runtime --prefix "${BUNDLE}" >/dev/null

COUNT="$(find "${BUNDLE}/examples" -path '*/src/cpp/pre-built/*' -type f | wc -l)"
[[ "${COUNT}" -gt 0 ]] || { echo "ERROR: the bundle holds no C++ executable." >&2; exit 1; }
echo
echo "bundle: ${BUNDLE} (${COUNT} C++ executables)"
if COMMIT="$(git rev-parse --short HEAD 2>/dev/null)"; then
  echo "source: commit ${COMMIT}, $(git status --short | wc -l) uncommitted changes"
else
  echo "source: a copy without .git, so its commit is unknown here"
fi
