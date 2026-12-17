#!/usr/bin/env bash
# Stage the runtime bundle customers get from build/ into staged-apps/.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
BUNDLE="${ROOT_DIR}/staged-apps"

if [[ $# -gt 0 ]]; then
  echo "Usage: stage_bundle.sh"
  echo "Run ./build.sh --build-dir build first. Models and run outputs in staged-apps/ stay."
  [[ "$1" == -h || "$1" == --help ]] && exit 0 || exit 2
fi

cd "${ROOT_DIR}"
[[ -f build/cmake_install.cmake ]] || {
  echo "ERROR: build/ holds no build. Run ./build.sh --build-dir build first." >&2
  exit 1
}

# Install next to the bundle, so a failed install leaves the last good bundle in place.
mkdir -p "${BUNDLE}"
FRESH="$(mktemp -d "${BUNDLE}/.stage.XXXXXX")"
trap 'rm -rf "${FRESH}"' EXIT
cmake --install build --component runtime --prefix "${FRESH}" >/dev/null

COUNT="$(find "${FRESH}/examples" -path '*/src/cpp/pre-built/*' -type f | wc -l)"
[[ "${COUNT}" -gt 0 ]] || { echo "ERROR: the build holds no C++ executable." >&2; exit 1; }

# Each folder is replaced whole, so a file the checkout no longer has does not stay.
for path in "${FRESH}"/*; do
  rm -rf "${BUNDLE:?}/${path##*/}"
  mv "${path}" "${BUNDLE}/"
done

echo "bundle: ${BUNDLE} (${COUNT} C++ executables)"
if COMMIT="$(git rev-parse --short HEAD 2>/dev/null)"; then
  echo "source: commit ${COMMIT}, $(git status --short | wc -l) uncommitted changes"
else
  echo "source: a copy without .git, so its commit is unknown here"
fi
