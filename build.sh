#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEPS_DIR="${NEAT_APPS_TEST_DEPS_DIR:-${ROOT_DIR}/deps}"
APPS_MANIFEST="${DEPS_DIR}/manifest.json"
NEAT_CORE_METADATA="${DEPS_DIR}/neat-core.json"

BUILD_DIR="${BUILD_DIR:-build}"
BUILD_TYPE="${BUILD_TYPE:-Release}"
CLEAN=0
BUILD_CPP=ON
INSTALL_CORE=0
ONLY_INSTALL=0
ONLY_RESOLVE=0
NEAT_CORE_OVERRIDE=""

usage() {
  cat <<'EOF'
Usage: ./build.sh [options]

Options:
  --build-dir <dir>         Build directory (default: build)
  --debug                   Use Debug build
  --release                 Use Release build (default)
  --clean                   Remove build directory before configure
  --no-cpp                  Skip C++ example build (layout/metadata only)
  --all                     Install NEAT core SDK, build apps, then package (scripts/ci/package-apps.sh)
  --only-install-neat-core  Install NEAT core SDK and exit (no build)
  --only-resolve-neat-core  Write deps/neat-core.json, print it as <ref>-<spec>, and exit
                            (no install, no build)
  --neat-core-version <ref>-<spec>
                            Override deps/manifest.json neat-core for one run
  -h, --help                Show help

Environment:
  NEAT_VULCAN_ENV           Core artifact environment: production (default), staging, or dev
  SIMA_NEAT_BASE_URL        Core artifact base URL instead of the environment's (sima-cli reads it)
  SIMA_CLI_BIN              Path to sima-cli binary (default: sima-cli)
  NEAT_APPS_DEPENDENCY_BRANCH
                            Dependency branch for snap manifest neat-core
  NEAT_SYNC_SYSROOT         Set to ON to align the eLxr SDK sysroot with the selected Core artifact
  CMAKE_TOOLCHAIN_FILE      Optional CMake toolchain file (auto-detected for cross)
  SYSROOT                   Target sysroot (used by the default cross toolchain file)
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --build-dir) BUILD_DIR="$2"; shift 2 ;;
    --debug) BUILD_TYPE=Debug; shift ;;
    --release) BUILD_TYPE=Release; shift ;;
    --clean) CLEAN=1; shift ;;
    --no-cpp) BUILD_CPP=OFF; shift ;;
    --all) INSTALL_CORE=1; shift ;;
    --only-install-neat-core) INSTALL_CORE=1; ONLY_INSTALL=1; shift ;;
    --only-resolve-neat-core) INSTALL_CORE=1; ONLY_RESOLVE=1; shift ;;
    --neat-core-version)
      if [[ $# -lt 2 || -z "$2" ]]; then
        echo "ERROR: --neat-core-version takes a <ref>-<spec> value (example: main-latest)." >&2
        exit 1
      fi
      NEAT_CORE_OVERRIDE="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage; exit 1 ;;
  esac
done

# ---------------------------------------------------------------------------
# NEAT core install
# ---------------------------------------------------------------------------

ensure_neat_core() {
  local core_script="${ROOT_DIR}/scripts/install-neat-core.sh" selected
  selected="$("${core_script}" resolve ${NEAT_CORE_OVERRIDE:+--neat-core-version "${NEAT_CORE_OVERRIDE}"})"
  read -r NEAT_CORE_REF NEAT_CORE_SPEC <<<"${selected}"
  if [[ "${ONLY_RESOLVE}" -eq 1 ]]; then
    # The only stdout line, in the form --neat-core-version takes.
    echo "${NEAT_CORE_REF}-${NEAT_CORE_SPEC}"
    exit 0
  fi

  # A sysroot update replaces a Core install in the sysroot, so the sync runs first.
  if [[ "${NEAT_SYNC_SYSROOT:-OFF}" == "ON" ]]; then
    "${ROOT_DIR}/scripts/ci/sync-sdk-sysroot.sh" "${NEAT_CORE_REF}-${NEAT_CORE_SPEC}"
  fi
  "${core_script}" install
}

if [[ "${INSTALL_CORE}" -eq 1 ]]; then
  ensure_neat_core
fi

if [[ "${ONLY_INSTALL}" -eq 1 ]]; then
  exit 0
fi

# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------

echo ""
echo "  NEAT Apps Build"
echo "  ==============="
echo "  Build directory       : ${BUILD_DIR}"
echo "  Build type            : ${BUILD_TYPE}"
echo "  Build C++ examples    : ${BUILD_CPP}"
echo "  Install NEAT core     : $(if [[ "${INSTALL_CORE}" -eq 1 ]]; then echo "ON"; else echo "OFF (use --all to enable)"; fi)"
if [[ "${INSTALL_CORE}" -eq 1 ]]; then
  echo "  NEAT core target      : ${NEAT_CORE_REF}:${NEAT_CORE_SPEC}"
else
  echo "  NEAT core target      : installed SDK core (not resolved during local build)"
fi
echo ""

if [[ "${CLEAN}" -eq 1 ]]; then
  echo "  Cleaning ${BUILD_DIR}..."
  rm -rf "${BUILD_DIR}"
fi

# Auto-enable repo toolchain for cross builds unless caller already set one.
TOOLCHAIN_FILE="${CMAKE_TOOLCHAIN_FILE:-}"
DEFAULT_CROSS_TOOLCHAIN="${ROOT_DIR}/cmake/toolchains/aarch64-modalix.cmake"
if [[ -z "${TOOLCHAIN_FILE}" ]]; then
  if [[ -n "${SYSROOT:-}" || -n "${CROSS_COMPILE:-}" || "${CC:-}" == *aarch64-linux-gnu* || "${CXX:-}" == *aarch64-linux-gnu* ]]; then
    if [[ -f "${DEFAULT_CROSS_TOOLCHAIN}" ]]; then
      TOOLCHAIN_FILE="${DEFAULT_CROSS_TOOLCHAIN}"
    fi
  fi
fi

echo "  Toolchain file         : ${TOOLCHAIN_FILE:-"(none)"}"

if [[ -n "${TOOLCHAIN_FILE}" ]]; then
  cmake -S . -B "${BUILD_DIR}" \
    -DCMAKE_BUILD_TYPE="${BUILD_TYPE}" \
    -DBUILD_TESTING=ON \
    -DSIMANEAT_APPS_BUILD_CPP="${BUILD_CPP}" \
    -DCMAKE_TOOLCHAIN_FILE="${TOOLCHAIN_FILE}"
else
  cmake -S . -B "${BUILD_DIR}" \
    -DCMAKE_BUILD_TYPE="${BUILD_TYPE}" \
    -DBUILD_TESTING=ON \
    -DSIMANEAT_APPS_BUILD_CPP="${BUILD_CPP}"
fi

if [[ "${BUILD_CPP}" == "ON" ]]; then
  cmake --build "${BUILD_DIR}" -j"$(nproc 2>/dev/null || echo 8)"
else
  echo "C++ build disabled; configure completed."
fi

if [[ "${INSTALL_CORE}" -eq 1 ]]; then
  bash "${ROOT_DIR}/scripts/ci/package-apps.sh" --build-dir "${BUILD_DIR}"
fi
