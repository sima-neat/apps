#!/usr/bin/env bash
# Fetch one example of the bundle `sima-cli neat install apps@<ref>` installs, laid out as in
# prebuilt-apps/ so the example's README commands run unchanged from the destination folder.
set -euo pipefail

usage() {
  cat <<'USAGE'
Usage: get-example.sh [--ref <branch|tag>] [--dest <dir>] [--force] <example>
  <example>  name (single-stream-object-detector) or path (object-detection/<name>)
  --ref      branch or tag the bundle was published from (default: main, latest build);
             --branch is the same option
  --dest     destination folder (default: ./<example name>)
  --force    replace a folder this script fetched, keeping only its models/
Environment: NEAT_APPS_BRANCH (--ref), NEAT_APPS_EXAMPLE_DEST_DIR (--dest),
  NEAT_APPS_ARTIFACTS_URL (default https://artifacts.neat.sima.ai),
  NEAT_APPS_ARCHIVE_URL (a bundle .tar.gz URL or local path, used without the index or a checksum)
USAGE
}

# Copy or download $1 to $2.
fetch() {
  if [[ -f "$1" ]]; then cp "$1" "$2"
  elif command -v curl >/dev/null; then curl -fsSL --retry 3 -o "$2" "$1"
  elif command -v wget >/dev/null; then wget -q -O "$2" "$1"
  else echo "curl or wget is required." >&2; return 1; fi
}

# A failed or interrupted swap leaves the old folder in the stage, so put it back with its
# models/. If that fails too, keep the stage and say where the old folder is.
cleanup() {
  rm -rf "${TMP}" || echo "Could not remove ${TMP}." >&2
  [[ -n "${STAGE}" ]] || return 0
  if [[ -e "${STAGE}/old" && ! -e "${DEST}" ]]; then
    if { [[ ! -d "${STAGE}/new/models" ]] \
          || mv -- "${STAGE}/new/models" "${STAGE}/old/models"; } \
        && mv -- "${STAGE}/old" "${DEST}"; then
      echo "Could not replace ${DEST}. It is unchanged." >&2
    else
      echo "Could not replace ${DEST}. The old folder and its models/ are in ${STAGE}." >&2
      return 0
    fi
  fi
  rm -rf "${STAGE}" || echo "Could not remove ${STAGE}." >&2
}

# All work happens in main, so a download of this script that stops early runs nothing.
main() {
  local ref="${NEAT_APPS_BRANCH:-main}" force=0 example=""
  local base="${NEAT_APPS_ARTIFACTS_URL:-https://artifacts.neat.sima.ai}/apps"
  DEST="${NEAT_APPS_EXAMPLE_DEST_DIR:-}"
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --ref|--branch|--dest) [[ $# -ge 2 ]] || { echo "$1 needs a value." >&2; exit 2; }
        if [[ "$1" == --dest ]]; then DEST="$2"; else ref="$2"; fi; shift 2 ;;
      --force) force=1; shift ;;
      -h|--help) usage; exit 0 ;;
      -*) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
      *) [[ -z "${example}" ]] || { echo "Only one example at a time." >&2; exit 2; }; example="$1"; shift ;;
    esac
  done
  [[ -n "${example}" ]] || { usage >&2; exit 2; }
  example="${example#examples/}"
  example="${example%/}"
  case "${example}" in
    genai-studio|multimodal-assistant|multimodal-assist|genai/multimodal-assistant) example=neat-genai-studio ;;
  esac
  DEST="${DEST:-$(basename "${example}")}"

  if [[ -e "${DEST}" ]]; then
    if [[ "${force}" -ne 1 ]]; then
      echo "Destination exists: ${DEST} (remove it, or use --force or --dest)." >&2; exit 1
    fi
    # --force replaces an empty folder, or one example this script fetched, which has
    # deps/neat-apps.json. It never replaces a file, a sima-cli install, or another folder.
    local -a held=("${DEST}"/examples/*/*/)
    if [[ ! -d "${DEST}" ]] || { [[ -n "$(ls -A "${DEST}")" ]] \
        && [[ ! -f "${DEST}/deps/neat-apps.json" || ${#held[@]} -gt 1 ]]; }; then
      echo "Refusing to replace ${DEST}: --force replaces only one example this script fetched." \
        "Move the folder away and fetch again." >&2
      exit 1
    fi
  fi

  TMP="$(mktemp -d)"
  local url="${NEAT_APPS_ARCHIVE_URL:-}" sum="" key build name
  if [[ -z "${url}" ]]; then
    # The index keys a ref by its URL-encoded name, encoded once more in the path (/ -> %252F).
    key="${base}/${ref//\//%252F}"
    fetch "${key}/latest.tag" "${TMP}/tag" || {
      echo "Cannot read ${key}/latest.tag: check the network, or pick a published ref: ${base}/branches.json" >&2
      exit 1
    }
    build="$(tr -d '[:space:]' < "${TMP}/tag")"
    fetch "${key}/${build}/metadata.json" "${TMP}/metadata.json" \
      || { echo "Cannot read ${key}/${build}/metadata.json" >&2; exit 1; }
    # CI also lists the test overlay. The runtime bundle is the first neat-apps-*.tar.gz.
    name="$(grep -o '"neat-apps-[^"]*\.tar\.gz"' "${TMP}/metadata.json" | head -n1 | tr -d '"' || true)"
    [[ -n "${name}" ]] && sum="$(sed -n "s/.*\"${name//./\\.}\": *\"\([0-9a-f]\{64\}\)\".*/\1/p" "${TMP}/metadata.json")"
    [[ -n "${sum}" ]] || { echo "No bundle or checksum in ${key}/${build}/metadata.json" >&2; exit 1; }
    url="${key}/${build}/${name}"
  fi

  echo "Fetching ${url} ..."
  fetch "${url}" "${TMP}/bundle.tar.gz" || { echo "Download failed: ${url}" >&2; exit 1; }
  if [[ -n "${sum}" ]]; then
    local got
    if command -v sha256sum >/dev/null; then got="$(sha256sum "${TMP}/bundle.tar.gz")"
    else got="$(shasum -a 256 "${TMP}/bundle.tar.gz")"; fi
    [[ "${got%% *}" == "${sum}" ]] || { echo "Checksum mismatch: ${url}" >&2; exit 1; }
  fi
  tar -tzf "${TMP}/bundle.tar.gz" > "${TMP}/list"
  local root all ex
  root="$(awk -F/ 'NR == 1 { print $1 }' "${TMP}/list")"
  all="$(sed -n "s#^${root}/examples/\([^/]*/[^/]*\)/\$#\1#p" "${TMP}/list" | sort)"
  # A bare name matches examples/<category>/<name>/ in any category.
  ex="$(grep -x -e "${example}" -e "[^/]*/${example}" <<< "${all}" || true)"
  if [[ -z "${ex}" || "${ex}" == *$'\n'* ]]; then
    echo "Example not in the bundle: ${example}. Give one of:" >&2
    sed 's/^/  /' <<< "${all}" >&2
    exit 1
  fi
  mkdir "${TMP}/x"
  tar -xzf "${TMP}/bundle.tar.gz" -C "${TMP}/x" "${root}/examples/${ex}"

  # An example whose code or config names another example as <category>/<name> runs it too.
  # A README only mentions it. BusyBox grep has no --exclude, so README.md is dropped after.
  local others hits=""
  others="$(grep -vxF "${ex}" <<< "${all}" | tr '\n' '|' || true)"
  if [[ -n "${others}" ]]; then
    hits="$(grep -rlE "(^|[^A-Za-z0-9_-])(${others%|})([^A-Za-z0-9_-]|\$)" "${TMP}/x" \
      | grep -v '/README\.md$' || true)"
  fi
  [[ -z "${hits}" ]] || { echo "${example} needs the whole bundle: sima-cli neat install apps" >&2; exit 1; }
  # support/, deps/ and this script when the bundle has them, since older bundles lack some,
  # and only the assets/datasets folders the example's files name.
  local -a members=()
  local d
  for d in support deps scripts/get-example.sh; do
    grep -qxF -e "${root}/${d}/" -e "${root}/${d}" "${TMP}/list" && members+=("${root}/${d}")
  done
  while IFS= read -r d; do
    grep -rqE "assets/datasets/${d}([^A-Za-z0-9_-]|\$)" "${TMP}/x" && members+=("${root}/assets/datasets/${d}")
  done < <(sed -n "s#^${root}/assets/datasets/\([^/]*\)/.*#\1#p" "${TMP}/list" | sort -u)
  # The images' licenses require their attribution, which SOURCES.md holds, to travel with them.
  if [[ " ${members[*]} " == *" ${root}/assets/datasets/"* ]] \
    && grep -qxF "${root}/assets/datasets/SOURCES.md" "${TMP}/list"; then
    members+=("${root}/assets/datasets/SOURCES.md")
  fi
  [[ ${#members[@]} -eq 0 ]] || tar -xzf "${TMP}/bundle.tar.gz" -C "${TMP}/x" "${members[@]}"

  # Build the folder next to the destination, so the swap is a rename on one file system.
  mkdir -p "$(dirname -- "${DEST}")"
  STAGE="$(mktemp -d "$(dirname -- "${DEST}")/.get-example.XXXXXX")"
  mv -- "${TMP}/x/${root}" "${STAGE}/new"
  if [[ -e "${DEST}" ]]; then
    mv -- "${DEST}" "${STAGE}/old"
    if [[ -d "${STAGE}/old/models" ]]; then
      mv -- "${STAGE}/old/models" "${STAGE}/new/models"
    fi
  fi
  mv -- "${STAGE}/new" "${DEST}"
  echo ""
  echo "Created ${DEST} (bundle $(basename "${url}"))."
  printf 'Next: cd %q; APP_DIR=%q\n' "${DEST}" "examples/${ex}"
  echo "      then follow \${APP_DIR}/README.md and run its commands from ${DEST}, as from prebuilt-apps/."
}

TMP="" STAGE="" DEST=""
trap cleanup EXIT
main "$@"
