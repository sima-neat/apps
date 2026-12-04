#!/usr/bin/env bash
# Selects the Neat Core this Apps checkout builds against and installs it with sima-cli.
# build.sh runs "resolve", then "install" unless --only-resolve-neat-core is given.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEPS_DIR="${NEAT_APPS_TEST_DEPS_DIR:-${ROOT_DIR}/deps}"
APPS_MANIFEST="${DEPS_DIR}/manifest.json"
NEAT_CORE_METADATA="${DEPS_DIR}/neat-core.json"
NEAT_VULCAN_ENV="${NEAT_VULCAN_ENV:-production}"

# shellcheck source=scripts/artifact-refs.sh
source "${ROOT_DIR}/scripts/artifact-refs.sh"

usage() {
  echo "Usage: scripts/install-neat-core.sh resolve [--neat-core-version <ref>-<spec>] | install"
  echo "build.sh runs it. See ./build.sh --help and CONTRIBUTING.md \"Dependency Selection\"."
}

resolve_sima_cli_bin() {
  if [[ -n "${SIMA_CLI_BIN:-}" && -x "${SIMA_CLI_BIN}" ]]; then
    printf '%s\n' "${SIMA_CLI_BIN}"
    return 0
  fi
  if command -v sima-cli >/dev/null 2>&1; then
    command -v sima-cli
    return 0
  fi
  local candidate
  for candidate in \
    /data/sima-cli/.venv/bin/sima-cli \
    "${HOME}/.local/bin/sima-cli" \
    "${HOME}/sima-cli/.venv/bin/sima-cli" \
    /opt/sima-cli/.venv/bin/sima-cli \
    /opt/bin/sima-cli; do
    if [[ -x "${candidate}" ]]; then
      printf '%s\n' "${candidate}"
      return 0
    fi
  done
  echo "ERROR: Installing NEAT core requires sima-cli on PATH or SIMA_CLI_BIN." >&2
  return 1
}

# Prints "snap", or the ref and spec on two lines.
select_core_ref() {
  python3 - "${APPS_MANIFEST}" "$1" <<'PY'
import json
import sys

path, override = sys.argv[1:]


def fail(message):
    print(f"ERROR: {message}", file=sys.stderr)
    raise SystemExit(1)


def split(value, label, colon=True):
    if colon and ":" in value:
        ref, spec = value.split(":", 1)
    elif "-" in value:
        ref, spec = value.rsplit("-", 1)
    else:
        fail(f"{label} must use branch-version (example: main-latest).")
    if not ref or not spec:
        fail(f"{label} must provide exactly one non-empty branch and version.")
    return ref, spec


try:
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
except FileNotFoundError:
    fail(f"Missing manifest: {path}")
except json.JSONDecodeError as exc:
    fail(f"Invalid JSON in {path}: {exc}")

neat_core = data.get("neat-core")
if isinstance(neat_core, str):
    value = neat_core.strip()
    selection = split(value, f"{path} neat-core") if value else None
elif isinstance(neat_core, dict):
    policy = str(neat_core.get("policy", "")).strip().lower()
    if policy and policy != "snap":
        fail(f"unsupported neat-core.policy in {path}: {policy!r}")
    ref = str(neat_core.get("branch", neat_core.get("ref", ""))).strip()
    if not policy and not ref:
        fail(f"{path} neat-core object must define policy=snap or branch/ref.")
    selection = None if policy else (ref, str(neat_core.get("spec", "")).strip() or "latest")
else:
    fail(f"{path} must define neat-core as a string or dependency object.")

if override:
    selection = split(override, "--neat-core-version", colon=False)
print("snap" if selection is None else "\n".join(selection))
PY
}

current_dependency_branch() {
  if [[ -n "${NEAT_APPS_DEPENDENCY_BRANCH:-}" ]]; then
    printf '%s\n' "${NEAT_APPS_DEPENDENCY_BRANCH}"
  elif [[ -n "${GITHUB_HEAD_REF:-}" ]]; then
    printf '%s\n' "${GITHUB_HEAD_REF}"
  elif [[ "${GITHUB_REF_TYPE:-}" != "tag" && -n "${GITHUB_REF_NAME:-}" ]]; then
    printf '%s\n' "${GITHUB_REF_NAME}"
  elif command -v git >/dev/null 2>&1 && git -C "${ROOT_DIR}" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    if ! git -C "${ROOT_DIR}" rev-parse --abbrev-ref HEAD 2>/dev/null; then
      echo "ERROR: git names no branch for ${ROOT_DIR}. Set NEAT_APPS_DEPENDENCY_BRANCH." >&2
      return 1
    fi
  else
    echo "develop"
  fi
}

# Prints SIMA_CLI_CHECK_FOR_UPDATE for one sima-cli call. sima-cli first asks whether to
# update itself, and the question aborts the call when no terminal can answer it.
update_check() {
  local accept="${SIMA_CLI_AUTO_ACCEPT_UPDATE:-}"
  if [[ -n "${SIMA_CLI_CHECK_FOR_UPDATE:-}" ]]; then
    printf '%s\n' "${SIMA_CLI_CHECK_FOR_UPDATE}"
  elif [[ "${accept,,}" =~ ^(1|true|yes|on)$ || ( "${1:-}" == "terminal" && -t 0 ) ]]; then
    echo 1
  else
    echo 0
  fi
}

# Prints deps/manifest.json's platform-version, or nothing when it names none.
manifest_platform_version() {
  python3 - "${APPS_MANIFEST}" <<'PY'
import json
import sys

try:
    with open(sys.argv[1], encoding="utf-8") as handle:
        value = json.load(handle).get("platform-version")
except (OSError, json.JSONDecodeError):
    value = None
print(value.strip() if isinstance(value, str) else "")
PY
}

# Reads the resolved Core's published metadata and answers whether it supports the
# platform release Apps pins. Prints the Core version on the first line and the
# platform releases it names on the second. Exits 0 when the pinned release is
# supported or the Core restricts no platform, 2 when the Core names platforms and
# none of them accepts the pinned release, and 3 when the metadata cannot be read,
# printing the reason instead.
core_supports_platform() {
  python3 - "$1" "$2" <<'PY'
import json
import re
import sys
import urllib.request

metadata_url, pinned = sys.argv[1:]

VERSION = r"v?\d+(?:\.\d+)*"
# sima-cli applies the same grammar in sima_cli/install/compatibility.py: a spec is
# comma-separated clauses, each an optional operator and a dotted version, compared
# as integer tuples padded to the same width.
CLAUSE = re.compile(r"\s*(>=|<=|==|=|>|<)?\s*({})\s*".format(VERSION))


def as_tuple(value):
    return tuple(int(part) for part in value.lstrip("v").split("."))


def accepts(spec, version):
    for clause in spec.split(","):
        match = CLAUSE.fullmatch(clause)
        if not match:
            return False
        operator, target = match.groups()
        left, right = as_tuple(version), as_tuple(target)
        width = max(len(left), len(right))
        left += (0,) * (width - len(left))
        right += (0,) * (width - len(right))
        if not {None: left == right, "=": left == right, "==": left == right,
                ">": left > right, ">=": left >= right,
                "<": left < right, "<=": left <= right}[operator]:
            return False
    return True


if not re.fullmatch(VERSION, pinned):
    print(f"platform-version {pinned!r} is not a plain version")
    raise SystemExit(3)
try:
    with urllib.request.urlopen(metadata_url, timeout=60) as response:
        metadata = json.load(response)
except Exception as exc:
    print(exc)
    raise SystemExit(3)

print(str(metadata.get("version") or "unknown version"))
# Only "palette" and "board" entries carry a platform release in "version"; a
# "host" entry names operating systems under "versions" instead.
specs = [str(entry.get("version", "")).strip()
         for entry in metadata.get("platforms", [])
         if isinstance(entry, dict)
         and str(entry.get("type", "")).lower() in ("palette", "board")]
specs = list(dict.fromkeys(spec for spec in specs if spec))
if not specs:
    raise SystemExit(0)
print(", ".join(specs))
raise SystemExit(0 if any(accepts(spec, pinned) for spec in specs) else 2)
PY
}

core_lookup() {
  SIMA_CLI_CHECK_FOR_UPDATE="$(update_check)" "${SIMA_CLI}" neat install --env "${NEAT_VULCAN_ENV}" \
    -t minimal --json "core@$1:$2" </dev/null 2>"${LOOKUP_ERR}"
}

lookup_failed() {
  cat "${LOOKUP_ERR}" >&2
  echo "ERROR: Cannot resolve NEAT core artifact core@$1:$2 in ${NEAT_VULCAN_ENV}." >&2
  exit 1
}

resolve_neat_core() {
  local selection ref spec fallback=0 fell_back_from="" output resolved revision
  local metadata_url tag branch="" pinned support status core_version supported
  # A failed resolve must not leave an earlier record for install to use.
  rm -f "${NEAT_CORE_METADATA}"
  selection="$(select_core_ref "$1")"
  if [[ "${selection}" == "snap" ]]; then
    # An Apps tag needs the Core release of the same name, so it never falls back.
    tag="$(current_dependency_tag)"
    if [[ -z "${tag}" ]]; then
      branch="$(current_dependency_branch)"
    fi
    ref="${tag:-${branch}}"
    spec="latest"
    [[ -n "${tag}" || "${branch}" == "main" || "${branch}" == "develop" ]] || fallback=1
  else
    ref="$(sed -n 1p <<<"${selection}")"
    spec="$(sed -n 2p <<<"${selection}")"
  fi

  LOOKUP_ERR="$(mktemp "${TMPDIR:-/tmp}/neat-apps-core-lookup.XXXXXX")"
  trap 'rm -f "${LOOKUP_ERR}"' EXIT
  if ! output="$(core_lookup "${ref}" "${spec}")"; then
    # Only a branch Core never published falls back. Other errors fail the build.
    if [[ "${fallback}" -eq 0 ]] || ! grep -Eq 'latest\.tag failed: 40[34]' "${LOOKUP_ERR}"; then
      lookup_failed "${ref}" "${spec}"
    fi
    echo "No NEAT core artifact found for dependency branch '${ref}'; using develop-latest." >&2
    fell_back_from="${ref}"
    ref="develop"
    output="$(core_lookup "${ref}" "${spec}")" || lookup_failed "${ref}" "${spec}"
  fi

  resolved="$(RESOLVE_OUTPUT="${output}" python3 - <<'PY'
import json
import os

text = os.environ["RESOLVE_OUTPUT"]
try:
    payload = json.loads(text[text.index("{"):])
    print(payload["resolved_spec"], payload["metadata_url"], sep="\n")
except (ValueError, KeyError):
    raise SystemExit("ERROR: sima-cli printed no Core metadata.")
PY
  )"
  revision="$(sed -n 1p <<<"${resolved}")"
  metadata_url="$(sed -n 2p <<<"${resolved}")"
  # sima-cli names an exact revision's URL without fetching it.
  if [[ "${spec}" != "latest" ]]; then
    python3 - "${metadata_url}" <<'PY' || {
import sys
import urllib.request

try:
    urllib.request.urlopen(sys.argv[1], timeout=60).close()
except Exception as exc:
    raise SystemExit(str(exc))
PY
      echo "ERROR: cannot fetch NEAT core metadata '${ref}-${spec}': ${metadata_url}" >&2
      return 1
    }
  fi

  # Only the fallback resolves a Core nobody asked for. develop's Core can be built
  # for a later platform than the one Apps pins, and its Neat would then fail to load
  # on the target board, so check it before the build links against it.
  pinned=""
  if [[ -n "${fell_back_from}" ]]; then
    pinned="$(manifest_platform_version)"
  fi
  if [[ -n "${pinned}" ]]; then
    status=0
    support="$(core_supports_platform "${metadata_url}" "${pinned}")" || status=$?
    if [[ "${status}" -eq 2 ]]; then
      core_version="$(sed -n 1p <<<"${support}")"
      supported="$(sed -n 2p <<<"${support}")"
      echo "ERROR: develop-latest NEAT core core@${ref}:${revision} (${core_version}) supports" \
        "platform ${supported}, but ${APPS_MANIFEST} pins platform-version ${pinned}." >&2
      echo "       Core publishes no artifact for branch '${fell_back_from}', so the build fell" \
        "back to develop-latest, which can link a different Neat ABI than the target board has." >&2
      echo "       Build against a Core for platform ${pinned} instead: pass" \
        "--neat-core-version <ref>-<revision> (a release-<major>.<minor> or v<version> Core)," \
        "or set neat-core.ref in ${APPS_MANIFEST}." >&2
      return 1
    fi
    if [[ "${status}" -ne 0 ]]; then
      echo "WARNING: cannot check develop-latest NEAT core core@${ref}:${revision} against the" \
        "pinned platform-version ${pinned}: ${support}" >&2
      echo "         A develop-latest Core can link a different Neat ABI than the target board has." >&2
    fi
  fi

  mkdir -p "${DEPS_DIR}"
  python3 - "${NEAT_CORE_METADATA}" "${ref}" "${revision}" <<'PY'
import json
import sys

path, ref, spec = sys.argv[1:]
with open(path, "w", encoding="utf-8") as handle:
    json.dump({"neat-core": {"ref": ref, "spec": spec}}, handle, indent=2)
    handle.write("\n")
PY
  echo "Selected NEAT core core@${ref}:${revision} (${NEAT_VULCAN_ENV})." >&2
  # The only stdout line, which build.sh reads.
  printf '%s %s\n' "${ref}" "${revision}"
}

install_neat_core() {
  local target status=0
  target="$(python3 -c 'import json, sys; c = json.load(open(sys.argv[1]))["neat-core"]; print("core@" + c["ref"] + ":" + c["spec"])' "${NEAT_CORE_METADATA}")"
  INSTALL_DIR="$(mktemp -d "${TMPDIR:-/tmp}/neat-apps-core-install.XXXXXX")"
  INSTALL_LOG="$(mktemp "${TMPDIR:-/tmp}/neat-apps-sima-cli-install.XXXXXX")"
  trap 'rm -rf "${INSTALL_DIR}" "${INSTALL_LOG}"' EXIT
  echo "Installing NEAT core ${target} (${NEAT_VULCAN_ENV})..."
  (cd "${INSTALL_DIR}" && SIMA_CLI_CHECK_FOR_UPDATE="$(update_check terminal)" \
    "${SIMA_CLI}" neat install --env "${NEAT_VULCAN_ENV}" -d . -t minimal "${target}") 2>&1 | tee "${INSTALL_LOG}" || status=$?
  if [[ "${status}" -ne 0 ]]; then
    return "${status}"
  fi
  # sima-cli exits 0 without installing when Core's installer exits 255, and when the
  # metadata runs no installation script.
  if grep -Fq "Installation script exited" "${INSTALL_LOG}" ||
     ! grep -Fq "Installation completed successfully." "${INSTALL_LOG}"; then
    echo "ERROR: sima-cli did not complete the NEAT core install." >&2
    return 1
  fi
  echo "NEAT core installed successfully (${target})."
}

command_name="${1:-}"
[[ $# -eq 0 ]] || shift
override=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --neat-core-version) override="$2"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 1 ;;
  esac
done

case "${command_name}" in
  resolve) SIMA_CLI="$(resolve_sima_cli_bin)"; resolve_neat_core "${override}" ;;
  install) SIMA_CLI="$(resolve_sima_cli_bin)"; install_neat_core ;;
  -h|--help) usage ;;
  *) usage >&2; exit 1 ;;
esac
