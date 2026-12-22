#!/usr/bin/env bash
# Download model artifacts required by the enabled apps test scope.
#
# Default behavior reads examples/*/*/tests/test-scope.yaml and downloads models for
# enabled Python and C++ e2e tests. Explicit positional arguments are treated as
# modelzoo names for manual one-off downloads.
#
# Usage:
#   ./scripts/download_models.sh
#   ./scripts/download_models.sh --language python --language cpp
#   ./scripts/download_models.sh --scope-file examples --kind e2e
#   ./scripts/download_models.sh --scope-file examples/<category>/<example>/tests/test-scope.yaml \
#     --model yolo26m-w8a8
#   ./scripts/download_models.sh resnet_50

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
MODELS_DIR="${MODELS_DIR:-$ROOT/models}"
SIMA_CLI_BIN="${SIMA_CLI_BIN:-}"
SCOPE_FILE="${ROOT}/examples"
KIND="e2e"
LANGUAGES=()
SELECTED_MODELS=()
POSITIONAL_MODELS=()
SCOPE_PYTHON="${TEST_SCOPE_PYTHON_BIN:-${PYTHON_TEST_BIN:-python3}}"
VERSION_PYTHON="${PYTHON_TEST_BIN:-python3}"
export SIMA_CLI_CHECK_FOR_UPDATE="${SIMA_CLI_CHECK_FOR_UPDATE:-0}"

# Model assets follow the published Model Zoo release, which can lag the platform
# release. modelzoo-version selects it; platform-version is the fallback for
# manifests written before the two versions were separated.
detect_modelzoo_version() {
    "$VERSION_PYTHON" - "$ROOT/deps/manifest.json" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
try:
    manifest = json.loads(path.read_text(encoding="utf-8"))
except FileNotFoundError:
    print(
        f"ERROR: Missing manifest: {path}. Set NEAT_APPS_MODELZOO_VERSION to override.",
        file=sys.stderr,
    )
    raise SystemExit(1)

version = manifest.get("modelzoo-version") or manifest.get("platform-version")
if not isinstance(version, str) or not version.strip():
    print(
        f"ERROR: {path} must define modelzoo-version or platform-version as a non-empty string.",
        file=sys.stderr,
    )
    raise SystemExit(1)
print(version.strip())
PY
}

MODELZOO_VERSION="${NEAT_APPS_MODELZOO_VERSION:-}"

ensure_modelzoo_version() {
    if [[ -z "$MODELZOO_VERSION" ]]; then
        MODELZOO_VERSION="$(detect_modelzoo_version)"
    fi
}

usage() {
    cat <<'EOF'
Usage:
  scripts/download_models.sh [options]
  scripts/download_models.sh <modelzoo-name> [...]

Options:
  --scope-file <path>   Test scope source file or directory (default: examples)
  --kind <kind>         Scope kind to resolve (default: e2e)
  --language <lang>     Scope language to include; repeatable (python, cpp)
  --model <key>         Download this key of the scope's models, whether or not a test
                        selects it; repeatable
  NEAT_APPS_MODELZOO_VERSION can override the Model Zoo version.
  -h, --help            Show help
EOF
}

resolve_sima_cli_bin() {
    if [[ -n "${SIMA_CLI_BIN:-}" ]]; then
        if [[ -x "${SIMA_CLI_BIN}" ]]; then
            printf '%s\n' "${SIMA_CLI_BIN}"
            return 0
        fi
        if command -v "${SIMA_CLI_BIN}" >/dev/null 2>&1; then
            command -v "${SIMA_CLI_BIN}"
            return 0
        fi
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
    return 1
}

ensure_sima_cli_bin() {
    if SIMA_CLI_BIN="$(resolve_sima_cli_bin)"; then
        return 0
    fi
    echo "sima-cli was not found. Set SIMA_CLI_BIN or install sima-cli." >&2
    return 1
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --scope-file)
            SCOPE_FILE="$2"
            shift 2
            ;;
        --kind)
            KIND="$2"
            shift 2
            ;;
        --language)
            LANGUAGES+=("$2")
            shift 2
            ;;
        --model)
            SELECTED_MODELS+=("$2")
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        --)
            shift
            while [[ $# -gt 0 ]]; do
                POSITIONAL_MODELS+=("$1")
                shift
            done
            ;;
        -*)
            echo "Unknown option: $1" >&2
            usage >&2
            exit 1
            ;;
        *)
            POSITIONAL_MODELS+=("$1")
            shift
            ;;
    esac
done

mkdir -p "$MODELS_DIR"

LOCK_DIR="${MODELS_DIR}/.download.lock"
acquire_lock() {
    local waited=0
    while ! mkdir "$LOCK_DIR" 2>/dev/null; do
        if [[ "$waited" -eq 0 ]]; then
            echo "Waiting for model download lock: $LOCK_DIR"
        fi
        waited=$((waited + 2))
        sleep 2
    done
    trap 'rm -rf "$LOCK_DIR"' EXIT
}

model_exists() {
    local model_name="$1"
    local expected_file="${2:-}"
    if [[ -n "$expected_file" && -f "${MODELS_DIR}/${expected_file}" ]]; then
        return 0
    fi

    local base="${model_name##*/}"
    local pattern
    for pattern in \
        "${base}_mpk.tar.gz" \
        "${base}-mpk.tar.gz" \
        "${base}"*_mpk.tar.gz \
        "${base}"*-mpk.tar.gz \
        "${base}.tar.gz"; do
        compgen -G "${MODELS_DIR}/${pattern}" >/dev/null && return 0
    done

    local alt="${base//_/-}"
    for pattern in "${alt}_mpk.tar.gz" "${alt}-mpk.tar.gz" "${alt}"*_mpk.tar.gz "${alt}"*-mpk.tar.gz; do
        compgen -G "${MODELS_DIR}/${pattern}" >/dev/null && return 0
    done
    return 1
}

download_modelzoo_model() {
    local model_id="$1"
    local model_name="$2"
    local expected_file="$3"
    if model_exists "$model_name" "$expected_file"; then
        echo "[skip] $model_id already exists"
        return 0
    fi
    ensure_sima_cli_bin
    ensure_modelzoo_version

    local before
    before=$(find "$MODELS_DIR" -maxdepth 1 -type f -name '*.tar.gz' | wc -l)
    echo "[download] $model_id (modelzoo: $model_name, modelzoo-version: $MODELZOO_VERSION)"
    (cd "$MODELS_DIR" && "$SIMA_CLI_BIN" modelzoo -v "$MODELZOO_VERSION" get "$model_name")

    local after
    after=$(find "$MODELS_DIR" -maxdepth 1 -type f -name '*.tar.gz' | wc -l)
    if [[ "$after" -gt "$before" || -z "$expected_file" || -f "${MODELS_DIR}/${expected_file}" ]]; then
        echo "[ok] $model_id"
        return 0
    fi

    echo "[error] $model_id: no expected model artifact after download" >&2
    return 1
}

download_url_model() {
    local model_id="$1"
    local url="$2"
    local expected_file="$3"
    local tmpdir
    local downloaded_files=()
    if [[ "$url" == *"{modelzoo_version}"* ]]; then
        ensure_modelzoo_version
        url="${url//\{modelzoo_version\}/$MODELZOO_VERSION}"
    fi

    # An unsubstituted placeholder would otherwise reach sima-cli verbatim and
    # fail as an opaque 404 rather than naming the scope file mistake.
    if [[ "$url" == *"{"*"}"* ]]; then
        echo "[error] $model_id has an unsupported URL placeholder: $url" >&2
        return 1
    fi

    if model_exists "$model_id" "$expected_file"; then
        echo "[skip] $model_id already exists"
        return 0
    fi
    ensure_sima_cli_bin

    tmpdir="$(mktemp -d)"
    echo "[download] $model_id (url)"
    if ! (cd "$tmpdir" && "$SIMA_CLI_BIN" download "$url"); then
        echo "[warn] direct URL download failed, trying legacy syntax" >&2
        (cd "$tmpdir" && "$SIMA_CLI_BIN" download url "$url")
    fi

    while IFS= read -r file; do
        downloaded_files+=("$file")
    done < <(find "$tmpdir" -maxdepth 1 -type f | sort)
    if [[ "${#downloaded_files[@]}" -eq 0 ]]; then
        rm -rf "$tmpdir"
        echo "[error] $model_id: no file downloaded from $url" >&2
        return 1
    fi

    local file
    for file in "${downloaded_files[@]}"; do
        mv "$file" "$MODELS_DIR/"
    done
    rm -rf "$tmpdir"

    if model_exists "$model_id" "$expected_file"; then
        echo "[ok] $model_id"
        return 0
    fi

    echo "[error] $model_id downloaded but filename did not match expected patterns" >&2
    return 1
}

download_huggingface_model() {
    local model_id="$1"
    local repo="$2"
    local path="$3"
    echo "[error] $model_id uses Hugging Face source, but Hugging Face downloads are not implemented yet." >&2
    echo "        repo=${repo:-TBD} path=${path:-TBD}" >&2
    return 1
}

download_model_registry_group() {
    local registry_name="$1"
    local registry_ref="$2"
    local registry_spec="$3"
    shift 3
    local resource="models/${registry_name}@${registry_ref}:${registry_spec}"
    local all_present=1
    local row model_id name expected_file ref spec fields

    for row in "$@"; do
        fields=()
        split_tsv_row "$row" fields
        name="${fields[2]:-}"
        expected_file="${fields[4]:-}"
        ref="${fields[7]:-}"
        spec="${fields[8]:-}"
        if [[ "$name" == "$registry_name" && "$ref" == "$registry_ref" && \
              "$spec" == "$registry_spec" && \
              ! -f "${MODELS_DIR}/${expected_file}" ]]; then
            all_present=0
        fi
    done

    if [[ "$all_present" -eq 1 ]]; then
        for row in "$@"; do
            fields=()
            split_tsv_row "$row" fields
            model_id="${fields[0]:-}"
            name="${fields[2]:-}"
            ref="${fields[7]:-}"
            spec="${fields[8]:-}"
            if [[ "$name" == "$registry_name" && "$ref" == "$registry_ref" && \
                  "$spec" == "$registry_spec" ]]; then
                echo "[skip] $model_id already exists"
            fi
        done
        return 0
    fi

    ensure_sima_cli_bin || return 1
    local tmpdir
    if ! tmpdir="$(mktemp -d)"; then
        echo "[error] failed to create temporary directory for $resource" >&2
        return 1
    fi
    echo "[download] $resource (model-registry)"
    local environment_args=()
    if [[ "$registry_ref" != "main" ]]; then
        environment_args+=(--stg)
    fi
    if ! "$SIMA_CLI_BIN" neat install "${environment_args[@]}" "$resource" --install-dir "$tmpdir"; then
        rm -rf "$tmpdir"
        echo "[error] failed to install model-registry resource $resource" >&2
        return 1
    fi

    local failed=0
    local installed_file destination destination_dir staged_file
    for row in "$@"; do
        fields=()
        split_tsv_row "$row" fields
        model_id="${fields[0]:-}"
        name="${fields[2]:-}"
        expected_file="${fields[4]:-}"
        ref="${fields[7]:-}"
        spec="${fields[8]:-}"
        if [[ "$name" != "$registry_name" || "$ref" != "$registry_ref" || \
              "$spec" != "$registry_spec" ]]; then
            continue
        fi
        destination="${MODELS_DIR}/${expected_file}"
        if [[ -f "$destination" ]]; then
            echo "[skip] $model_id already exists"
            continue
        fi
        installed_file="${tmpdir}/${expected_file}"
        if [[ ! -f "$installed_file" ]]; then
            echo "[error] $model_id: requested file $expected_file was not installed by $resource" >&2
            failed=1
            continue
        fi
        destination_dir="$(dirname "$destination")"
        if ! mkdir -p "$destination_dir"; then
            echo "[error] $model_id: failed to create model directory $destination_dir" >&2
            failed=1
            continue
        fi
        if ! staged_file="$(mktemp "${destination}.tmp.XXXXXX")"; then
            echo "[error] $model_id: failed to stage $expected_file in $destination_dir" >&2
            failed=1
            continue
        fi
        if ! cp "$installed_file" "$staged_file"; then
            rm -f "$staged_file"
            echo "[error] $model_id: failed to copy $expected_file into $MODELS_DIR" >&2
            failed=1
            continue
        fi
        if ! mv -f "$staged_file" "$destination"; then
            rm -f "$staged_file"
            echo "[error] $model_id: failed to publish $expected_file into $MODELS_DIR" >&2
            failed=1
            continue
        fi
        echo "[ok] $model_id"
    done
    rm -rf "$tmpdir"
    return "$failed"
}

download_model_registry_variant() {
    local model_id="$1"
    local registry_name="$2"
    local registry_ref="$3"
    local variant="$4"
    local expected_file="$5"
    local package="${6:-}"
    local runtime_files="${7:-}"
    local destination="${MODELS_DIR}/${expected_file}"
    if [[ "$package" == "true" ]]; then
        # A whole package lands where the README's unzip command puts it.
        destination="${MODELS_DIR}/${registry_name}/${variant}/${expected_file}"
    fi
    if [[ -f "$destination" ]]; then
        echo "[skip] $model_id already exists"
        return 0
    fi
    ensure_sima_cli_bin || return 1

    local tmpdir
    if ! mkdir -p "$MODELS_DIR" || ! tmpdir="$(mktemp -d "${MODELS_DIR}/.download.tmp.XXXXXX")"; then
        echo "[error] failed to create temporary directory for $registry_name/$variant" >&2
        return 1
    fi
    local environment_args=()
    if [[ "$registry_ref" != "main" ]]; then
        environment_args+=(--stg)
    fi
    echo "[download] $model_id (model-registry: $registry_name/$variant@$registry_ref)"
    # The registry CDN rejects request bursts for several minutes, so wait and
    # retry: 60 s, 120 s, then 180 s by default.
    local attempt=1
    local retry_wait="${SIMANEAT_APPS_MODEL_DOWNLOAD_RETRY_WAIT:-60}"
    # The report names what the CLI wrote: a ZIP for a packaged model, or a folder
    # for a LLiMa model, which a whole-package download stages as it is.
    until "$SIMA_CLI_BIN" models download "${environment_args[@]}" \
            --id "$registry_name" --variant "$variant" --branch "$registry_ref" \
            --output "$tmpdir" --json > "${tmpdir}/download.json"; do
        # The report carries the registry's reason, such as a download policy that does
        # not list the model's licence; no retry changes that answer.
        if [[ -s "${tmpdir}/download.json" ]]; then
            cat "${tmpdir}/download.json" >&2
        fi
        if grep -q "not downloadable" "${tmpdir}/download.json" 2>/dev/null; then
            rm -rf "$tmpdir"
            echo "[error] the registry refuses $registry_name/$variant@$registry_ref with this sima-cli" >&2
            return 1
        fi
        if [[ "$attempt" -ge 4 ]]; then
            # The CLI reports why on stdout, which the report file holds.
            cat "${tmpdir}/download.json" >&2 || true
            rm -rf "$tmpdir"
            echo "[error] failed to download model $registry_name/$variant@$registry_ref" >&2
            return 1
        fi
        echo "[retry] $registry_name/$variant@$registry_ref in $((retry_wait * attempt))s" >&2
        sleep "$((retry_wait * attempt))"
        rm -rf "${tmpdir:?}/${registry_name}"
        attempt=$((attempt + 1))
    done
    if [[ "$package" == "true" ]]; then
        local staged=0
        stage_model_registry_package "$model_id" "$expected_file" "$tmpdir" \
            "$(dirname "$destination")" "$runtime_files" || staged=1
        rm -rf "$tmpdir"
        return "$staged"
    fi

    local downloaded_file="${tmpdir}/${registry_name}/${variant}/${expected_file}"
    local package
    if [[ ! -f "$downloaded_file" ]]; then
        # sima-cli 2.1.18+ downloads a model-package zip that wraps the model pack.
        for package in "${tmpdir}/${registry_name}/${variant}"/*.zip; do
            [[ -f "$package" ]] || continue
            local extracted_file
            extracted_file="$(mktemp "${downloaded_file}.tmp.XXXXXX")" || continue
            if "$VERSION_PYTHON" - "$package" "$expected_file" "$extracted_file" <<'PY'
import shutil, sys, zipfile
package, expected, target = sys.argv[1:4]
with zipfile.ZipFile(package) as archive:
    members = [m for m in archive.infolist() if m.filename.rsplit("/", 1)[-1] == expected]
    if len(members) != 1:
        raise SystemExit(f"expected one {expected} in {package}, found {len(members)}")
    with archive.open(members[0]) as src, open(target, "wb") as dst:
        shutil.copyfileobj(src, dst)
PY
            then
                if mv -f "$extracted_file" "$downloaded_file"; then
                    break
                fi
            fi
            rm -f "$extracted_file"
        done
    fi
    local staged_file
    if [[ ! -f "$downloaded_file" ]]; then
        echo "[error] $model_id: requested file $expected_file was not downloaded" >&2
    elif ! staged_file="$(mktemp "${destination}.tmp.XXXXXX")"; then
        echo "[error] $model_id: failed to stage $expected_file in $MODELS_DIR" >&2
    elif ! cp "$downloaded_file" "$staged_file" || ! mv -f "$staged_file" "$destination"; then
        rm -f "$staged_file"
        echo "[error] $model_id: failed to publish $expected_file into $MODELS_DIR" >&2
    else
        rm -rf "$tmpdir"
        echo "[ok] $model_id"
        return 0
    fi
    rm -rf "$tmpdir"
    return 1
}

# Succeeds when package folder $1 holds file $2, each comma-separated runtime file in $3, and
# every file its own manifest.json lists. Otherwise it prints each missing file to stderr.
model_registry_package_is_complete() {
    "$VERSION_PYTHON" - "$1" "$2" "$3" <<'PY'
import json
import pathlib
import sys

package = pathlib.Path(sys.argv[1])
names = [sys.argv[2], *filter(None, sys.argv[3].split(","))]
problems = [
    f"{name} is missing or empty"
    for name in names
    if not (package / name).is_file() or (package / name).stat().st_size == 0
]
# A LLiMa model folder lists every file it holds in manifest.json, each with its size.
manifest = package / "manifest.json"
if manifest.is_file():
    root = package.resolve()
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise TypeError
        files = data.get("files")
        if sys.argv[2] == "manifest.json":
            if not isinstance(files, list) or not files:
                raise ValueError
        elif files is None:
            files = []
        elif not isinstance(files, list):
            raise TypeError
        for listed in files:
            if not isinstance(listed, dict):
                raise TypeError
            rel = listed["path"]
            size = listed["size_bytes"]
            if not isinstance(rel, str) or not rel or type(size) is not int or size < 0:
                raise TypeError
            if pathlib.PurePosixPath(rel).is_absolute():
                problems.append(f"{rel} escapes the package")
                continue
            path = (package / rel).resolve()
            if not path.is_relative_to(root):
                problems.append(f"{rel} escapes the package")
                continue
            if not path.is_file() or path.stat().st_size != size:
                problems.append(f"{rel} is missing or not {size} bytes")
    except (ValueError, AttributeError, KeyError, TypeError):
        problems.append("manifest.json does not list its files with path and size_bytes")
if problems:
    raise SystemExit("\n".join(problems))
PY
}

stage_model_registry_package() {
    local model_id="$1"
    local expected_file="$2"
    local tmpdir="$3"
    local destination_dir="$4"
    local runtime_files="${5:-}"
    local parent_dir
    parent_dir="$(dirname "$destination_dir")"
    if ! mkdir -p "$parent_dir"; then
        echo "[error] $model_id: failed to create model directory $parent_dir" >&2
        return 1
    fi
    local staged_dir
    if ! staged_dir="$(mktemp -d "${destination_dir}.tmp.XXXXXX")"; then
        echo "[error] $model_id: failed to stage the package in $parent_dir" >&2
        return 1
    fi
    if "$VERSION_PYTHON" - "$tmpdir" "$expected_file" "$staged_dir" <<'PY'
import json
import pathlib
import shutil
import sys
import zipfile

tmpdir, expected, staged = pathlib.Path(sys.argv[1]), sys.argv[2], pathlib.Path(sys.argv[3])
# sima-cli --json reports the path it wrote; an older CLI leaves one ZIP or one folder.
artifact = None
report = tmpdir / "download.json"
if report.is_file():
    try:
        reported = json.loads(report.read_text()).get("path")
    except (ValueError, AttributeError):
        reported = None
    if reported and pathlib.Path(reported).exists():
        artifact = pathlib.Path(reported)
if artifact is None:
    zips = sorted(tmpdir.rglob("*.zip"))
    folders = sorted(p for p in tmpdir.iterdir() if p.is_dir())
    if len(zips) == 1:
        artifact = zips[0]
    elif not zips and len(folders) == 1:
        artifact = folders[0]
if artifact is None:
    raise SystemExit(f"{tmpdir} holds no single package ZIP or folder")
if artifact.is_dir():
    for item in artifact.iterdir():
        shutil.move(str(item), str(staged / item.name))
else:
    with zipfile.ZipFile(artifact) as archive:
        root = staged.resolve()
        for member in archive.namelist():
            if not (root / member).resolve().is_relative_to(root):
                raise SystemExit(f"{artifact} holds an unsafe member {member}")
        archive.extractall(staged)
if not (staged / expected).is_file():
    found = sorted(path.name for path in staged.iterdir())
    raise SystemExit(f"expected {expected} in the package, found {found}")
PY
    then
        if ! model_registry_package_is_complete "$staged_dir" "$expected_file" "$runtime_files"; then
            echo "[error] $model_id: the downloaded package is incomplete" >&2
        else
            rm -rf "$destination_dir"
            if mv "$staged_dir" "$destination_dir"; then
                echo "[ok] $model_id"
                return 0
            fi
            echo "[error] $model_id: failed to publish the package into $destination_dir" >&2
        fi
    else
        echo "[error] $model_id: requested file $expected_file was not downloaded" >&2
    fi
    rm -rf "$staged_dir"
    return 1
}

split_tsv_row() {
    local row="$1"
    local -n out="$2"
    local normalized="${row//$'\t'/$'\x1f'}"
    IFS=$'\x1f' read -r -a out <<<"$normalized"
}

model_registry_file_is_safe() {
    local file="$1"
    [[ -n "$file" && "$file" != "." && "$file" != ".." && "$file" != */* ]]
}

download_scoped_models() {
    if [[ "${#LANGUAGES[@]}" -eq 0 ]]; then
        LANGUAGES=(python cpp)
    fi

    local args=(--scope-file "$SCOPE_FILE" models --kind "$KIND")
    local lang
    for lang in "${LANGUAGES[@]}"; do
        args+=(--language "$lang")
    done
    local model
    for model in "${SELECTED_MODELS[@]+"${SELECTED_MODELS[@]}"}"; do
        args+=(--model "$model")
    done

    local scope_output
    if ! scope_output="$("$SCOPE_PYTHON" "$ROOT/tests/utils/test_scope.py" "${args[@]}")"; then
        echo "[error] failed to resolve scoped models from ${SCOPE_FILE}" >&2
        return 1
    fi

    local rows=()
    if [[ -n "$scope_output" ]]; then
        mapfile -t rows <<<"$scope_output"
    fi
    if [[ "${#rows[@]}" -eq 0 ]]; then
        echo "No scoped models are required for kind=${KIND} language(s): ${LANGUAGES[*]}"
        return 0
    fi

    echo "Models directory: $MODELS_DIR"
    echo "Scope source: $SCOPE_FILE"
    echo "Models to download:"
    printf '  %s\n' "${rows[@]%%$'\t'*}"
    echo ""

    acquire_lock

    local failed=0
    local registry_rows=()
    local row model_id source name url expected_file repo path fields
    for row in "${rows[@]}"; do
        fields=()
        split_tsv_row "$row" fields
        model_id="${fields[0]:-}"
        source="${fields[1]:-}"
        name="${fields[2]:-}"
        url="${fields[3]:-}"
        expected_file="${fields[4]:-}"
        repo="${fields[5]:-}"
        path="${fields[6]:-}"
        case "$source" in
            modelzoo)
                download_modelzoo_model "$model_id" "${name:-$model_id}" "$expected_file" || failed=1
                ;;
            url)
                download_url_model "$model_id" "$url" "$expected_file" || failed=1
                ;;
            huggingface)
                download_huggingface_model "$model_id" "$repo" "$path" || failed=1
                ;;
            model-registry)
                if ! model_registry_file_is_safe "$expected_file"; then
                    echo "[error] $model_id has unsafe model-registry file: $expected_file" >&2
                    failed=1
                elif [[ -n "${fields[9]:-}" ]]; then
                    download_model_registry_variant "$model_id" "$name" "${fields[7]:-}" \
                        "${fields[9]}" "$expected_file" "${fields[10]:-}" "${fields[11]:-}" || failed=1
                else
                    registry_rows+=("$row")
                fi
                ;;
            *)
                echo "[error] $model_id has unsupported source: $source" >&2
                failed=1
                ;;
        esac
    done

    local registry_names=()
    local registry_refs=()
    local registry_specs=()
    local ref spec seen index
    for row in "${registry_rows[@]}"; do
        fields=()
        split_tsv_row "$row" fields
        name="${fields[2]:-}"
        ref="${fields[7]:-}"
        spec="${fields[8]:-}"
        seen=0
        for index in "${!registry_names[@]}"; do
            if [[ "${registry_names[$index]}" == "$name" && \
                  "${registry_refs[$index]}" == "$ref" && \
                  "${registry_specs[$index]}" == "$spec" ]]; then
                seen=1
                break
            fi
        done
        if [[ "$seen" -eq 1 ]]; then
            continue
        fi
        registry_names+=("$name")
        registry_refs+=("$ref")
        registry_specs+=("$spec")
        download_model_registry_group "$name" "$ref" "$spec" "${registry_rows[@]}" || failed=1
    done
    return "$failed"
}

download_positional_models() {
    echo "Models directory: $MODELS_DIR"
    echo "Modelzoo models to download: ${POSITIONAL_MODELS[*]}"
    echo ""

    acquire_lock

    local failed=0
    local model
    for model in "${POSITIONAL_MODELS[@]}"; do
        download_modelzoo_model "$model" "$model" "" || failed=1
    done
    return "$failed"
}

if [[ "${#POSITIONAL_MODELS[@]}" -gt 0 ]]; then
    download_positional_models
else
    download_scoped_models
fi
