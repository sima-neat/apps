#!/usr/bin/env bash
# Helpers for the runtime candidate the build job packs, sourced by the CI steps that install it.

# runtime_archive <dir>: prints the one runtime archive in <dir>, the bundle without the tests.
runtime_archive() {
  local archives
  mapfile -t archives < <(find "$1" -maxdepth 1 -type f -name 'neat-apps-*.tar.gz' \
    ! -name 'neat-apps-tests.tar.gz' | sort)
  if [[ "${#archives[@]}" -ne 1 ]]; then
    echo "ERROR: expected one runtime archive in $1, found ${#archives[@]}" >&2
    return 1
  fi
  printf '%s\n' "${archives[0]}"
}

# bundle_core <archive>: prints the Core the archive was built against as "<ref> <spec>".
bundle_core() {
  tar -xOzf "$1" prebuilt-apps/deps/neat-core.json |
    python3 -c 'import json, sys; c = json.load(sys.stdin)["neat-core"]; print(c["ref"], c["spec"])'
}
