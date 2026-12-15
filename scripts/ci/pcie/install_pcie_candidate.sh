#!/usr/bin/env bash
# Installs what the PCIe e2e tests run: the PCIe host package of the bundle's Core on the host,
# and that Core on the card, both system-wide. The bundle and each PCIe example's model go in
# the job's folder on the card.
set -euo pipefail

# shellcheck source=scripts/ci/pcie/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

candidate="$(job_candidate)"
{ read -r archive; read -r core_ref core_spec; } <<<"${candidate}"
distro="$(host_distro)"
host_package="core/pciehost/${distro}/amd64@${core_ref}:${core_spec}"
echo "Installing ${host_package} on the host."
# The package's installer needs sudo on the host, and runs pcie-setup.sh to provision the key.
# Its log stays out of the uploaded logs, because the passwords are in its environment.
install_log="${TMPDIR}/pciehost-install.log"
SUDO_PASSWORD="${HOST_SUDO_PASSWORD}" \
  SIMAPCIE_SSH_PASSWORD="${CARD_PASSWORD}" \
  SIMAPCIE_SETUP_ARGS="--non-interactive --strict --hosts ${CARD_HOST}" \
  timeout 600 sima-cli neat install --env "${NEAT_VULCAN_ENV:?}" \
  --install-dir "${JOB_DIR}/pciehost" "${host_package}" </dev/null 2>&1 | tee "${install_log}"
# A failed install leaves an earlier package on the host, so check what sima-cli printed.
sima_cli_installed "${install_log}" || die "sima-cli did not complete the install of ${host_package}"
# gst-inspect-1.0 --exists reports neatpciehost missing even when it is installed, so this
# checks it as Core's PCIe job does.
gst-inspect-1.0 neatpciehost >/dev/null ||
  die "${host_package} installed, but GStreamer cannot find neatpciehost"

card_home="$(card_home)"
card_job="${card_home}/${CARD_JOB_DIR}"

# Prints the Core the card runs as "<ref> <spec>", or nothing when it reports none.
card_core() {
  card 60 neat --json --offline </dev/null | python3 -c '
import json, sys
try:
    core = json.load(sys.stdin)["components"]["core"]
    print(core["provenance"]["vulcanRef"], core["tag"])
except (ValueError, KeyError, TypeError):
    pass' || true
}

if [[ "$(card_core)" == "${core_ref} ${core_spec}" ]]; then
  echo "The card already runs Neat Core core@${core_ref}:${core_spec}."
else
  # shellcheck disable=SC2016 # HOME and PATH expand on the card.
  card_sima_cli_path='export PATH="/data/sima-cli/.venv/bin:${HOME}/.sima-cli/.venv/bin:${PATH}"'
  if ! card 30 "${card_sima_cli_path}; command -v sima-cli" </dev/null >/dev/null; then
    echo "Installing sima-cli on the card."
    card_upload 60 "${APPS_ROOT}/scripts/ci/install_sima_cli_main.sh" "${card_job}/install_sima_cli_main.sh"
    card_script 300 "TMPDIR=${card_job}" <<'SIMA_CLI'
bash "${TMPDIR}/install_sima_cli_main.sh" </dev/null
SIMA_CLI
  fi

  echo "Installing Neat Core core@${core_ref}:${core_spec} on the card."
  # sima-cli does not recognize the card's platform, so --force skips its platform check, and
  # Core's installer skips its own. prepare_card.sh's platform check is the only one.
  core_log="${TMPDIR}/card-core-install.log"
  card_script 900 "JOB=${card_job}" "TMPDIR=${card_job}" "VULCAN_ENV=${NEAT_VULCAN_ENV}" \
    "CORE=core@${core_ref}:${core_spec}" "SIMA_NEAT_BASE_URL=${SIMA_NEAT_BASE_URL:-}" <<'CORE' 2>&1 |
export PATH="/data/sima-cli/.venv/bin:${HOME}/.sima-cli/.venv/bin:${PATH}"
export SIMA_CLI_CHECK_FOR_UPDATE=0 DEVKIT_PASSWORD="${SUDO_PASSWORD}"
mkdir -p "${JOB}/core"
cd "${JOB}/core"
sima-cli install --neat --force --env "${VULCAN_ENV}" "${CORE}" -t minimal </dev/null
CORE
    tee "${core_log}" || true
  sima_cli_installed "${core_log}" || die "installing Core core@${core_ref}:${core_spec} on the card failed"

  installed="$(card_core)"
  [[ "${installed}" == "${core_ref} ${core_spec}" ]] ||
    die "the card runs Core ${installed:-unknown}, the bundle was built against ${core_ref} ${core_spec}"
fi

echo "Installing $(basename "${archive}") on the card."
card_upload 180 "${archive}" "${card_job}/bundle.tar.gz"
card_upload 60 "${APPS_ROOT}/scripts/install-vulcan-apps-package.sh" "${card_job}/install-vulcan-apps-package.sh"
card_script 300 "JOB=${card_job}" "TMPDIR=${card_job}" <<'BUNDLE'
mkdir -p "${JOB}/package"
tar -xzf "${JOB}/bundle.tar.gz" -C "${JOB}/package"
cd "${JOB}/package"
NEAT_APPS_SKIP_DEPENDENCIES=1 NEAT_APPS_INSTALL_DIR="${JOB}/prebuilt-apps" \
  bash "${JOB}/install-vulcan-apps-package.sh" ./prebuilt-apps </dev/null
rm -rf "${JOB}/package" "${JOB}/bundle.tar.gz"
BUNDLE

load_pcie_scope
MODELS_DIR="${JOB_DIR}/models" TEST_SCOPE_PYTHON_BIN=python3 timeout 600 \
  "${APPS_ROOT}/scripts/download_models.sh" --scope-file "${PCIE_SCOPE}" --kind e2e --language cpp
card 30 "mkdir -p ${CARD_JOB_DIR}/models" </dev/null
for file in "${PCIE_MODELS[@]}"; do
  card_upload 180 "${JOB_DIR}/models/${file}" "${card_job}/models/${file}"
done
echo "Installed on the card under ${card_job}."
