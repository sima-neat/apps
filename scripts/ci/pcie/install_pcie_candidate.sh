#!/usr/bin/env bash
# Installs what the PCIe e2e tests run: the PCIe host package of the bundle's Core on the host,
# that Core and the bundle in the job's folder on the card, and each PCIe example's model there.
set -euo pipefail

# shellcheck source=scripts/ci/pcie/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

core="$(bundle_core)"
read -r core_ref core_spec <<<"${core}"
distro="$(host_distro)"
host_package="core/pciehost/${distro}/amd64@${core_ref}:${core_spec}"
echo "Installing ${host_package} on the host."
# The package's installer needs sudo on the host, and runs pcie-setup.sh to provision the key.
mkdir -p "${JOB_DIR}/logs"
install_log="${JOB_DIR}/logs/pciehost-install.log"
SUDO_PASSWORD="${HOST_SUDO_PASSWORD}" \
  SIMAPCIE_SSH_PASSWORD="${CARD_PASSWORD}" \
  SIMAPCIE_SETUP_ARGS="--non-interactive --strict --hosts ${CARD_HOST}" \
  timeout 900 sima-cli neat install --env "${NEAT_VULCAN_ENV:?}" \
  --install-dir "${JOB_DIR}/pciehost" "${host_package}" </dev/null 2>&1 | tee "${install_log}"
# sima-cli exits 0 when the package's installer fails, and the host keeps an earlier package.
if grep -Fq "Installation script exited" "${install_log}" ||
  ! grep -Fq "Installation completed successfully." "${install_log}"; then
  die "sima-cli did not complete the install of ${host_package}"
fi
gst-inspect-1.0 --exists neatpciehost ||
  die "${host_package} installed, but GStreamer cannot find neatpciehost"

card_home="$(card_home)"
card_job="${card_home}/${CARD_JOB_DIR}"

# shellcheck disable=SC2016 # HOME and PATH expand on the card.
card_sima_cli_path='export PATH="/data/sima-cli/.venv/bin:${HOME}/.sima-cli/.venv/bin:${PATH}"'
if ! card 30 "${card_sima_cli_path}; command -v sima-cli" >/dev/null; then
  echo "Installing sima-cli on the card."
  card_upload 60 "${APPS_ROOT}/scripts/ci/install_sima_cli_main.sh" "${card_job}/install_sima_cli_main.sh"
  card_script 600 "TMPDIR=${card_job}" <<'SIMA_CLI'
bash "${TMPDIR}/install_sima_cli_main.sh" </dev/null
SIMA_CLI
fi

echo "Installing Neat Core core@${core_ref}:${core_spec} on the card."
# sima-cli does not recognize the card's platform, so --force skips its check. Core's installer
# checks the platform itself, and prepare_card.sh has checked it too.
if ! card_script 1800 "JOB=${card_job}" "TMPDIR=${card_job}" "VULCAN_ENV=${NEAT_VULCAN_ENV}" \
  "CORE=core@${core_ref}:${core_spec}" "SIMA_NEAT_BASE_URL=${SIMA_NEAT_BASE_URL:-}" <<'CORE'
export PATH="/data/sima-cli/.venv/bin:${HOME}/.sima-cli/.venv/bin:${PATH}"
export SIMA_CLI_CHECK_FOR_UPDATE=0 SUDO_PASSWORD="${CARD_PASSWORD}" DEVKIT_PASSWORD="${CARD_PASSWORD}"
# Core's installer calls sudo itself, so a sudo on PATH answers with the password from the env.
mkdir -p "${JOB}/bin" "${JOB}/core"
cat >"${JOB}/bin/sudo" <<'SUDO'
#!/usr/bin/env bash
if /usr/bin/sudo -n true 2>/dev/null || [[ -z "${SUDO_PASSWORD:-}" ]]; then
  exec /usr/bin/sudo "$@"
fi
printf '%s\n' "${SUDO_PASSWORD}" | /usr/bin/sudo -S -p '' "$@"
SUDO
chmod 0700 "${JOB}/bin/sudo"
export PATH="${JOB}/bin:${PATH}"
cd "${JOB}/core"
sima-cli install --neat --force --env "${VULCAN_ENV}" "${CORE}" -t minimal </dev/null
CORE
then
  die "installing Core core@${core_ref}:${core_spec} on the card failed"
fi

installed="$(card 60 neat --json | python3 -c '
import json, sys
core = json.load(sys.stdin)["components"]["core"]
print(core["provenance"]["vulcanRef"], core["tag"])')" ||
  die "neat --json on the card does not report the installed Core"
[[ "${installed}" == "${core_ref} ${core_spec}" ]] ||
  die "the card runs Core ${installed}, the bundle was built against ${core_ref} ${core_spec}"

archive="$(runtime_archive)"
echo "Installing $(basename "${archive}") on the card."
card_upload 300 "${archive}" "${card_job}/bundle.tar.gz"
card_upload 60 "${APPS_ROOT}/scripts/install-vulcan-apps-package.sh" "${card_job}/install-vulcan-apps-package.sh"
card_script 600 "JOB=${card_job}" "TMPDIR=${card_job}" <<'BUNDLE'
mkdir -p "${JOB}/package"
tar -xzf "${JOB}/bundle.tar.gz" -C "${JOB}/package"
cd "${JOB}/package"
NEAT_APPS_SKIP_DEPENDENCIES=1 NEAT_APPS_INSTALL_DIR="${JOB}/prebuilt-apps" \
  bash "${JOB}/install-vulcan-apps-package.sh" ./prebuilt-apps </dev/null
rm -rf "${JOB}/package" "${JOB}/bundle.tar.gz"
BUNDLE

load_pcie_scope
MODELS_DIR="${JOB_DIR}/models" TEST_SCOPE_PYTHON_BIN=python3 timeout 900 \
  "${APPS_ROOT}/scripts/download_models.sh" --scope-file "${PCIE_SCOPE}" --kind e2e --language cpp
card 30 "mkdir -p ${CARD_JOB_DIR}/models"
for file in "${PCIE_MODELS[@]}"; do
  card_upload 300 "${JOB_DIR}/models/${file}" "${card_job}/models/${file}"
done
echo "Installed on the card under ${card_job}."
