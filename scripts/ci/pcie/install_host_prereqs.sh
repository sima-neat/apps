#!/usr/bin/env bash
# Installs the host packages the host lacks and raises the e2e test's UDP receive buffer. Core's
# PCIe CI shares the host, so this changes nothing else and writes nothing under /etc/sysctl.d.
set -euo pipefail

# shellcheck source=scripts/ci/pcie/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

host_distro >/dev/null
install_host_packages
raise_rmem_max
