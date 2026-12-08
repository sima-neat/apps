#!/usr/bin/env bash
# Installs the host packages check_host.sh requires that the host lacks, and raises the UDP
# receive buffer the e2e test needs. Core's PCIe CI shares the host, so this adds packages and
# raises one limit until the next reboot, and changes nothing else.
set -euo pipefail

# shellcheck source=scripts/ci/pcie/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

host_distro >/dev/null
install_host_packages
raise_rmem_max
