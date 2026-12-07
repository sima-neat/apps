#!/usr/bin/env bash
# Checks the PCIe host before the job touches the card, and names every missing piece at once:
# the distribution, the packages the host build and the e2e test need, the UDP receive buffer,
# and the H.264 stream the e2e test reads. Provisioning the host belongs to the platform team.
set -euo pipefail

# shellcheck source=scripts/ci/pcie/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

host_distro >/dev/null

problems=()
# The example README's host prerequisites, then the tools this job runs. The PCIe host
# package brings the GStreamer and JSON development packages.
packages=(cmake g++ libyaml-cpp-dev gstreamer1.0-tools ffmpeg python3-yaml openssh-client)
missing_packages=()
for package in "${packages[@]}"; do
  if ! dpkg-query -W -f='${Status}' "${package}" 2>/dev/null | grep -q 'ok installed'; then
    missing_packages+=("${package}")
  fi
done
if [[ "${#missing_packages[@]}" -gt 0 ]]; then
  problems+=("missing host packages: ${missing_packages[*]}")
fi

# The elements the host program uses that the PCIe host package does not bring.
missing_elements=()
for element in rtspsrc rtph264depay h264parse tee queue identity rtph264pay udpsink appsink; do
  if ! gst-inspect-1.0 --exists "${element}" >/dev/null 2>&1; then
    missing_elements+=("${element}")
  fi
done
if [[ "${#missing_elements[@]}" -gt 0 ]]; then
  problems+=("missing GStreamer elements: ${missing_elements[*]}")
fi

# The e2e test asks for an 8 MiB video receive buffer, and Linux caps it at rmem_max.
rmem_max="$(sysctl -n net.core.rmem_max)"
if [[ "${rmem_max}" -lt $((8 << 20)) ]]; then
  problems+=("net.core.rmem_max is ${rmem_max}, the e2e test needs at least $((8 << 20))")
fi

url="${SIMANEAT_TEST_RTSP_H264_URL:-}"
scope_errors="${TMPDIR}/pcie-scope.err"
if [[ -z "${url}" ]]; then
  problems+=("SIMANEAT_TEST_RTSP_H264_URL is not set: the Colo step exports nothing unless all four stream groups resolve, see its log")
elif ! examples="$( (load_pcie_scope && printf '%s\n' "${PCIE_EXAMPLES[@]}") 2>"${scope_errors}")"; then
  problems+=("$(tr '\n' ' ' <"${scope_errors}")")
elif command -v ffprobe >/dev/null 2>&1; then
  # The e2e tests run each example's config.yaml, so the stream must match its input.
  while IFS= read -r example; do
    config="${APPS_ROOT}/examples/${example}/src/common/config.yaml"
    expected="$(python3 - "${config}" <<'PY'
import sys

import yaml

with open(sys.argv[1], encoding="utf-8") as handle:
    stream = yaml.safe_load(handle)["input"]
print(f"h264 {stream['width']}x{stream['height']} {stream['fps']} 0")
PY
    )" || {
      problems+=("${config} has no input.width, input.height and input.fps")
      continue
    }
    # The example's config reads the stream over TCP.
    if ! probe="$(timeout 30 ffprobe -v error -rtsp_transport tcp -select_streams v:0 \
      -show_entries stream=codec_name,width,height,r_frame_rate,avg_frame_rate,has_b_frames \
      -of default=noprint_wrappers=1 "${url}" 2>&1)"; then
      problems+=("ffprobe cannot read ${url} (30 s limit): ${probe//$'\n'/ }")
      continue
    fi
    actual="$(python3 - "${probe}" <<'PY'
import sys
from fractions import Fraction

fields = dict(line.split("=", 1) for line in sys.argv[1].splitlines() if "=" in line)
raw_rate = fields.get("avg_frame_rate", "0/0")
if raw_rate == "0/0":
    raw_rate = fields.get("r_frame_rate", "0/0")
rate = Fraction(raw_rate) if raw_rate != "0/0" else Fraction(0)
fps = str(rate.numerator) if rate.denominator == 1 else f"{float(rate):g}"
print(f"{fields.get('codec_name')} {fields.get('width')}x{fields.get('height')} {fps} "
      f"{fields.get('has_b_frames')}")
PY
    )"
    if [[ "${actual}" != "${expected}" ]]; then
      problems+=("${url} is '${actual}' (codec, size, FPS, B-frames), ${example} needs '${expected}', ffprobe: ${probe//$'\n'/ }")
    fi
  done <<<"${examples}"
fi

if [[ "${#problems[@]}" -gt 0 ]]; then
  printf 'ERROR: the PCIe host is not ready:\n' >&2
  printf '  - %s\n' "${problems[@]}" >&2
  exit 1
fi
echo "PCIe host ready: $(host_distro), rmem_max ${rmem_max}, stream ${url}."
