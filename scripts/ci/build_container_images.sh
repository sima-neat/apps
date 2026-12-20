#!/usr/bin/env bash
# Builds the container images of examples/docker/parallel-apps from the packaged runtime, one
# image file per container, for the DevKit tests to load with docker load. It builds what
# parallel-apps.sh build builds, from the bundle a customer installs, with the two differences
# the tests need: each image goes to a file, because the build host has no container registry,
# and carries no model, because the test mounts the harness's model folder over the image's.
#
# Usage: scripts/ci/build_container_images.sh <runtime-archive> <output-dir>
#   <runtime-archive>  the neat-apps-<branch>-<version>.tar.gz that build.sh --all packs
#   <output-dir>       receives <container>.tar for every row of parallel-apps.sh apps
# Needs docker with buildx. Every image is tagged neat-apps-test/<container>:<version> and
# carries the label neat-apps-test, by which the CI shard removes what an interrupted run left.
set -euo pipefail

case "${1:-}" in
  -h|--help) sed -n '2,12p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
esac
archive="${1:-}"
output_dir="${2:-}"
if [[ -z "${archive}" || -z "${output_dir}" ]]; then
  echo "Usage: build_container_images.sh <runtime-archive> <output-dir>" >&2
  exit 1
fi
if [[ ! -f "${archive}" ]]; then
  echo "ERROR: runtime archive not found: ${archive}" >&2
  exit 1
fi

# The label the DevKit test puts on its containers too, and the tag's version.
TEST_LABEL="neat-apps-test"
version="${GITHUB_SHA:-local}"
version="${version:0:7}"

mkdir -p "${output_dir}"
output_dir="$(cd "${output_dir}" && pwd)"
stage="$(mktemp -d /tmp/neat-apps-containers.XXXXXX)"
trap 'rm -rf "${stage}"' EXIT
tar -xzf "${archive}" -C "${stage}"
bundle="${stage}/prebuilt-apps"
if [[ ! -d "${bundle}" ]]; then
  echo "ERROR: ${archive} holds no prebuilt-apps/" >&2
  exit 1
fi

# Build from the bundle root, as a customer runs parallel-apps.sh build from prebuilt-apps/.
cd "${bundle}"
example_dir="examples/docker/parallel-apps/src/common"
script="${example_dir}/parallel-apps.sh"
dockerfile="${example_dir}/Dockerfile"
for required in "${script}" "${dockerfile}" support/labels; do
  if [[ ! -e "${required}" ]]; then
    echo "ERROR: ${archive} ships no ${required}" >&2
    exit 1
  fi
done

while read -r name example; do
  binary="examples/${example}/src/cpp/pre-built/${example##*/}"
  if [[ ! -f "${binary}" ]]; then
    echo "ERROR: ${archive} ships no ${binary}, which ${name} runs" >&2
    exit 1
  fi
  # The Dockerfile copies the container's model folder. The bundle ships no model, and the
  # test mounts the harness's folder over the image's, so the image gets an empty one.
  mkdir -p "models/${name}"
  docker buildx build --platform linux/arm64 --file "${dockerfile}" \
    --build-arg "EXAMPLE=${example}" --build-arg "BINARY=${binary}" \
    --build-arg "CONTAINER=${name}" \
    --label "${TEST_LABEL}" --tag "${TEST_LABEL}/${name}:${version}" \
    --output "type=docker,dest=${output_dir}/${name}.tar" .
  echo "built ${output_dir}/${name}.tar"
done < <(bash "${script}" apps)
