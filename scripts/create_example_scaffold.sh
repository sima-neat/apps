#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EXAMPLES_DIR="${ROOT_DIR}/examples"

die() {
  echo "ERROR: $*" >&2
  exit 1
}

prompt_nonempty() {
  local label="$1"
  local value=""
  while [[ -z "${value}" ]]; do
    read -r -p "${label}: " value
  done
  printf '%s' "${value}"
}

prompt_choice() {
  local label="$1"
  shift
  local options=("$@")
  local count="${#options[@]}"
  local choice=""

  printf '%s\n' "${label}" >&2
  for ((i = 0; i < count; ++i)); do
    printf '  %d) %s\n' "$((i + 1))" "${options[i]}" >&2
  done

  while true; do
    read -r -p "Enter choice [1-${count}]: " choice
    if [[ "${choice}" =~ ^[0-9]+$ ]] && (( choice >= 1 && choice <= count )); then
      printf '%s' "${options[choice - 1]}"
      return 0
    fi
    printf 'Invalid choice. Please enter a number between 1 and %d.\n' "${count}" >&2
  done
}

validate_name() {
  local value="$1"
  [[ "${value}" =~ ^[A-Za-z0-9._-]+$ ]]
}

ensure_dir() {
  mkdir -p "$1"
}

render_cpp_main() {
  local example_name="$1"
  cat <<EOF_CPP
// Copyright 2026 SiMa Technologies, Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <iostream>

int main(int argc, char** argv) {
  (void)argc;
  (void)argv;
  std::cout << "${example_name}\\n";
  return 0;
}
EOF_CPP
}

render_cpp_cmakelists() {
  local example_name="$1"
  cat <<EOF_CMAKE
cmake_minimum_required(VERSION 3.16)

if (CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(${example_name} LANGUAGES CXX)
  set(CMAKE_CXX_STANDARD 20)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_CXX_EXTENSIONS OFF)
  include(CTest)
endif()

include("\${CMAKE_CURRENT_LIST_DIR}/../../../../../cmake/ExampleModule.cmake")
sima_neat_apps_module("${example_name}" UNIT_TEST E2E_TEST)
EOF_CMAKE
}

render_cpp_unit_test() {
  cat <<'EOF_CPP'
#include <iostream>

int main() {
  std::cerr << "[SKIP] TODO: implement example unit test\\n";
  return 77;
}
EOF_CPP
}

render_cpp_e2e_test() {
  cat <<'EOF_CPP'
#include <iostream>

int main() {
  std::cerr << "[SKIP] TODO: implement example e2e test\\n";
  return 77;
}
EOF_CPP
}

render_python_main() {
  local example_name="$1"
  cat <<EOF_PY
#!/usr/bin/env python3

def main() -> int:
    print("${example_name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
EOF_PY
}

render_python_requirements() {
  cat <<'EOF_REQ'
numpy
opencv-python
EOF_REQ
}

render_python_unit_test() {
  cat <<'EOF_PY'
#!/usr/bin/env python3
import subprocess
import sys
from pathlib import Path

import pytest

EXAMPLE_DIR = Path(__file__).resolve().parent.parent.parent
MAIN_PY = EXAMPLE_DIR / "src" / "python" / "main.py"


@pytest.mark.unit
def test_help_runs() -> None:
    result = subprocess.run(
        [sys.executable, str(MAIN_PY), "--help"],
        capture_output=True,
        text=True,
        timeout=10,
        cwd=str(EXAMPLE_DIR),
    )
    assert result.returncode == 0
EOF_PY
}

render_python_e2e_test() {
  cat <<'EOF_PY'
#!/usr/bin/env python3
import pytest


@pytest.mark.e2e
def test_e2e_placeholder() -> None:
    pytest.skip("TODO: implement example e2e test")
EOF_PY
}

render_test_scope() {
  cat <<'EOF_YAML'
models: {}
unit:
  python: true
  cpp: true
e2e:
  python:
    enabled: false
    reason: "TODO: select an e2e model and implement runtime coverage."
    models: []
  cpp:
    enabled: false
    reason: "TODO: select an e2e model and implement runtime coverage."
    models: []
EOF_YAML
}

render_readme() {
  local example_name="$1"
  local category="$2"
  cat <<EOF_MD
# ${example_name}

## Metadata

| Field | Value |
| --- | --- |
| Category | ${category} |
| Difficulty | Intermediate |
| Tags | ${category} |
| Languages | C++, Python |
| Status | stable |
| Binary Name | ${example_name} |
| Model | <default-model> |

## Concept

TODO: In one or two plain-English sentences under 200 characters, say what this application does and produces. Name the main model family when useful.

TODO: Draw the graph topology image with \`agents/skills/apps-draw-topology-image\` and reference it here, with no text flowgraph beside it:

\`\`\`md
![${example_name} graph topology](../../../portal/assets/examples/${category}/${example_name}/topology.svg)
\`\`\`

TODO: Below the image, explain in a few sentences a Neat API choice the reader can reuse and what it saves.

## Preview

TODO: Add an application-specific preview at:

\`\`\`md
![${example_name} preview](../../../portal/assets/examples/${category}/${example_name}/image.png)
\`\`\`

## Prerequisites

- \`sima-cli\` ([documentation](https://developer.sima.ai/software/tools/sima-cli/)) on the Modalix DevKit, or in a Neat SDK container paired with it.
- TODO: add example-specific input, service, or hardware requirements.

## Install Apps

Install on the Modalix DevKit, or under \`/workspace\` in a Neat SDK container paired with it. Only the example itself must run on the DevKit. \`sima-cli neat install apps\` also offers to install the compatible Neat Library and Insight, and skips them when they are up to date. To keep the Neat Library and Insight you have without being asked, run the install as \`NEAT_APPS_SKIP_DEPENDENCIES=1 sima-cli neat install apps\`. Use it only when the installed Neat Library already matches the bundle. See [Install Apps](https://github.com/sima-neat/apps/blob/main/README.md#install-apps).

Install the latest Neat Apps runtime and enter the installed bundle:

\`\`\`bash
sima-cli neat install apps
cd prebuilt-apps
APP_DIR=examples/${category}/${example_name}
\`\`\`

Run the remaining commands from \`prebuilt-apps/\`.

## Prepare the Model

Use this form when the model is in the [model browser](https://developer.sima.ai/models/). List only the variants the browser offers for each model.

The default model is \`<model-id>\` with the \`<variant>\` variant. Download it and unpack it with \`sima-cli\` 2.1.20 or newer:

\`\`\`bash
sima-cli models download --id <model-id> --variant <variant>
unzip -o models/<model-id>/<variant>/<model-id>_<variant>_default.zip -d models/<model-id>/<variant>
\`\`\`

The download is a ZIP file with the model package and its license. \`unzip\` puts the model package, \`models/<model-id>/<variant>/<model-id>_<variant>_mpk.tar.gz\`, next to the ZIP file. Set \`model.path\` in the example config to that \`.tar.gz\` file, not to the ZIP file.

| ID | Variants | Role |
| --- | --- | --- |
| \`<model-id>\` | \`<variant>\`, \`<other-variant>\` | Default (\`<variant>\`) |
| \`<supported-model-id>\` | \`<variant>\` | Supported |

Use this form only when the model is not in the model browser. Model packages then come from the Model Zoo release below, which can differ from the installed platform version. Replace \`<model-file>\` with a file from the table.

| Model file | Role |
| --- | --- |
| \`<default-model>\` | Default |
| \`<supported-model>\` | Supported |

\`\`\`bash
export MODELZOO_VERSION="3.0.0"
mkdir -p models
cd models
sima-cli download "https://docs.sima.ai/pkg_downloads/SDK\${MODELZOO_VERSION}/models/modalix/<model-file>"
cd ..
\`\`\`

Set \`model.path\` in the example config to the downloaded package.

## Prepare the Input

TODO: Keep this section only when the run reads an input that must be prepared first, such as an RTSP stream from the Insight catalog. Name the catalog video, or say what video to use. Otherwise delete it.

## Configure

Open \`\${APP_DIR}/src/common/config.yaml\` and name only the values users must change.

Do not copy the packaged configuration into this README. Use a focused snippet only for an override or generated configuration that the package does not already provide.

When a common mistake stops the run at a step, write the condition and its fix in that step, such as here for a key that is easy to set wrong. The README has no separate troubleshooting section.

## Run

TODO: Keep a subsection only for a language the example ships. Keep \`pip install\` only when no earlier section ran it.

### C++

\`\`\`bash
./\${APP_DIR}/src/cpp/pre-built/${example_name}
\`\`\`

### Python

\`\`\`bash
source ~/pyneat/bin/activate
pip install -r \${APP_DIR}/src/python/requirements.txt
python3 \${APP_DIR}/src/python/main.py
\`\`\`

## Expected Result

In one to three sentences, say what success looks like: what appears on each Insight channel, or which files to check, by folder and file name pattern. Show no startup log.

## Performance

TODO: Keep this section only when measured figures help the customer choose, such as between model variants or stream counts. Name the DevKit, the Core release, the language, the input and its rate, the run length, and each changed setting. Otherwise delete it.
EOF_MD
}

register_cpp_example() {
  local category_file="$1"
  local example_name="$2"
  local line="add_subdirectory(${example_name}/src/cpp ${example_name})"

  grep -Fqx "${line}" "${category_file}" && return 0
  printf '%s\n' "${line}" >> "${category_file}"
}

create_example() {
  local category="$1"
  local example_name="$2"
  local module_dir="${EXAMPLES_DIR}/${category}/${example_name}"
  local category_cmake="${EXAMPLES_DIR}/${category}/CMakeLists.txt"

  [[ -d "${EXAMPLES_DIR}/${category}" ]] || die "Unknown category: ${category}"
  [[ -f "${category_cmake}" ]] || die "Missing category CMakeLists: ${category_cmake}"
  [[ ! -e "${module_dir}" ]] || die "Example already exists: ${module_dir}"

  ensure_dir "${module_dir}/src/cpp"
  ensure_dir "${module_dir}/src/python"
  ensure_dir "${module_dir}/src/common"
  ensure_dir "${module_dir}/tests/cpp"
  ensure_dir "${module_dir}/tests/python"
  : > "${module_dir}/src/common/.gitkeep"

  render_cpp_main "${example_name}" > "${module_dir}/src/cpp/main.cpp"
  render_cpp_cmakelists "${example_name}" > "${module_dir}/src/cpp/CMakeLists.txt"
  render_cpp_unit_test > "${module_dir}/tests/cpp/test_unit.cpp"
  render_cpp_e2e_test > "${module_dir}/tests/cpp/test_e2e.cpp"

  render_python_main "${example_name}" > "${module_dir}/src/python/main.py"
  render_python_requirements > "${module_dir}/src/python/requirements.txt"
  render_python_unit_test > "${module_dir}/tests/python/test_unit.py"
  render_python_e2e_test > "${module_dir}/tests/python/test_e2e.py"

  render_readme "${example_name}" "${category}" > "${module_dir}/README.md"
  render_test_scope > "${module_dir}/tests/test-scope.yaml"

  chmod +x \
    "${module_dir}/src/python/main.py" \
    "${module_dir}/tests/python/test_unit.py" \
    "${module_dir}/tests/python/test_e2e.py"

  register_cpp_example "${category_cmake}" "${example_name}"
}

main() {
  local category
  local example_name

  mapfile -t categories < <(find "${EXAMPLES_DIR}" -mindepth 1 -maxdepth 1 -type d -printf '%f\n' | sort)
  category="$(prompt_choice "Select example category" "${categories[@]}")"

  example_name="$(prompt_nonempty "Enter example name")"
  validate_name "${example_name}" || die "Example name must match [A-Za-z0-9._-]+"

  create_example "${category}" "${example_name}"
  echo "Created example: ${EXAMPLES_DIR}/${category}/${example_name}"
}

main "$@"
