# Contributing to Neat Apps

Neat Apps contains runnable application examples for the Neat Library.
Contributions must keep the public examples readable, executable, testable, and
consistent with the installed `prebuilt-apps/` bundle.

## Example Layout

Every example lives under `examples/<category>/<example>/`.

Required:

- `README.md`
- `tests/test-scope.yaml`
- `src/common/` when C++ and Python share configuration or runtime data
- `src/cpp/` for C++ implementations
- `src/python/` for Python implementations
- `src/host/` for a second program that runs on the PC a PCIe card is plugged into
- matching files under `tests/cpp/` or `tests/python/` for enabled coverage

Do not add legacy root-level paths such as `main.py`, `main.cpp`, `common/`,
`python/`, or `cpp/`.

## Implementation

Prefer both C++ and Python for standard runtime examples. Python-only examples
are appropriate for GenAI UI, benchmarking, orchestration, and tooling.

Keep the Neat Library flow visible in each entrypoint, or in each model's class where an
example picks between models with different orchestration. Readers should be able to
identify setup, model loading, preprocessing, inference, postprocessing, and
teardown without following opaque wrappers.

Keep runtime inputs explicit:

- no local absolute paths
- no hardcoded board, RTSP, or Insight hosts
- no hidden model defaults that disagree with the README
- no stale product names in user-facing text

Use the official product names: Neat Library, Palette SDK,
Model Compiler, and LLiMa.

## README Contract

Start from `examples/TEMPLATE_README.md`. Write the README as one path from
release installation to a successful run. Keep source development secondary.

The validator requires these sections in order:

1. `Metadata`
2. `Concept`
3. `Preview`
4. `Prerequisites`
5. `Install Apps`
6. `Prepare the Model`
7. `Configure`
8. `Run`
9. `Expected Result`

Each section is one step the customer takes, in that order, and every command
runs as written from `prebuilt-apps/`. A `Prepare the Input` section goes after
`Prepare the Model` only when the run reads an input that must be prepared first,
such as an RTSP stream from the Insight catalog. When the example only sends its
output to Insight, `Prerequisites` names Insight in one line, and `Configure` names
its host and ports.

A `Performance` section goes after `Expected Result` only when measured figures help
the customer choose, such as between model variants or stream counts. It names the
conditions of the measurement and gives figures from a DevKit run.
`agents/skills/apps-write-readme` says when to write it and what it names.

When a section runs a Python command that needs the example's dependencies, such
as a calibration in a `Prepare` section, it runs
`pip install -r ${APP_DIR}/src/python/requirements.txt` once, before that command,
and no later section repeats it.

A README also keeps, after `Prepare the Model` and before `Configure`, each
`Prepare` section that makes a file the run reads, such as `Prepare the Memory Bank`,
`Prepare the VLM`, or `Prepare the Host Application`. An existing README keeps its
other sections until it is rewritten. A rewritten README keeps its
reference sections, such as `Output Metadata` or `API`, after `Expected Result`. A
new README adds no other section.

Keep each section minimal and precise. `Concept` starts with the one- or
two-sentence portal summary, then shows the graph topology as an image,
`topology.svg`: the Neat APIs the entrypoint connects, the application code between
them, and what is outside the application, such as Insight. Below the image,
`Concept` explains a Neat API choice the reader can reuse and what it saves, such as
one RTSP connection per camera that feeds both the detector and Insight.
`agents/skills/apps-draw-topology-image` says what the image shows and draws it from
its spec, `topology.json`, which is the source of the graph. `Concept` draws no text
flowgraph beside the image. The image and its spec live in
`portal/assets/examples/<category>/<example>/` next to the preview image. The
README reference shows the image on GitHub, and the Apps Portal shows it under the
example's title (with mode tabs when an example has `topology-<mode>.svg` variants for
alternate input modes), because `scripts/generate_catalog.py` populates `topologies` and
`topology_path`. `scripts/validate_readmes.py` requires the spec, the image, and its
`Concept` link for every example and mode variant, and fails a `Concept` that draws a text flowgraph. `Configure` names only the keys the
customer edits, one bullet each, with the value or where it comes from, and, for an
example that sends to Insight, its host and ports, even when the shipped value works. Explain
behavior in `Concept`. When a common mistake stops the run, put its condition and
fix beside the step where it happens.

The `sima-run-example` customer skill runs an example from its README alone, so
the README states every input the run needs:

- An RTSP example names, in `Prepare the Input`, the Insight catalog asset it was
  made for by the file name that Insight saves it under, such as
  `catalog/parking_garage_cars/parking_garage_cars_1080p30_30fps_h264.mp4`, and the
  FPS to stream it at. An example whose streams need different videos lists one
  file name per stream, in `input.source` order.
  When no catalog video fits, it says "No catalog video fits" or what the catalog
  has no video of, and says what video to use. When no catalog name is confirmed,
  it says "No catalog video is confirmed" and says what the video needs, such
  as its codec, frame size, and rate. For every example whose config reads RTSP,
  `scripts/validate_readmes.py` checks that `Prepare the Input` holds one of these.
- An image example names its folder under `assets/datasets/`, and the config's
  `input.source` holds the same folder. Prefer an existing set, such as `scenes/`
  or `faces/`. A new image goes in the set its content fits, with a row in
  `assets/datasets/SOURCES.md` that names its source and license. Use only images
  whose license allows any use, commercial included, such as CC BY or CC0. For a
  CC BY image, such as a CC BY 2.0 photo from Flickr, give the creator, the
  source URL, a link to the license, and the title when the creator gave one.
- `Expected Result` says in one to three sentences what success looks like: what
  appears on each Insight channel, which files to check, by folder and file name
  pattern, or what each result line the run prints holds. It shows no startup log.

The installed workflow must:

- install the latest Apps runtime with `sima-cli neat install apps`, or fetch the
  example with `scripts/get-example.sh`
- run subsequent commands from `prebuilt-apps/`, or from the fetched folder
- use `src/cpp/pre-built/<binary>` for C++
- use packaged `src/python/` entrypoints or supported wrappers for Python
- for a Python-only example, show no C++ commands and no compile step
- keep clone, CMake, build, and test commands out of the primary workflow

## Model Documentation

Each example README must identify:

- its default model
- every additional model explicitly supported by its preprocessing and
  postprocessing path
- whether each model comes from the model browser, Model Zoo, a direct
  artifact, or an example-specific installer
- the corresponding `sima-cli` command when that source supports it
- the downloaded package selected by `model.path`

Use `models/` for user-managed packages. When a model is in the
[model browser](https://developer.sima.ai/models/), download it from there
with `sima-cli models download --id <model-id> --variant <variant>` and list
only the variants the browser offers. Use the Model Zoo only for a model the
browser does not have. Model Zoo downloads use the Model Zoo version, which
can differ from the installed platform version. Take it from
`modelzoo-version` in `deps/manifest.json`, and keep the literal documented in
example READMEs in sync with that field.

Do not infer application support from every model declared in
`tests/test-scope.yaml`. That file owns test acquisition. Confirm supported
models against the config and implementation, and distinguish them from the
default model.

GenAI examples may use their own setup scripts for Hugging Face model
directories. Do not document a `sima-cli` model download when the command is
not supported.

## Portal Metadata

README metadata fields are:

- `Category`
- `Difficulty`
- `Tags`
- `Languages`
- `Status`
- `Binary Name`
- `Model`

The first paragraph under `Concept` becomes the portal card summary. Write one
or two plain-English sentences, no more than 200 normalized characters, that
say what the application does and produces. Name the main model family when it
helps users understand the application. Do not use Markdown, executable names,
implementation details, or filler such as "This example" in the summary.

Every portal example needs a `Preview` section immediately after `Concept` and
an application-specific image under
`portal/assets/examples/<category>/<example>/image.*`. Check that it is clear in
both the catalog card and detail page and contains no sensitive information.

Treat the packaged `src/common/config.yaml` as the source of truth. Point users
to it and name only the settings they must change. Do not copy the full file
into the README. A focused snippet is appropriate only for an override or
generated configuration that the package does not provide.

Config files use the key names in `examples/config-keys.yaml`. A new setting is
named for its category and added there, and only the example's own logic goes
under `app.`, as `agents/rules.md` "Config keys" says. Every key the
application reads is required, and it ignores keys it does not read.
The only exception is `model.id` in the offline `speech-transcriber` example.
Older configurations omit this key and select Whisper. An explicit invalid
ID still raises an error.

Bundle instructions run from `prebuilt-apps/`. Define
`APP_DIR=examples/<category>/<example>` once and reuse it so commands remain
readable without changing relative model, asset, label, or output paths. An
install of one example with `scripts/get-example.sh` runs `cd <example>` and
defines the same `APP_DIR`, because the fetched folder has the `prebuilt-apps/`
layout.
Pretty-print structured output examples.

## Test Scope

`tests/test-scope.yaml` is the source of truth for enabled tests and model
artifacts required by e2e coverage.

```yaml
models:
  model_id:              # a model in the model browser
    source: model-registry
    name: model_name
    ref: main
    spec: latest
    variant: w8a8
    file: model_name_w8a8_mpk.tar.gz
  packaged_model_id:     # a package staged whole under models/<name>/<variant>/
    source: model-registry
    name: packaged_model_name
    ref: main
    spec: latest
    variant: w8a16
    package: true
    file: packaged_model_name_w8a16_mpk.tar.gz   # the file inside it the tests check
  other_model_id:        # a model only the Model Zoo has
    source: modelzoo
    name: other_model_name
    file: other_model_name_mpk.tar.gz
unit:
  python: true
  cpp: true
e2e:
  python:
    enabled: true
    requires_rtsp: false # true for live-stream suites; omission defaults to true
    models:
      - model_id
    variants:          # optional: also run the suite with these models when
      - other_model_id # SIMANEAT_APPS_TEST_MODEL_VARIANTS=1, as the nightly run does
  cpp:
    enabled: true
    requires_rtsp: false
    models:
      - model_id
```

The first entry under `models` is the model the suite runs with; every entry is
downloaded. `variants` are exercised only when `SIMANEAT_APPS_TEST_MODEL_VARIANTS=1`,
which the nightly workflow sets, so a pull request run stays at one model per suite.
A `source: huggingface` entry records a LLiMa model and its `repo`. The harness does not
download it, so no suite lists it under its own `models`.

A C++ e2e suite that runs from a `src/host/` build with a Modalix PCIe Card
sets `e2e.cpp.requires_pcie_card: true`, and no other language accepts the key.
DevKit shards leave the suite out, and the PCIe job in Vulcan CI runs it, as
`tests/README.md` "PCIe host and card" says. The example's card unit test still
runs on DevKits. Push runs skip the PCIe job, so a pull request that changes
such an example or `scripts/ci/pcie/` records a Vulcan CI run with
`nightly=true` and `pcie=true`.

Disable unsupported coverage in `test-scope.yaml` and include a short reason
for disabled e2e paths. Enabled coverage must have the matching test file:

- Python unit: `tests/python/test_unit.py`
- Python e2e: `tests/python/test_e2e.py`
- C++ unit: `tests/cpp/test_unit.cpp`
- C++ e2e: `tests/cpp/test_e2e.cpp`

## Build and Test

`build.sh` builds. `tests/test.sh` tests.

```bash
./build.sh --clean
./tests/test.sh --unit
python3 scripts/validate_readmes.py
python3 scripts/generate_catalog.py >/tmp/apps-catalog.json
```

Both Python scripts need Python 3.10 or newer. Under 3.9 they fail at import
with `TypeError: unsupported operand type(s) for |`, which reads like a bug in
the script rather than a version mismatch. macOS ships 3.9 as the system
`python3`; run them with `python3.11` or another 3.10+ interpreter there.

Run e2e validation when its hardware, model, RTSP, and service prerequisites are
available:

```bash
./tests/test.sh --e2e
./tests/test.sh --e2e --strict
```

Compile C++ examples in the Palette SDK. Run runtime and e2e
checks on supported SiMa hardware. Host checks cover documentation, source
hygiene, and lightweight static validation.

When adding C++:

- add `src/cpp/CMakeLists.txt`
- register the example through its category `CMakeLists.txt`
- keep C++ test filenames aligned with `cmake/ExampleModule.cmake`
- give a test binary that `sima_neat_apps_module` does not create a `tests/test.sh` name
  and an install rule, as `agents/rules.md` "Tests" says

When changing layout, commands, models, or tests, inspect `build.sh`,
`cmake/Packaging.cmake`, `scripts/ci/package-apps.sh`, `scripts/get-example.sh`,
`tests/test.sh`, `tests/utils/test_scope.py`, README validation, catalog
generation, and affected CI workflows.

### Run one example's tests

To test one example, name it. Build in the Palette SDK first, then run the tests on the
DevKit from the repository root:

```bash
./tests/test.sh --example <example> --unit
./tests/test.sh --example <example> --e2e --strict
```

Add `--cpp` or `--python` to test one language. `--strict` fails when a model or a stream is
missing, and without it that test skips.

To debug one test, use the native runners. CMake registers the C++ tests as `<example>.unit`
and `<example>.e2e` or `<example>.metadata_json_e2e`:

```bash
ctest --test-dir build -R '^<example>\.unit$' --output-on-failure
python3 -m pytest -c tests/pytest.ini examples/<category>/<example>/tests/python/test_unit.py::<test>
```

`agents/skills/apps-test/references/testing.md` says which variables an end-to-end test needs
when you run it this way, and which tests each kind of change needs.

## Installed Layout

| Path | Purpose |
| --- | --- |
| `examples/<category>/<example>/README.md` | Example setup and run instructions |
| `examples/<category>/<example>/src/cpp/pre-built/` | Packaged C++ executables |
| `examples/<category>/<example>/src/cpp/` | C++ implementation reference |
| `examples/<category>/<example>/src/python/` | Python implementation and dependencies |
| `examples/<category>/<example>/src/common/` | Shared runtime configuration and data |
| `support/README.md` | What each shared helper does |
| `support/labels/` | Every class-label file an example's config names |
| `support/python/` | Helpers the Python examples share |
| `support/cpp/` | Source of the helpers the C++ executables are built with, as reference |
| `assets/datasets/` | Shipped runtime sample data |
| `scripts/get-example.sh` | Fetches one example of a published bundle, and neat-genai-studio's `run.sh update` runs it |
| `models/` | User-managed model packages |
| `deps/neat-apps.json` | Installed Apps ref and exact commit |
| `deps/neat-core.json` | Core artifact selected for this Apps build |

The installed bundle does not contain CMake files or tests. Clone the repository
to compile source or run the Apps test suite.

## Repository Layout

| Path | Purpose |
| --- | --- |
| `examples/` | Application examples organized by category |
| `examples/config-keys.yaml` | Config keys the examples share, checked by `tests/scripts/test_config_keys.py` |
| `support/` | The shared library: code two or more examples need, under the same file and function names in each language, and in `support/labels/` every label file. `support/README.md` lists the modules and label files, and `agents/rules.md` says what goes there instead of an example's `utils/` or `src/common/` |
| `skills/` | Customer skills that sima-cli installs |
| `agents/` | Rules and skills for contributors' agents and the automatic review |
| `assets/datasets/` | Sample inputs shipped with Apps and read by the e2e tests: the image sets `scenes/`, `goldfish/`, `faces/`, `pcb/`, and `patchcore/`, and the recording in `speech/`. `SOURCES.md` records the source and license of each file |
| `assets/datasets.txt` | Every file under `assets/datasets/`, which CMake packages into both bundles |
| `models/` | Ignored user-managed model packages |
| `tests/` | Test runner and repository test support |
| `deps/manifest.json` | Source dependency and platform declaration |
| `portal/` | Examples portal source |
| `portal/assets/readme/` | Root README hero image |

## Dependency Selection

`deps/manifest.json` selects Core and records the SDK channel, the platform
version, and the Model Zoo version used for model downloads. Development uses
the `snap` policy, while a release-preparation branch can select an exact Core
artifact. Vulcan records the resolved Core target under package metadata and
the Apps installer uses that same target. Insight is not pinned in the Apps
manifest.

`./build.sh --all` and `./build.sh --only-install-neat-core` install that Core
through `scripts/install-neat-core.sh`, which runs `sima-cli neat install
core@<ref>:<spec>`. Under `snap`, an Apps tag takes the Core release of the same
name. An Apps branch takes the Core branch of the same name, or `develop` when
Core publishes no such branch. Any other lookup failure, such as a timeout,
fails the build. A tag, `main` and `develop` never fall back. Outside CI, a
detached checkout that is not at a tag uses `develop`. The script records the
exact revision in `deps/neat-core.json`. `./build.sh --only-resolve-neat-core`
writes only that record and prints it as `<ref>-<spec>`, the form
`--neat-core-version` takes. `--neat-core-version <ref>-<spec>` replaces the
manifest's `neat-core` for one run. `NEAT_VULCAN_ENV` selects the artifact
environment, and `SIMA_NEAT_BASE_URL` replaces its base URL.

`cmake/YamlCpp.cmake` pins the yaml-cpp 0.8.0 source by SHA-256, for the
headers of the `libyaml-cpp.so.0.8` that Core links.

CI builds inherit the sysroot requirement from Core's bundled Scheduler. The
Vulcan build step runs `scripts/ci/sync-sdk-sysroot.sh`, which aligns the SDK
sysroot with that Scheduler before `build.sh` installs Core. Local builds skip
it. Core's `tools/ci/scheduler_sdk_policy.py`, at the selected Core commit,
checks the Scheduler policy against `deps/manifest.json`. For an official release, the
active sysroot must already hold that release, and CI never runs
`sysroot update`. For a development pin, a version with `~`, CI runs
`sysroot update`. CI uses the same Scheduler policy with the shared
compatibility resolver to select and verify DevKit firmware before
installation, then shards tests using its resolved labels.

## Review

Reviews follow [`apps-review-pr`](agents/skills/apps-review-pr/SKILL.md).
