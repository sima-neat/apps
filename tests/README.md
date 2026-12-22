# SiMa NEAT Apps Testing

`tests/test.sh` is the single test entrypoint for CI, VS Code tasks, and manual
Palette SDK runs. Build and Neat Library install stay in `build.sh`.

## Quick Start

```bash
export APPS_ROOT=/path/to/sima-neat/apps
cd "${APPS_ROOT}"

./build.sh
./tests/test.sh --unit
```

Run everything that can run with the available local resources:

```bash
./tests/test.sh --all
```

Run CI-like strict e2e validation:

```bash
./tests/test.sh --e2e --strict
```

## Local E2E Config

E2E tests validate the shipped examples. Semantic values such as model path,
thresholds, NMS, top-k, and validation expectations live in each example's
`src/common/config.yaml`. Python and C++ e2e tests read those values and only
override harness-specific values such as input paths, output paths, finite frame
counts, RTSP URLs, and local ports.

Machine-specific values belong in a local config file, not in tracked scripts.
`tests/configs/.env.example` is the committed template. `tests/configs/.env.local` is your
ignored local copy with real board URLs and interpreter paths.

```bash
cp tests/configs/.env.example tests/configs/.env.local
```

Edit `tests/configs/.env.local`:

```bash
SIMANEAT_TEST_RTSP_H264_URL=rtsp://<host>:<port>/<stream>
SIMANEAT_TEST_RTSP_H264_URLS=rtsp://<host>:<port>/<stream0>,rtsp://<host>:<port>/<stream1>
SIMANEAT_TEST_RTSP_H265_URL=rtsp://<host>:<port>/<stream>
SIMANEAT_TEST_RTSP_H265_URLS=rtsp://<host>:<port>/<stream0>,rtsp://<host>:<port>/<stream1>
SIMANEAT_TEST_RTSP_MJPEG_URL=rtsp://<host>:<port>/<stream>
SIMANEAT_TEST_RTSP_MJPEG_URLS=rtsp://<host>:<port>/<stream0>,rtsp://<host>:<port>/<stream1>
SIMANEAT_TEST_HTTP_MJPEG_URL=http://<host>:<port>/<stream>.mjpg
SIMANEAT_TEST_HTTP_MJPEG_URLS=http://<host>:<port>/<stream0>.mjpg,http://<host>:<port>/<stream1>.mjpg
```

`tests/configs/.env.local` is ignored by git and is auto-loaded by `tests/test.sh`.
Use `--config <file>` to load a different config:

```bash
./tests/test.sh --all --config /path/to/board.env
```

Process environment variables override values loaded from the config file.

E2E runs ensure the models selected by each example's `tests/test-scope.yaml` are
available by calling `scripts/download_models.sh`, which skips models already
present under `SIMANEAT_APPS_TEST_MODELS_DIR`. Set
`NEAT_APPS_SKIP_MODEL_DOWNLOAD=1` to disable this step.

A suite runs with the first model listed under `e2e.<language>.models`. Examples
that advertise several model variants list the ones worth exercising under
`e2e.<language>.variants`; with `SIMANEAT_APPS_TEST_MODEL_VARIANTS=1`, which
`nightly-e2e.yml` sets, those are downloaded too and each e2e test runs once per
model, named after it. Pull request runs leave the variable unset and stay at one
model per suite.

A `source: model-registry` model names the registry model (`name`), the Models
repository branch (`ref`) and the catalog spec (`spec`), and is installed with
`sima-cli neat install models/<name>@<ref>:<spec>`. Adding `variant` instead
downloads only that build variant's latest artifact with `sima-cli models download
--id <name> --variant <variant> --branch <ref>`; such a model must use
`spec: latest`. Either way, `file` is the flat filename the E2E tests read from
the models directory. A variant model with `package: true` is staged whole instead,
under `<name>/<variant>/` in the models directory, as the README's `unzip` command
lays it out: a packaged model's ZIP is unpacked there, with the encoder tar.gz beside
its `model/` folder of runtime files, and a LLiMa model's folder is moved there as the
CLI delivers it. Then `file` is the file inside the package the tests check for, such as
the encoder tar.gz or `manifest.json`, and the E2E tests read `<name>/<variant>/<file>`.
The downloader stages a package only when it is complete: `file` and each path under the
model's `runtime_files` exist and are not empty, and every file that the package's own
`manifest.json` lists under `files`, as a LLiMa folder's does, has the size recorded there.
It names each missing file and fails.
Whole packages are downloaded on every run; the CI model cache holds flat files only.

Before the Python e2e tests, `tests/test.sh` runs `pip install -r` on each enabled
example's `src/python/requirements.txt` with the test interpreter, so an example that
imports more than pyneat, such as onnxruntime for a CPU decoder, gets it the way the
README installs it. Set `NEAT_APPS_SKIP_PYTHON_REQUIREMENTS=1` to skip this step.

The README `Model` row remains customer-facing metadata. Test selection and
test model downloads are controlled by `examples/*/*/tests/test-scope.yaml`, so large
or blocked examples can stay documented without blocking CI. If a test is
enabled in the scope file but the matching Python or C++ test file is missing,
`tests/test.sh` fails before running tests. If a test is disabled, it is skipped
even if a test file exists.

### Adaptive CI fleet

After the build, Vulcan CI queries the existing GitHub App's read-only runner
inventory in the resolved Modalix runner group. It selects up to eight idle
DevKits that match the required hardware, environment, and firmware labels.
If all eligible DevKits are busy, CI queues one shard. Offline registrations
do not count as available capacity. GitHub assigns each job to a matching runner,
so availability can change after planning.

Every enabled example/language/unit-or-e2e suite is assigned exactly once, and
the harness self-tests run once. C++ E2E suites with `requires_pcie_card: true`
are left out, because the PCIe job runs them (see "PCIe host and card"). The
`requires_rtsp` setting in each E2E scope controls whether its shard needs live
media fixtures. CI assumes live fixtures are required when this setting is
absent. Each shard that needs them runs the shared Colo setup action with the
`all` profile. The action reads `/etc/colo-services.json` on its DevKit and
exports the test environment variables from the media catalog. Runner discovery and assignment use the same
pool for all suites, without requiring an `rtsp` label.

The optional repository variable `APPS_UNREADY_RUNNERS` is a JSON array of runner
names temporarily excluded from Apps admission (for example, while model access
is being provisioned). The planner rejects any selector that could match an
excluded registration, even when the proposed candidate has a different name.
A dedicated ready-runner label can distinguish eligible DevKits from excluded
registrations. Clear exclusions after the affected devices have the required
runtime and Developer Portal model access.
Missing protected-model access fails explicitly instead of starting an interactive
device-login flow in CI. Existing cached sessions and refresh tokens are reused.

The planner balances suites using `tests/ci-durations.json`, seeded from the
recorded successful baseline run. Unknown suites receive a conservative default
duration. Nightly variants and all model selections remain in each generated
scope. Each shard uses the existing harness with `--strict`, keeping suites
serial within a DevKit. Strict E2E stream checks apply only to selected suites
that require streams. `SIMANEAT_APPS_TEST_RUN_HARNESS=0` suppresses the harness
self-tests only for CI shards that do not own them; ordinary local runs retain
the default behavior.

Each shard uploads a result receipt, timing/cache summary, and test logs, even
on failure. `Test Apps Runtime` requires every shard to succeed and verifies
their commit identities and complete suite coverage before packaging. Existing
contract-test, artifact-publication, portal-publication, and nightly-no-publish
gates remain required. Matrix fail-fast cancellation is disabled.

### PCIe host and card

The C++ e2e suite of an example with a `src/host/` program needs an x86-64
Ubuntu 22.04 or 24.04 host with a Modalix PCIe Card. It sets
`e2e.cpp.requires_pcie_card`, as `CONTRIBUTING.md` "Test Scope" says.

The PCIe hosts are few and shared, so the PCIe jobs run only when Vulcan CI
gets `pcie=true`. The Sunday nightly run sets it. For a manual run, start
Vulcan CI with `nightly=true` and `pcie=true`, so it publishes nothing and a
push does not cancel it. Vulcan artifact publication does not wait for the
PCIe jobs.

The `Check PCIe runner access` job runs
first, on a hosted runner. It fails in seconds, naming the cause, when the
repository cannot use the PCIe runner group, no online runner has the job's
labels, or the repository does not get the PCIe job's secrets. Without it, the
PCIe job would queue for up to 24 hours. The `Test PCIe Host and Card` job then
runs on a runner with that hardware, from `scripts/ci/pcie/`:

1. `install_host_prereqs.sh` installs the host packages `common.sh` lists that
   the host lacks, with their dependencies. It raises `net.core.rmem_max` to
   8 MiB until the next reboot when it is lower, and never lowers it. It writes
   nothing under `/etc/sysctl.d`, because Core's PCIe CI shares the host.
2. `check_host.sh` names every missing host package from the same list, every
   missing GStreamer element, and a `net.core.rmem_max` below 8 MiB. It also
   probes the Colo stream with `ffprobe`. The stream must be H.264 with no
   B-frames, and its size must match the example's `config.yaml`. Its frame
   rate must be the whole number the Colo step exports. The e2e test sets the
   example's `input.fps` to that rate, because the card cannot probe the
   stream. When the Colo step found no stream, this check reports it
   with the rest. The Colo step reads the media server each PCIe host runs,
   on port 8088, through a configuration the job writes.
3. `prepare_card.sh` waits for the card's SSH within a time limit. On the
   host, it stops the runner user's programs that run from the job folder,
   with SIGINT and then SIGKILL. It names every other program that holds the
   card's device, `/dev/sima_mla_c0`, as root sees them, and leaves them
   running. On the card, it stops every Apps program and Core PCIe test
   program an earlier run left. It reboots the card only when a program
   stopped uncleanly, as a killed program or a `card.dirty` marker from this
   boot shows. It finishes a package install a cancelled run interrupted. It
   fails when the card's platform differs from the platform the bundle was
   built for, and prints both.
4. `install_pcie_candidate.sh` installs the PCIe host package of that Core on
   the host, and that Core on the card, both system-wide. It puts the runtime
   bundle and the scope's models in a folder for the job on the card. It fails
   when `neat --json` on the card reports another Core.
5. `run_pcie_host_tests.sh` first stops the same programs on the host and the
   card, and reboots the card after an unclean stop, as `prepare_card.sh`
   does. Core's job cleans both before its tests too. It builds
   `src/host` as the example's README says. It runs its `ctest -L unit` and
   `ctest -L e2e` with `SIMANEAT_APPS_TEST_REQUIRE_E2E=1` and
   `--no-tests=error`. It fails unless every test in both reports ran, because
   ctest counts a skipped test as passed.
6. `release_card.sh` runs after every job, even a failed or cancelled one. It
   stops the job's programs on the host, and every Apps card program and Core
   PCIe test program on the card. It copies the logs of this job's card
   programs. It reboots the card after an unclean stop or failed tests, and
   removes the folder of every Apps job on the card. It then finishes any
   interrupted package install on the card and the host, so the next job, often
   Core's, finds both usable.

Every call to the card has a time limit. The job tests card 0. The workflow sets
its address, 10.0.0.2 unless the repository variable `SIMANEAT_APPS_PCIE_CARD_HOST`
names another.
The job's downloads, build, and logs on the host stay in `_pcie-job/` of its
checkout, which it removes at the end. The PCIe host package, the host
packages, sima-cli, and the card's SSH key stay installed on the host. Core and
sima-cli stay installed on the card. The raised `net.core.rmem_max` lasts until
the host reboots.

CI caches URL-based model archives under
`/media/nvme/kerrigan/neat-apps-model-cache/v1`, outside the cleaned checkout. NVMe must
be mounted. Cache keys include the acquisition descriptor, Model Zoo version,
and a remote ETag (or Last-Modified plus Content-Length). Every cache hit verifies
the cached SHA-256 before copying the archive into the isolated test runtime.
Misses use the normal scoped downloader; cache publication uses a lock and atomic
file replacement. Registry/modelzoo acquisition and URLs without a usable remote
validator bypass persistent reuse, so mutable registry `latest` and variant
requests resolve on every run. Neither CI cleanup nor package installation
removes the persistent cache.

The cache defaults to a **8 GiB size limit** and **20 GiB free-space reserve**.
Read-only checks on five DevKits found 457.4 GiB NVMe filesystems with
390–431 GiB available; sampled populated caches used 116–207 MiB. A complete
passing hardware run logged about 1.7 GB of downloads, with the largest model
archive at 533 MB. An 8 GiB cache allows several generations of that model set,
while the 20 GiB reserve leaves headroom for temporary runtime copies and tests.

Override positive byte counts with `SIMANEAT_APPS_MODEL_CACHE_MAX_BYTES` and
`SIMANEAT_APPS_MODEL_CACHE_RESERVE_BYTES` in the shard environment. The reserve
is checked on both cache and runtime filesystems. Preparation is serialized per
cache; hits refresh LRU age, and cleanup evicts oldest entries under nonblocking
entry locks. Active entries, lock files, unrelated files, and symlinks are never
removed. Abandoned staging directories created by this implementation are
reclaimed only when their entry lock is available. Older unidentifiable staging
directories require operator inspection.

Before copying a cache hit or publishing a new entry, space checks include the
additional copy. Oversized entries or cache publications that cannot preserve
the reserve bypass persistent storage; the runtime copy remains usable. During
normal downloads, storage is checked every 200 ms and the downloader process
group is stopped if eviction cannot restore the reserve. This guards model
acquisition; unrelated writers can still consume space between checks. Shard
receipts/logs report filesystem capacity, free space, cache size/limit, reclaimed
bytes/entries, and downloaded model sizes. No files outside this cache are evicted.

Package installation does not include the test harness or download test models.
Vulcan overlays an ephemeral internal test bundle and lets `tests/test.sh`
download the models selected by the test scope. Only the customer runtime is
published after the activated tests pass.

### Container images

The Docker example's e2e, `examples/docker/parallel-apps/tests/python/test_e2e.py`,
runs the multi-stream tracker's container, `neat-tracking`, on the DevKit with the
settings its `deploy` uses, and checks it as the tracker's own suite does. The
build job builds the images in the SDK container, which has `buildx`, with
`scripts/ci/build_container_images.sh`: from the packaged runtime, one
`<container>.tar` per row of `parallel-apps.sh apps`, without a model, to
`containers/` of the build artifact, because the build host has no container
registry. Each shard sets `SIMANEAT_APPS_TEST_CONTAINER_IMAGE_DIR` to that folder.
The test loads the image with `docker load`, mounts the shard's model folder and
its generated config over the image's, runs the container attached as the runner
user, and removes the container and the image afterwards. Before its tests, a
shard removes every container and image labelled `neat-apps-test` that an
interrupted run left. The e2e needs Docker on the DevKit, usable by the runner
user. Without it, the suite fails under `--strict` and names the cause.

To run it elsewhere, build the images from a runtime archive on a host with
Docker, `scripts/ci/build_container_images.sh <archive> <folder>`, copy the folder
to the DevKit, and set `SIMANEAT_APPS_TEST_CONTAINER_IMAGE_DIR` to it there.

## Test Layout

```text
tests/
  test.sh              # local, VS Code, CI entrypoint
  README.md            # test workflow documentation
  pytest.ini           # pytest markers and discovery settings
  conftest.py          # pytest fixture registration hook
  configs/
    .env.example       # documented local runtime overrides
    .env.local         # ignored local runtime overrides
  utils/
    e2e_config.py      # shared example-config and output helpers
    insight_receiver.py # receives a multi-stream run's video and metadata as Insight
    pytest_fixtures.py # shared pytest fixture implementations
    speech_sample.py   # phrases every speech model writes for the shipped sample
    test_scope.py      # test-scope validation and query helper
  harness/
    test_output_assertions.py  # harness self-tests; run by test.sh --unit
    test_insight_receiver.py   # self-tests for the Insight receiver
    test_config_cases.py       # self-tests for the shared config-test helpers
    test_fake_run.py           # self-tests for the scripted run
    test_model_variants.py     # self-tests for per-model e2e generation
    test_speech_sample.py      # self-tests for the shared transcript check
  scripts/
    test_*_contract.py         # repository contract tests; need a source checkout,
                               # run with: pytest -c tests/pytest.ini tests/scripts
                               # (CI: the Repository Contract Tests job)
    testing/           # VS Code / DevKit task helpers

examples/<category>/<example>/
  tests/test-scope.yaml      # enabled tests and test model download sources
```

Generated e2e artifacts are written under `sandbox-test` by default:

```text
sandbox-test/
  summary/
    cpp-e2e.log
    cpp-unit.log
    python-e2e.log
    python-harness.log
    python-unit.log
  python/<example>/<test>/
    command.txt
    config.yaml
    stdout.log
    stderr.log
    out/*
  cpp/<example>/<test>/
    command.txt
    config.yaml
    stdout.log
    stderr.log
    out/*
```

Each e2e run directory contains the generated config passed to the example, the
command that was run, captured logs, and any produced output artifacts. The
generated config is derived from the example's `src/common/config.yaml`, with only
the local test harness values patched in. Unit-test scratch files are not kept in
`sandbox-test`.

## Commands

```bash
# All unit tests (C++ + Python)
./tests/test.sh --unit

# All e2e tests (C++ + Python)
./tests/test.sh --e2e

# C++ only
./tests/test.sh --unit --cpp
./tests/test.sh --e2e --cpp

# Python only
./tests/test.sh --unit --python
./tests/test.sh --e2e --python

# Everything
./tests/test.sh --all

# Strict mode: missing prerequisites or skipped e2e tests fail
./tests/test.sh --e2e --strict
```

## Python Test Interpreter

Python tests run through `PYTHON_TEST_BIN`. If it is unset, `tests/test.sh`
uses common pyneat locations first, then the active virtual environment, then
system `python3`.

The selected interpreter must have `pytest`, `PyYAML`, NumPy and OpenCV
installed. NumPy and OpenCV are what the e2e output assertions and the harness
self-tests decode saved frames with; this is the same set CI installs:

```bash
${PYTHON_TEST_BIN:-python3} -m pip install pytest PyYAML opencv-python
```

Without NumPy or OpenCV the harness self-tests under `tests/harness` skip with
a message naming the missing package, and `--strict` turns that skip into a
failure.

For a persistent local override, set `PYTHON_TEST_BIN` in `tests/configs/.env.local`.

## VS Code From the Palette SDK

Launch the VS Code tasks from the Palette SDK workspace under `/workspace`.
The task wrapper builds in the Palette SDK, then calls `tests/test.sh` on the
board-side workspace through `dk`.

```bash
bash tests/scripts/testing/run_vscode_test_task.sh --unit
bash tests/scripts/testing/run_vscode_test_task.sh --all
bash tests/scripts/testing/run_vscode_test_task.sh --all --strict
```

The same `tests/configs/.env.local` file is visible to the board when the workspace is
shared under `/workspace`.

## Run Individual Tests

`./tests/test.sh --example <name>` runs the tests of one example. Use native runners when you
need one specific test. They set no models or streams, so an end-to-end test skips until you
set its variables, and CTest counts a skipped test as passed.

### C++ (CTest)

```bash
export APPS_ROOT=/path/to/sima-neat/apps
cd "${APPS_ROOT}/build"

ctest -N
ctest -R "single-stream-object-detector\.metadata_json_e2e" --verbose
```

### Python (pytest)

```bash
export APPS_ROOT=/path/to/sima-neat/apps
cd "${APPS_ROOT}"

python3 -m pytest \
  examples/object-detection/multi-stream-object-detector/tests/python/test_unit.py::test_shipped_config_names_a_supported_model_input_and_labels \
  -v
```

## Environment Variables

`tests/test.sh` reads these variables:

- `SIMANEAT_APPS_TEST_MODELS_DIR` (default: `${APPS_ROOT}/models`)
- `SIMANEAT_APPS_TEST_SCOPE_FILE` (default: `${APPS_ROOT}/examples`)
- `SIMANEAT_APPS_TEST_INPUT_DIR` (default: `${APPS_ROOT}/assets/datasets-test/coco`)
- `SIMANEAT_APPS_TEST_OUTPUT_DIR` (default: `${APPS_ROOT}/sandbox-test`)
- `SIMANEAT_APPS_TEST_CLASSIFICATION_IMAGE` (default: `${APPS_ROOT}/assets/datasets-test/imagenet/goldfish.jpeg`)
- `SIMANEAT_APPS_TEST_KEEP_OUTPUT` (`1` keeps e2e output dirs, default: `1`)
- `SIMANEAT_APPS_TEST_WRITE_SUMMARY_LOGS` (`1` writes summary logs, default: `1`)
- `SIMANEAT_APPS_TEST_WRITE_PROCESS_LOGS` (`1` writes per-example command/stdout/stderr logs, default: `1`)
- `SIMANEAT_TEST_RTSP_H264_URL` (single RTSP H.264 stream URL)
- `SIMANEAT_TEST_RTSP_H264_URLS` (comma-separated RTSP H.264 URLs)
- `SIMANEAT_TEST_RTSP_H264_FPS` (whole frame rate of the first H.264 stream. The PCIe high-density e2e sets `input.fps` to it.)
- `SIMANEAT_TEST_RTSP_H265_URL` (single RTSP H.265 stream URL)
- `SIMANEAT_TEST_RTSP_H265_URLS` (comma-separated RTSP H.265 URLs)
- `SIMANEAT_TEST_RTSP_MJPEG_URL` (single RTSP MJPEG stream URL)
- `SIMANEAT_TEST_RTSP_MJPEG_URLS` (comma-separated RTSP MJPEG URLs)
- `SIMANEAT_TEST_RTSP_FACES_URL` (the face stream for the face-recognizer e2e, see [The face stream](#the-face-stream). When it is unset, the face case does not run, and `--strict` still passes.)
- `SIMANEAT_TEST_HTTP_MJPEG_URL` (single HTTP MJPEG stream URL)
- `SIMANEAT_TEST_HTTP_MJPEG_URLS` (comma-separated HTTP MJPEG URLs)
- `SIMANEAT_APPS_TEST_CONTAINER_IMAGE_DIR` (folder of the container images the Docker e2e loads, one `<container>.tar` per container, see [Container images](#container-images). When it is unset, the Docker e2e skips and `--strict` fails.)
- `SIMANEAT_TEST_USB_CAMERA` (USB camera ID from `usb_camera_ids()`; runs the single-stream `usb_camera` and `usb_camera_yuyv` e2e cases on a DevKit with a camera that lists MJPEG 1280x720 and YUYV 640x480 at 30 fps; unset, the C++ cases skip and the Python cases are not collected, with a warning, so `--strict` passes)
- `SIMANEAT_TEST_MICROPHONE` (ALSA capture device from `arecord -L`; runs the live-speech-transcriber microphone e2e on a DevKit with a microphone; unset, the case is not collected, so `--strict` passes)
- `SIMANEAT_APPS_TEST_TIMEOUT_MS` (default: `180000`)
- `SIMANEAT_APPS_HIGH_DENSITY_INITIAL_PROGRESS_TIMEOUT_MS` (high-density receiver warmup progress timeout, default: `90000`)
- `SIMANEAT_APPS_HIGH_DENSITY_STREAM_PROGRESS_TIMEOUT_MS` (high-density receiver measurement progress timeout, default: `30000`)
- `SIMANEAT_APPS_TEST_REQUIRE_E2E` (backward-compatible strict e2e env flag; prefer `--strict`)
- `SIMANEAT_APPS_TEST_LABELS_FILE` (optional labels file override)
- `SIMANEAT_APPS_TEST_INSIGHT_HOST` (default: `127.0.0.1`)
- `SIMANEAT_APPS_TEST_INSIGHT_VIDEO_PORT` (optional Insight video port override)
- `SIMANEAT_APPS_TEST_INSIGHT_METADATA_PORT` (optional Insight metadata port override)
- `NEAT_APPS_SKIP_MODEL_DOWNLOAD` (`1` skips model download before e2e, default: `0`)
- `PYTHON_TEST_BIN` (optional Python interpreter override)

## Streaming E2E Prerequisites

Streaming e2e tests require live reachable sources at test time:

- `single-stream-object-detector` (C++/Python)
- `single-stream-instance-segmenter` (C++/Python)
- `multi-stream-object-detector` (C++/Python)
- `multi-stream-tracker` (C++/Python)
- `docker/parallel-apps` (Python): the tracker's container, on a DevKit with Docker
- `face-recognizer` (C++/Python): the H.264 and H.265 streams, and the face stream below when it is set

Use [Insight](https://developer.sima.ai/software/tools/insight/) to install
videos directly from its catalog or through YouTube support. Start the required
streams and set their source URLs in the corresponding test environment
variables. Strict single-stream coverage uses H.264 RTSP, MJPEG RTSP, and HTTP
MJPEG URLs.

### The face stream

The face-recognizer e2e test needs a stream that shows the people of its gallery.
`examples/face-recognition/face-recognizer/tests/make-face-stream.sh <apps root> <out.mp4>`
builds it with FFmpeg from three COCO images in `assets/datasets/coco/`. The result is 20 s of
1280x720 H.264 at 30 fps, with no B-frames and a keyframe every second. The repository holds no
video. Serve the file on an RTSP server, such as Insight's, and set `SIMANEAT_TEST_RTSP_FACES_URL`
to its URL. The face case builds its gallery from two of the same images. It proves the pipeline,
not the recognition of a new photo of a person. Without the variable, the face-recognizer e2e runs
only on the H.264 and H.265 streams.

## Two-Stage Vulcan CI

- Stage 1 (eLxr runner): `./build.sh --only-resolve-neat-core` selects Core and
  prints it as `<ref>-<spec>`. The Vulcan build step passes that value to
  `scripts/ci/sync-sdk-sysroot.sh`, which aligns the SDK sysroot with that
  Core's Scheduler. Then
  `./build.sh --all --clean --neat-core-version <ref>-<spec>` installs the same
  Core and builds the Apps. `scripts/ci/package-apps.sh` then installs the
  `runtime` and `tests` CMake components into a runtime candidate and an
  ephemeral test bundle, which the post-build step validates.
  The published portal builds in its own job on branch pushes.
- Stage 2 (Modalix runner): overlays the test bundle, runs
  `./tests/test.sh --all --strict`, and publishes only the runtime candidate after
  every DevKit test passes. A DevKit runner cannot update the sima-cli it ships, so
  each shard installs sima-cli from its main branch into the job folder with
  `scripts/ci/install_sima_cli_main.sh` and `SIMA_CLI_VENV_DIR`, and passes it to the
  model downloads as `SIMA_CLI_BIN`. The speech packages need sima-cli 2.1.25 or newer.
- In runs with `pcie=true`, a PCIe host-and-card runner beside Stage 2
  installs the same runtime candidate on its card. It runs the suites that need
  a PCIe card, as "PCIe host and card" says.
- Alongside both, an Ubuntu job runs the repository contract tests under
  `tests/scripts` against the source checkout, because they read `build.sh`, the
  workflows and the portal sources, which the test bundle does not carry. That
  job also builds the portal on every ref. Publishing waits for it too.

## Nightly Integration

At 03:00 UTC each day, `nightly-e2e.yml` dispatches Vulcan CI on the latest
`develop` with `nightly=true`, then waits and reports its build/test result.
On Sunday it also sets `pcie=true`, which adds the PCIe jobs. GitHub runs
schedules from the copy of this workflow on `main`.
The workflow can also be started manually with a source branch to rebuild;
`develop` is the default. There is no scheduled `main` matrix entry.

It runs the same clean SDK build, package validation, repository contract tests,
and installed-runtime `./tests/test.sh --all --strict` as push CI. The `snap`
Core policy selects the latest published Core `develop` artifact at build time;
the Modalix tests install the exact Core version recorded in the new package.
`SIMANEAT_APPS_TEST_MODEL_VARIANTS=1` adds each enabled suite's model variants.

Nightly mode skips release packaging, Vulcan publication, latest promotion,
and portal/search deployment. Build archives remain ephemeral GitHub Actions
artifacts used to transfer the candidate to the Modalix job. The nightly run
summary links to the full Vulcan build and test logs. Runtime test logs and
resolved Apps/Core metadata are retained for seven days, including on failure.
Nightly and publishing runs use separate concurrency groups so they do not
cancel each other.
