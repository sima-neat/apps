# Repository Rules for Examples

Where each part of an example goes, and what every change keeps true. `agents/coding-style.md`
owns how the code reads. `CONTRIBUTING.md` holds the layout, README contract, test
registration, and commands.

## Where code goes

Place each piece of code by the first question it answers yes to:

1. Does it create a `Model`, set a Neat option, build a Neat tensor, add or connect a graph
   node, build a `Run`, or push to or pull from one? It is part of the Neat flow and goes in
   the entrypoint, `src/python/main.py` and `src/cpp/main.cpp`, even when other examples hold
   the same lines.

   Exception: when `model.id` chooses between models whose orchestration differs, such as how
   each splits its input, carries state between calls, and decodes its outputs, each model gets
   one class in `utils/`, named for the model. The class holds everything that model needs: its
   Neat options, `Model`, graph, run, and its own pre- and postprocessing. Code repeated between
   the classes is expected. `main` loads the config, picks the class from `model.id`, and runs
   it. The README's Concept names each class's file.
2. Would every example need it around a Neat API call? It is a Core gap: write the smallest
   workaround in the example with a one-line comment naming what Core lacks. The review
   reports it as a Core candidate, and the maintainer decides which become Core issues. An
   option line answers question 1, so it is never a Core gap.
3. Do two or more examples need it, counting the examples still in `PENDING_EXAMPLES`? It
   goes in the shared library, `support/`.
4. Otherwise it is the example's own logic: in its entrypoint, or in its `src/python/utils/`
   and `src/cpp/utils/` when it would bury the Neat flow.

| Place | Holds | Examples |
|---|---|---|
| Entrypoint | The Neat flow: models, the whole graph, the run, and its teardown, or each model's class under the exception to #1 | `main.py`, `main.cpp` |
| `src/*/utils/` | The example's own logic, such as postprocessing or tracking | RF-DETR `postprocess.*`, the tiny drone tracker's `tracker.*` |
| `src/host/`, `src/host/utils/` | A second program that runs on the PC a PCIe card is plugged into, built there from source and not packaged, and its own logic | PCIe high-density `main.cpp`, `frame_tracker.h` |
| `support/python/sima_examples/`, `support/cpp/sima_examples/` | The shared library: code two or more examples need. It may read and convert Neat data types, such as `Tensor`, `Sample`, and `PullStatus`, and never creates a model, graph, or run | `config`, `labels`, `rtsp_probe`, `stop_signals`, `detection_egress` |
| `support/labels/` | Every class-label file, one label per line in the model's class-ID order, named for its class set | `coco80.txt`, `pcb6.txt` |
| `src/common/` | Files one example's C++ and Python share, other than label files | `config.yaml` |
| Model Registry | Reusable model preparation. Temporary preparation stays in the example's `src/common/` as one development-only flow, outside the packaged runtime | |
| `tests/utils/`, `support/cpp/sima_examples/testing/` | Test helpers two or more examples' tests use, in Python and C++ | the metadata listener |
| The example's `tests/python/`, `tests/cpp/` | Test helpers only that example's tests use | high-density `received_metadata_tracker.*` |

- When a second example needs code from one example's `utils/`, move it to `support/` in the
  same pull request, in both languages, and delete the copy.
- The shared library mirrors across languages: a helper both languages need has the same file
  name, function names, and behavior in each, such as `Config.load` in `config.py` and
  `Config::load` in `config.h`, and each names the other in its header comment. A helper only
  one language needs, such as C++ `pull_status.h`, exists only there. `support/README.md`
  lists every packaged module.
- A change to the shared library updates `support/README.md` in the same pull request: the
  module table, and any note on a helper the change leaves only some examples using. The pull
  request description lists the change in `What Changed`, and every caller is updated in that
  pull request.
- The shared library holds only generic names, keys, and defaults, and is tested once, under
  `tests/scripts/` for Python.
- The C++ `utils/` files join the example's target through `target_sources`. A Python
  entrypoint imports them with `from utils import <module>`.
- A Python entrypoint finds `support/python` in a folder above itself, as the high-density
  example does. The bundle ships that folder, `support/README.md`, `support/labels/`, and
  `support/cpp/sima_examples/` without `testing/` as reference source.
- `cmake/Packaging.cmake` declares every file the bundle and the test bundle ship. The
  exceptions are the binaries and the two `deps/*.json` files `scripts/ci/package-apps.sh`
  writes. When a pull request adds a `support/` folder that configs or code read, it adds an
  install rule for that folder there. The installed bundle and a fetched example hold only the
  folders those rules ship. List each runtime and test sample in `assets/datasets.txt` so
  local images stay out of both bundles. The packaging script points README diagrams and
  previews at the built commit because the portal stays out.
- `scripts/get-example.sh` fetches one example with the bundle's whole `support/` and `deps/`.
  It also copies each `assets/datasets/<folder>` that the example's files name. A dataset path
  built in code is missing from a fetched example. A new top-level folder that
  `cmake/Packaging.cmake` ships is missing too, until `scripts/get-example.sh` names it in its
  folder list.
  The script refuses an example whose files other than `README.md` name another example as
  `<category>/<name>`, because that example needs the whole bundle.
- `assets/datasets/` holds image sets named by what their images show, and the e2e tests read
  the same sets. A pull request that adds an image adds its row to
  `assets/datasets/SOURCES.md`, with a license that allows any use, commercial included, such
  as CC BY or CC0. The row of a CC BY image, such as a CC BY 2.0 photo from Flickr, gives the
  creator, the source URL, a link to the license, and the title when the creator gave one. A
  license link above the table covers every row of it.
  `tests/scripts/test_asset_layout_contract.py` checks the sets and the rows.
- Every label file lives in `support/labels/`, named for its class set, even when only one
  example's model uses those classes. An example keeps no label file of its own: one that
  still has a copy deletes it and names the shared file in its conversion pull request. A
  config names it as `model.labels: support/labels/<file>`, read from the working directory.
  A language-label file is named for its model, `support/labels/<model>_languages.txt`, and the
  example's code that runs that model names it, because the model decides which languages it
  reads.
  A label set with another order or count, such as COCO's 80 classes and its 91 class IDs, is
  its own file. A class ID that names no class has the line `N/A`.
- Platform tooling owns provisioning, recovery, and setup of the host, network, mounts,
  devices, and the SDK. Examples start from a prepared system.

## Config keys

- `examples/config-keys.yaml` lists the key names examples share, each with a type and a
  meaning. An example uses those names for every setting they cover. A new key names a setting
  no listed key covers, even under another name or unit.
- Name a new setting for its category, such as `input.`, `inference.`, `tracking.`, or
  `output.`, not for the example, so any example of that kind can use it. Add it to
  `examples/config-keys.yaml` in the same pull request, with a meaning that holds for any
  example, even while only one example uses it. A Core option, such as
  `RunOptions::queue_depth`, and a setting every example of its kind has, such as a tracker's
  thresholds, always get a shared name, because renaming a key later breaks every customer
  config that uses it.
- Only the example's own logic, such as BlazePose's crop scale, goes under `app.`.
  `tests/scripts/test_config_keys.py` skips the `app.` prefix, so a setting that belongs to
  a category and is hidden under `app.` loses both its shared name and the registered key's
  type check, and no test fails to say so. That check is a type predicate only: a `number`
  key accepts `2` for a threshold the registry describes as 0 to 1, so the example's own
  unit tests still own the ranges, as Tests below says.
- `tests/scripts/test_config_keys.py` checks every converted example's config files. The pull
  request that converts an example removes it from `PENDING_EXAMPLES`.
- Each shipped config holds only keys the example reads. Tests write their own values with
  the end-to-end config writer, so `config.yaml` has no test section.
- A changed key name or meaning, CLI argument, output file, or metadata field changes the
  customer surface, such as a relative `model.path` that now starts at the config file. The same pull request updates the README and tests and states the change in its
  description.

## Behavior

- The C++ and Python implementations match in models, thresholds, outputs, and metadata.
- A change to topology, queue policy, copies, buffer counts, or worker counts starts from a
  measurement, as `skills/sima-application-optimizer/SKILL.md` describes, and keeps the
  output correct.
- Real-time visualization uses Insight, with video and metadata sent through the Neat APIs.
  Offline and batch examples may read files and save or display results.
- Output files default to a path under `sandbox/`, which git ignores. The application writes
  only the outputs the config selects.
- A new example includes `src/common/config.yaml`, C++ and Python implementations, and unit
  and end-to-end tests. The pull request explains every omission.

## Tests

- CI tests the installed bundle, not the source tree. The build job builds every example and
  packages the runtime bundle and the test bundle. A DevKit job installs the runtime bundle
  with the customer's installer, unpacks the test bundle over it, and runs
  `tests/test.sh --all --strict`. CI publishes the runtime bundle only after those tests pass.
  An example therefore runs with only the files the runtime bundle ships, and a test reads
  only files the two bundles ship. Contract tests that read `build.sh`, workflows, or portal
  sources live in `tests/scripts/` and run on the source checkout. The PCIe job is the
  exception: it builds a PCIe example's `src/host/` program and its tests from the source
  checkout, as the example's README says, and runs them against the installed card bundle.
  Tests for `skills/*/scripts/` live in `tests/scripts/` and run on the source checkout too.
  `tests/README.md` "Two-Stage Vulcan CI" has the steps.
- Outside CI, nothing installs the branch's Core on the DevKit. Before a DevKit run, such as a
  validation for a pull request description, run
  `agents/skills/apps-build/scripts/check_dependencies.sh`. It resolves the Core the branch uses
  and compares it with the installed one. On a mismatch, stop and report both. Run the install
  command it prints only after the user agrees, because binaries built against one Core can
  fail to load on another Core's `libsima_neat`.
- After each change, run the tests it can break before you report it done, not the whole suite,
  which CI runs. `agents/skills/apps-test/SKILL.md` names them for each kind of change. Report a
  test that could not run, such as for lack of a DevKit, as `not verified`.
- `agents/skills/apps-write-example-tests/SKILL.md` decides which tests an example has.
- Each example's `tests/test-scope.yaml` decides which of its tests run and with which models.
  A test that needs a PCIe card sets the key `CONTRIBUTING.md` "Test Scope" names. Push runs
  skip the PCIe job, so a pull request that changes such an example or `scripts/ci/pcie/`
  records the PCIe run that section describes.
  A test that needs other hardware Apps CI lacks, such as a MIPI camera, is registered in the
  build that runs it. It is disabled in `test-scope.yaml` with that reason, and the pull
  request records its manual run. Register enabled C++ tests with CMake. `build.sh`,
  `tests/test.sh`, and workflow filters name no individual test, so one registration serves
  local runs and CI.
- `sima_neat_apps_module` installs the example binary and its unit and e2e test binaries. A
  test binary created another way is named `<example>_unit_test` or `<example>_e2e_test`,
  because `tests/test.sh` runs only those. It needs an install rule written as
  `cmake/ExampleModule.cmake` writes one for its test binaries. Without the name or the rule,
  `scripts/ci/package-apps.sh` fails.
- Unit tests check what the application leaves to its config: every shipped config loads
  with the shared `Config`, its codec, model, and label file are ones the application
  supports, and its numbers are in range. `tests/scripts/test_config_keys.py` checks that
  every key is a shared name. The application itself does none of these checks.
- Unit tests download nothing and need no live service. A broken prerequisite fails with an
  error that names it. A test runs with the inputs it names or fails.
- `support/` has no C++ test program yet, so a shared C++ helper's test lives in the first
  converted example that uses it, as C++ `detection_egress` lives in the high-density example.

## Documentation and publication

- README commands, models, paths, configuration, and expected results match the installed
  package. Run documented commands exactly as written.
- The demonstration is complete and small: every prerequisite is shipped, obtainable with a
  documented command, provided by the customer as the README states, or produced by an
  earlier documented step.
- Each example shows its graph topology in its README as one image (`topology.svg`, plus
  `topology-<mode>.svg` when an example builds a different graph for another input mode), drawn
  from its `topology*.json` with `agents/skills/apps-draw-topology-image` and referenced in
  `Concept`, as `CONTRIBUTING.md` "README Contract" says. The README draws no text flowgraph.
  A change to the parts, models, inputs, outputs, or services an example connects updates the
  spec and the image in the same pull request. `tests/scripts/test_topology_images.py` requires
  a spec for every example and fails an image that differs from what its `topology*.json`
  renders.
- README steps for live sample streams use the Insight web page: install or pick the videos
  there, start the streams, and copy their URLs into the config.
- A change to a rule every README follows accounts for every example and updates the
  template, the validator, and the contract tests that can check it.
- Repository files name no Core commit. Name the Core release, such as `Neat Core 0.6.0 or
  newer`, or the Core issue, such as `core#1081`, because a commit hash tells a reader nothing
  and goes stale.
- Files, pull request text, and review comments name no specific machine: no board, host,
  or Insight IP address or hostname, no lab or site name, and no home directory or local
  path of one person's machine, such as `/Users/<name>` or `~/py-extra`. Code and configs
  read these values from the config or the command line, and docs and logs write a
  placeholder, such as `<board-ip>`, `<insight-host>`, or `<path>`, because each reader's
  values differ and the repository is public.
- The repository is public. It holds source, docs, and shipped assets only: credentials,
  customer information, internal material, agent plans, scratch notes, and build or runtime
  artifacts stay elsewhere.

## Skills and Core API pages

`skills/sima-application-builder`, `skills/sima-application-optimizer`, and
`skills/sima-application-containerizer` teach customers' agents the public Neat APIs for any
project: inputs, graph topologies, runs, options, tuning, and running the application in a
container on a DevKit. `skills/sima-run-example` runs an installed example from its README,
`config.yaml`, and Insight, so it depends on the
[README contract](../CONTRIBUTING.md#readme-contract). A README change that alters what the
example needs, such as its input, catalog video, FPS, keys, or `Expected Result`, keeps that
contract, and a change to the contract updates the skill's references in the same pull
request. sima-cli ships only `skills/`, so `skills/` links Core paths and public URLs, never
`agents/` or other repository files.

`skills/sima-application-builder/references/core-api/` holds one page per Core API, with
its options, defaults, pitfalls, and C++ and Python differences. Customers' agents and this
repository's agents read the same pages, and
[references/core-api-pages.md](references/core-api-pages.md) says how a page is written. This
repository's conventions stay in `agents/` and `CONTRIBUTING.md`.

Every pull request feeds what its work taught back into these files:

- **Check:** before an example uses, sets, or changes a Core API, read its Core API page
  and compare it with the header and `python/src/module.cpp` at the Core that
  `deps/manifest.json` names as `neat-core`. A wrong or missing option, default, or language
  difference is fixed in the same pull request.
- **Lesson:** a finding the work established, by reading Core source or by a measurement on a
  board, goes into the one file that owns it:

  | The finding is about | It goes in |
  |---|---|
  | An API option, default, error, or behavior | Its page in `skills/sima-application-builder/references/core-api/` |
  | Which model to choose, compare, or download | `skills/sima-application-builder/references/choose-model.md` |
  | Which input, node, link, or topology to choose | `skills/sima-application-builder/references/choose-topology.md` |
  | A code pattern that spans several APIs | `skills/sima-application-builder/references/patterns.md` |
  | Results on Insight, stdout, or a display | `skills/sima-application-builder/references/output.md` |
  | Building, deploying, running, or checking an application | `skills/sima-application-builder/references/build-and-run.md` |
  | A tuning choice, with its measurement | `skills/sima-application-optimizer/references/tuning.md` |
  | How to measure a KPI on a DevKit | `skills/sima-application-optimizer/references/measurement.md` |
  | A container image, run setting, device, mount, or deployment step, with its reason | `skills/sima-application-containerizer/references/` |
  | How this repository's examples are written, tested, or reviewed | `agents/` |

- **Generalize:** write a lesson brief and to the point, as general as it holds, as a rule
  with its condition: when X, do Y, because Z. Write it by [the language rules](references/writing.md#language). It names the condition, not the example where it
  was found, and holds for any application that meets the condition. A fact that holds only for one example stays in that example's README.
  A fact about one API, such as a `BoxDecodeType` value or an option default, is stated
  exactly, because it holds wherever that API is used.
- **Correct:** a statement the work proves wrong is fixed in the same pull request, even when
  the pull request is about something else.
- **Merge:** extend or generalize an existing statement before adding a new one, so each fact
  lives in one place within `skills/`.
- **Structure:** an agent opens `SKILL.md` first and a reference only when `SKILL.md` sends it
  there, so `tests/scripts/test_customer_skills.py` holds the builder and the optimizer to
  this:
  - `SKILL.md` names every reference, script, and Core API page with the situation that calls
    for it.
  - A reference links another reference at one heading, never as a whole file. A Core API
    page links only `SKILL.md` and other pages.
  - A skill names another skill's reference in prose with the heading in quotes, such as
    the builder's `output.md` reference ("Insight"), because no link leaves its skill's
    folder.
  - A file over 100 lines opens with a contents list.
  - No link leaves its skill's folder.

Keep routing in `SKILL.md` and detail in `references/`. `version` in `playbook.yml` stays
unchanged. The pull request description lists each change under
`Rule, skill, and knowledge updates`, or writes `Rule, skill, and knowledge updates: none` with the
reason.
