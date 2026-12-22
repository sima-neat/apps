---
name: apps-write-example-tests
description: Write, trim, or review an example's unit and end-to-end tests. Use when adding or converting an example, when changing what an example outputs, when fixing a bug in an example, and when reviewing its tests.
---

# Write Example Tests

A test earns its place by running what the example does for a customer and failing when that
breaks. A few tests of the example's own logic and its end-to-end output cover more than many
checks of flags and messages.

## Review tests

Map each README mode and each piece of example logic to the assertions below. Check the
reported failures and reruns. If a regression would pass, describe the input, the wrong
result, and the missing assertion. Mark missing evidence as `not verified`. Stop after
reporting the findings. Leave the example and tests unchanged.

## Write or trim tests

1. List the behaviors the README promises: what the example outputs, where, how fast, and for
   which inputs. List the example's own logic: code in its entrypoint or `utils/` that turns
   model output into results, such as postprocessing, tracking, or routing.
2. Write one end-to-end test per README mode, in both languages. A mode is each input type
   and each output choice the README documents, such as saving on or off. It runs the example against a
   real source and asserts values the example decides: each result reaches its stream's
   channel, labels come from the label file, scores pass `inference.min_score`, and the
   throughput floor the README states holds. For saved frames, assert they decode with
   `assert_saved_frames_are_usable` in `tests/utils/output_assertions.py` and
   `saved_frames_problem` in `support/cpp/sima_examples/testing/test_process.h`, and for a
   saved stream, that it advances, with `assert_streamed_frames_are_usable` and
   `streamed_frames_problem`. Assert values the code can get wrong,
   not ones the serializer guarantees, such as a box clamped to the frame. Assert nothing that
   depends on which frames the test receives, such as where boxes fall: the test reads a few
   seconds of a live stream from wherever it has reached. Check such values in a unit test with
   a fixed input. Read metadata during
   the run, in a thread that calls `poll_messages` until exit in C++ or `wait_for_messages` in
   Python. After exit, read the rest once with `drain_pending()`. Don't loop on the value
   `poll_messages` returns. Before the success condition, it returns false after one datagram
   per port, so a message spread over several datagrams can expire. After it, it returns true
   after one datagram from the lowest port, so the other ports starve.
   A PCIe example's host tests run from its `src/host/` build. Register them there with the
   `unit` and `e2e` labels, and set the key `CONTRIBUTING.md` "Test Scope" names. An end-to-end test that needs other hardware Apps CI
   lacks, such as a MIPI camera, makes the same assertions against an input it can check.
   Register it in the build that runs it. Keep it off in `tests/test-scope.yaml` with that
   reason, and record its manual run, commands and results, in the pull request.
3. Write unit tests for the example's own logic, with real inputs and exact expected values,
   such as RF-DETR's proposal ranking and mask polygons. Add one test that every shipped config
   loads, because a broken shipped config stops the customer at the first step.
4. Break each behavior once in a throwaway copy, such as a wrong label file or an ignored
   `min_score`, and confirm a test fails. Unit tests break on any host that runs them, and
   end-to-end tests on the DevKit run that validates the change. Rewrite or delete a test that
   still passes, and record each break and the failing test in the pull request.
5. Give the C++ and Python tests the same names, inputs, and assertions. The check of the
   Model options an entrypoint builds is the exception: it runs in Python only, as "Where
   other checks live" says.

The step is done when every README behavior maps to an end-to-end assertion, every function of
the example's own logic maps to a unit test, and every test was seen failing.

## When the change fixes a bug

1. Reproduce the failure with the README command or the config the report names, and record
   the package version, the DevKit's platform version, and the expected and actual result.
2. Write the test that fails for the reported reason, at the closest layer: a unit test for
   the example's own logic, or an end-to-end assertion for a result the customer sees. Run it
   before changing the example and confirm it fails.
3. Fix the example, rerun the same test, and confirm it passes. The pull request records both
   results in `Validation`.

## When the example reads a camera or a microphone

A camera example's end-to-end test needs a known scene to check result entries, such as a
person in view, whom every COCO model labels `person`. CI has no camera, so the example's
`tests/test-scope.yaml` sets `enabled: false` with that reason for both languages, and the pull
request records an end-to-end run by hand on a DevKit with the scene in view. A microphone
test checks only a clean start and stop, because nobody need speak: it runs when
`SIMANEAT_TEST_MICROPHONE` names a device, and the pull request records a run with speech.

## When the example needs a GenAI model

A GenAI model the example loads itself, such as Whisper through `ASRModel`, comes from the Model
Registry like any other model. Name it in `tests/test-scope.yaml` with `source: model-registry`,
its `variant`, and `package: true`, and set `file` to a file inside the package, such as
`manifest.json` for a LLiMa model folder. `scripts/download_models.sh` stages the whole package
under `models/<name>/<variant>/`, as the README's unzip command lays it out, so its suites list
the model like any other. `speech-transcriber` and `live-speech-transcriber` run this way.

When a test transcribes the shipped speech sample, assert with `assert_transcript_follows_sample`
in `tests/utils/speech_sample.py`. Its phrases are words every scoped model writes. Before adding
a model to a scope, check its DevKit transcript against `SAMPLE_PHRASES` and shorten a phrase the
model writes differently, because a pull request run covers only each scope's first model.

A GenAI model behind a server the example calls is not downloaded: `scripts/download_models.sh`
fails on a `source: huggingface` entry. Name the model and its `repo` under `models` in
`tests/test-scope.yaml`, and leave it out of every suite's `models` list. The end-to-end test
that needs the model skips, with `skip_unless_e2e_ready`, unless the model directory the
shipped config names in `genai.model_dir` exists, and the pull request records its run by hand
on a DevKit with the model downloaded. The other end-to-end tests run the example with the
model switched off, as `app.describe: false` does, and assert what the README promises without
it, because that needs no model. Unit tests of the code that calls the model run it against a
stand-in with the model's `run()`, so they need no MLA.

## When the example runs on ROS 2

CI DevKits have no ROS 2, so `tests/test-scope.yaml` sets `enabled: false` for the end-to-end
suites with that reason, and the pull request records a run by hand on a DevKit that has it.
CI still runs the unit tests, so they import only files that import neither `rclpy` nor a
message package: put logic worth a unit test in `utils/` or `support/python/`.

- Source ROS 2 before the Neat environment, and set `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`, because
  ROS 2 adds pytest plugins to the path that fail to load there.
- Start `ros2 launch` with `stdin=subprocess.DEVNULL`, and stop it with one `SIGINT` to its own
  process: without a terminal on its input, it passes the signal on to its nodes. A signal to the process group reaches each node twice, and the second
  one can end a node while it exits. Then assert that the output holds each node's last line and
  not `has died`.
- Assert what ROS adds: each topic's messages arrive, a result carries the header of its input,
  a late subscriber gets the last value of a transient local topic, and an input topic receives
  from a reliable and from a best effort publisher, because a mismatch raises no error.

## Where other checks live

- The shared config reader's missing keys, mistyped and unset values, and unknown table values
  are tested once, in `tests/scripts/test_config.py`.
- Other shared library code is tested once, as `agents/rules.md` "Tests" says.
- Argument parsing, `--help`, and exit codes for a missing file need no test of their own: an
  end-to-end test runs them.
- Test helpers are exercised by the tests that use them.
- A check of the Model options an entrypoint builds, such as the preprocessing recipe a
  model needs, runs in the Python end-to-end test. It loads the example's `main.py` with
  `load_example_main`, builds the `Model` with the example's option function, and reads
  `resolved_preprocess_plan()`. A C++ test runs the example binary and cannot call the
  functions in `main.cpp`, so the pull request compares the C++ plan on a DevKit.

## C++ pitfalls

- Parse a metadata payload into a named `nlohmann::json` before you loop over a member of it.
  `for (const auto& entry : nlohmann::json::parse(text).at("data").at("segments"))` keeps only
  the reference `at()` returns, into a parse result destroyed before the loop, so the loop reads
  freed memory and can see no entries: a test written that way reported "no frame carried a
  segment" while the example sent segments.

## Writing the test config

The Python `e2e_config_writer` starts from the whole shipped config and merges the test's values
into it. The C++ `write_e2e_config` copies only the shipped config's scalars, and a list or a
list of mappings only when the test passes it, as `list_overrides` or `entry_overrides`. A C++
end-to-end test of an example whose config holds a list of mappings, such as
`tracking`, passes the shipped entries as `entry_overrides`, read with
`example_common_config(name).mapping_list(key)`; without them, the example fails with
`<config> is missing <key>`. A test that runs the example sets every placeholder value the run
reads, such as the stream URLs and the Insight host. This holds in both writers and in a unit
test that runs `main`. Otherwise `Config` stops the run with `has unset values`, as
`support/README.md` describes. A test that reads a shipped config's values loads it with
`shipped_config`, from `tests/utils/config_cases.py` or `sima_examples/testing/test_config.h`.
