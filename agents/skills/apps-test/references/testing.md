# Testing

## Select tests

`./tests/test.sh` sets the environment the tests need, downloads the models for `--e2e`, and reads
`tests/configs/.env.local`. Options combine:

| Option | Runs |
|---|---|
| `--example <name>` | the tests of one example. Without it, those of every example |
| `--unit`, `--e2e` | one suite. Without either, both |
| `--cpp`, `--python` | one language. Without either, both, or with `--example` each language whose suite the example's `tests/test-scope.yaml` enables |
| `--strict` | the same tests, but a skipped end-to-end test fails the run |

A suite runs only when the example's `tests/test-scope.yaml` enables it. An example whose
end-to-end suite is disabled there has a reason in that file, such as a camera. Run it by hand,
as the next section shows, and record the run.

## Run one test

Use the native runners to debug one test. Run them on the DevKit, from the repository root. CTest
names are `<example>.unit`, and `<example>.e2e` or `<example>.metadata_json_e2e`:

```bash
ctest --test-dir build -N
ctest --test-dir build -R '^<example>\.unit$' --output-on-failure
~/pyneat/bin/python3 -m pytest -c tests/pytest.ini examples/<category>/<example>/tests/python/test_unit.py::<test> -v
```

An end-to-end test reads its models and streams from environment variables, and without them it
skips. CTest counts a skipped test as passed. Set the variables and make a skip a failure:

```bash
export SIMANEAT_APPS_TEST_REQUIRE_E2E=1 SIMANEAT_APPS_TEST_MODELS_DIR="$PWD/models"
set -a; source tests/configs/.env.local; set +a
ctest --test-dir build -R '^<example>\.(metadata_json_)?e2e$' --output-on-failure
```

Run `./tests/test.sh --example <name> --e2e` once before, because it downloads the models.

## Streams

An example whose `test-scope.yaml` does not set `requires_rtsp: false` reads live streams. If
`tests/configs/.env.local` does not exist, copy `tests/configs/.env.example` to it. Set the
variables of the codecs the test uses. The test's source names them. Start the streams as
[Insight](../../apps-run-example/references/insight.md#stream-a-video) shows, and read their URLs.

Set a `_URL` variable to one URL, and a `_URLS` variable to a comma-separated list.

The tests receive the example's output themselves, on the ports Insight uses. If Insight runs on
the same DevKit, also set free ports in that file:

```bash
SIMANEAT_APPS_TEST_INSIGHT_VIDEO_PORT=19000
SIMANEAT_APPS_TEST_INSIGHT_METADATA_PORT=19100
```

Stop the slots you started after the tests.

## From the Palette SDK

The tests import PyNeat and run ARM binaries, so they run on the DevKit:

```bash
source ~/.devkit-sync.rc && dk shell "cd <checkout on the DevKit> && ./tests/test.sh --example <name> <--cpp or --python> --unit"
```

## Read the result

`test.sh` ends with `All requested tests passed.` or `Some tests failed.`, and writes logs to
`sandbox-test/`. Look for skips too, because without `--strict` a skipped test does not fail the
run. A C++ test that passes can still skip one of its cases, such as a USB camera, also with
`--strict`. `ctest --test-dir build -R '^<example>\.' -V`, with the variables above, prints each
`[SKIP]`.

| Message | Cause |
|---|---|
| `No module named 'pyneat'` | The tests run outside the DevKit, or with another Python. |
| `pytest is not available` | The output prints the command that installs it. |
| `No tests were found` | The run still passes, but it tested nothing. The build has no test of that name. Run `apps-build`, then check the name with `ctest -N`. |
| `[FAIL] strict mode requires codec stream config.` | No stream URL is set. |
| `libsima_neat.so.<N>: cannot open shared object file` | The DevKit has another Core than the build used. Run `apps-build`'s Core check. |
