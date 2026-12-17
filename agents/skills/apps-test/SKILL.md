---
name: apps-test
description: Choose and run the sima-neat/apps tests a change affects, for one example, one language, one suite, or one test. Use after changing an example, shared support code, tests, configs, READMEs, skills, or build files, before opening or updating a pull request, and when asked to run or debug a test.
---

# Test a Change

Run the tests the change can break, not the whole suite. CI runs every test on the pull request.
[Testing](references/testing.md) holds the commands for one test, the stream settings, and what
each result means.

## Steps

1. **List the changed files** with `git status --short` and
   `git diff --name-only $(git merge-base HEAD origin/develop)`.

2. **Choose the tests** from the table. Take every row that matches a changed file.

   | Changed | Run |
   |---|---|
   | one example's C++ code | `./tests/test.sh --example <name> --cpp` |
   | one example's Python code | `./tests/test.sh --example <name> --python` |
   | one example's `config.yaml`, models, or `test-scope.yaml` | `./tests/test.sh --example <name>`, and the repository checks |
   | `support/python/` or `support/cpp/` | the repository checks, and for each example that uses the file, `./tests/test.sh --example <name> --unit`. Run `--e2e` for one example of each kind that uses it, such as one detector and one tracker |
   | `tests/utils/`, `support/cpp/sima_examples/testing/` | `./tests/test.sh --unit`, and `--e2e` for one example that uses the file |
   | a README, `portal/`, `agents/`, `skills/`, `scripts/`, `cmake/`, or `build.sh` | the repository checks |

   `git grep -l <module or header name> -- examples` lists the examples that use a shared file.

3. **Run the repository checks** on any computer with Python 3.10 or newer, `pytest`, `PyYAML`,
   NumPy, and OpenCV. They need no DevKit:

   ```bash
   python3 -m pytest -c tests/pytest.ini --rootdir=. tests/scripts
   python3 scripts/validate_readmes.py
   ```

4. **Check the Core** before any test runs on the DevKit, also when only Python tests run, with the
   first step of [`apps-build`](../apps-build/SKILL.md). If a Core or PyNeat differs, stop as that
   step says, because the results would not be those of this branch.

5. **Build** with the second step of `apps-build` when a C++ test runs. The tests run the binaries
   in `build/`, so do not stage the bundle. Skip the build when the approved plan already built
   this source and no C++ code, CMake file, or Core changed since.

6. **Run the unit tests** on the DevKit, from the repository root. They need no model and no
   stream. `pytest` and the example's Python packages must be in PyNeat's Python. The C++ tests
   need PyYAML from them:

   ```bash
   ~/pyneat/bin/pip install pytest -r examples/<category>/<name>/src/python/requirements.txt
   ./tests/test.sh --example <name> --cpp --unit
   ```

   Pass the language of step 2 here and in step 7: `--cpp`, `--python`, or neither for both.

7. **Run the end-to-end tests** on the DevKit with `--strict`, so a missing model or stream fails
   instead of skipping:

   ```bash
   ./tests/test.sh --example <name> --cpp --e2e --strict
   ```

   The script downloads the models. An example that reads RTSP needs the stream URLs that
   [testing](references/testing.md#streams) describes.

8. **Report** each command, its result, and each test that was skipped or not run, as
   `not verified` with the reason.

If a test fails, find the cause. Fix the code when the behavior is wrong, and the test when its
expectation is wrong. Then run the affected tests again. Never delete, skip, or loosen a test to
make it pass.

## Related skills

- `apps-write-example-tests` decides which tests an example has.
- `apps-run-example` runs the staged example as a customer does. Tests do not replace that run.
