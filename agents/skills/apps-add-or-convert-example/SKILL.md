---
name: apps-add-or-convert-example
description: Add or convert a sima-neat/apps example. Use to create a new example, and to convert an existing one to the shared config keys, shared library, and Neat flow.
---

# Add or Convert an Example

The reference is `examples/object-detection/high-density-multi-stream-object-detector`, with
`examples/object-detection/rfdetr-detection-segmentation` for two models with host work
between them. Read the reference's `main.py`, `main.cpp`, `src/common/config.yaml`, and tests,
then `agents/coding-style.md` and `agents/rules.md`.

## What the example must deliver

Choose the order of work around the example. Start with the issue and the behavior a
customer should see. Use the checks below to verify the result. For a bug fix, reproduce
the failure before changing the code, as the test skill describes. If a check is blocked,
finish the independent checks and record what remains unverified.

1. Read the issue the pull request will close, and the nearest shipped example. For a
   conversion, list what the README advertises: inputs, outputs, CLI arguments, config keys,
   and printed results. For each item, record whether it stays or why the
   pull request drops it.
2. Write `config.yaml` with the key names `agents/rules.md` "Config keys" sets, and remove the
   example from `PENDING_EXAMPLES` in `tests/scripts/test_config_keys.py`. An example with a
   different model per stream lists them as `model` entries, a `mapping_list` in
   `examples/config-keys.yaml`, instead of `model.path`, `model.id`, and `model.labels`. An
   example that compares several models on the same input lists them the same way, one entry
   per model, run in list order, and an example that chains models lists one entry per stage,
   named by its `id`. Run the config key test and keep only settings the README
   or code needs.
3. Read the config as `agents/coding-style.md` "Configuration" describes, and move the
   example's config checks into its unit tests as `agents/rules.md` "Tests" describes. Remove
   the config struct, config checks, and `--validate-config-only` from the application.
   Load every shipped config in the unit tests.
4. Write `main` as `agents/coding-style.md` "Flow" and "Graph topology" describe. Check each
   option against its page in `skills/sima-application-builder/references/core-api/` and the
   Core header, as `agents/rules.md` "Skills and Core API pages" says. Correct pages that
   disagree with the header and remove assignments that restate defaults.
5. Place every other piece of code as `agents/rules.md` "Where code goes" decides. Use a public
   Neat API where one does the job, such as `decode_bbox_tensor` for box payloads. Search converted
   and pending examples for copies before keeping a helper local.
6. Read the example once as a customer and simplify it. Delete what no entrypoint reaches,
   including environment variables, profiling paths, and validation that repeats a check the
   config reader makes. Inline a helper that has one caller and hides nothing. Identify who
   needs each remaining function and option.
7. Write the tests with `agents/skills/apps-write-example-tests/SKILL.md`.
8. Write the README with `agents/skills/apps-write-readme/SKILL.md`, in the sections and order
   `CONTRIBUTING.md` "README Contract" sets, and draw or update the graph topology image in
   `Concept` with `agents/skills/apps-draw-topology-image/SKILL.md`. For a new example or a
   conversion, apply the skill to the whole README. For a later change to an example added or
   converted earlier, change only the lines that each changed key, argument, and output
   affects, and mark only the sentences in those lines. Check the image against every part
   and link `main` connects.
9. List what the work taught, and place each lesson as `agents/rules.md` "Skills and Core API
   pages" describes. Write each lesson, briefly and generally, in the one file that owns it.
   If there are none, record
   `Rule, skill, and knowledge updates: none` with the reason.

## Verify the result

Put steps 1 to 4 in the plan you show the user, with the DevKit, the models, and the input
they need. Once the user approves the plan, carry them out without asking again.

1. Build with `agents/skills/apps-build/SKILL.md`.
2. Run the unit and end-to-end tests the change affects, in each language the example has, with
   `agents/skills/apps-test/SKILL.md`.
3. Run the staged example as its README says and verify its results, in each language, with
   `agents/skills/apps-run-example/SKILL.md`.
4. If a check fails, find the cause, fix the code or the test, and run the affected checks
   again. If a check is blocked, continue with the others.
5. When CI has published the branch package, install it with
   `sima-cli neat install apps@<branch>` and follow the installed README. Record the result of
   each check in the pull request, and mark missing evidence `not verified`.
6. Review the full diff against the pull request's target branch in a fresh session or
   subagent that has not seen the implementation. Give it the issue, the target branch, and
   the path `agents/skills/apps-review-pr/SKILL.md`, and tell it to follow that file. Fix
   each applicable finding and rerun the checks it affects.
