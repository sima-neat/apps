---
name: apps-add-or-convert-example
description: Add or convert a sima-neat/apps example. Use to create a new example, and to convert an existing one to the shared config keys, shared library, and Neat flow.
---

# Add or Convert an Example

The reference is `examples/object-detection/high-density-multi-stream-object-detector`, with
`examples/object-detection/rfdetr-detection-segmentation` for two models with host work
between them. Read the reference's `main.py`, `main.cpp`, `src/common/config.yaml`, and tests,
then `agents/coding-style.md` and `agents/rules.md`.

## Steps

1. Read the issue the pull request will close, and the nearest shipped example. For a
   conversion, list what the README advertises: inputs, outputs, CLI arguments, config keys,
   and printed results. The step is done when each item is marked kept, or dropped with the reason the pull request will state.
2. Write `config.yaml` with the key names `agents/rules.md` "Config keys" sets, and remove the
   example from `PENDING_EXAMPLES` in `tests/scripts/test_config_keys.py`. An example with a
   different model per stream lists them as `model` entries, a `mapping_list` in
   `examples/config-keys.yaml`, instead of `model.path`, `model.id`, and `model.labels`. An
   example that compares several models on the same input lists them the same way, one entry
   per model, run in list order, and an example that chains models lists one entry per stage,
   named by its `id`. The step is done when
   that test passes and every key left in `config.yaml` names a setting the README or the
   code needs.
3. Read the config as `agents/coding-style.md` "Configuration" describes, and move the
   example's config checks into its unit tests as `agents/rules.md` "Tests" describes. The
   step is done when the application holds no config struct, no config checks, and no
   `--validate-config-only`, and the unit tests load every shipped config.
4. Write `main` as `agents/coding-style.md` "Flow" and "Graph topology" describe. The step is
   done when every option was checked against its page in `docs/neat-api-cheat-sheet/` and the
   Core header, as `agents/rules.md` "Skills and cheat sheet" says, every page the header
   contradicts is fixed, and no assignment restates a default.
5. Place every other piece of code as `agents/rules.md` "Where code goes" decides. Use a public
   Neat API where one does the job, such as `decode_bbox_tensor` for box payloads. The step is
   done when a search of the other examples, converted and pending, finds no copy of a helper
   this example keeps to itself.
6. Read the example once as a customer and simplify it. Delete what no entrypoint reaches,
   including environment variables, profiling paths, and validation that repeats a check the
   config reader makes. Inline a helper that has one caller and hides nothing. The step is
   done when you can say, for each remaining function and option, who needs it.
7. Write the tests with `agents/skills/apps-write-example-tests/SKILL.md`.
8. Write the README with `agents/skills/apps-write-readme/SKILL.md`, in the sections and order
   `CONTRIBUTING.md` "README Contract" sets, and draw or update the graph topology image in
   `Concept` with `agents/skills/apps-draw-topology-image/SKILL.md`. For a new example or a
   conversion, apply the skill to the whole README. For a later change to an example added or
   converted earlier, change only the lines that each changed key, argument, and output
   affects, and mark only the sentences in those lines. The step is done when the image shows
   every part and link `main` connects.
9. List what the work taught, and place each lesson as `agents/rules.md` "Skills and cheat
   sheet" describes. The step is done when each lesson is written, briefly and generally, into its
   file, each one Lift covers is also in `skills/`, or the pull request records
   `Rule, skill, and knowledge updates: none` with the reason.
10. Build in the Palette SDK, run the unit and end-to-end tests in both languages on a Modalix
    DevKit with the commands in `CONTRIBUTING.md` "Run one example's tests", install the
    branch package with `sima-cli neat install apps@<branch>`, and follow the installed
    README. The step is done when the pull request records each result and marks anything not
    run `not verified`.
11. Review the full diff against the pull request's target branch in a fresh session or
    subagent that has not seen the implementation. Give it the issue, the target branch, and
    the path `agents/skills/apps-review-pr/SKILL.md`, and tell it to follow that file. The
    step is done when each applicable finding is fixed and the checks a fix affects ran again.
