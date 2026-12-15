---
name: apps-run-example
description: Build a sima-neat/apps example from this source checkout and run it on a Modalix DevKit. Use when a contributor asks to run, try, or check an example from a branch, a pull request, or local changes, such as to verify a pull request before review. It shows one plan and waits for the user's yes, then builds the C++ examples, installs the bundle the checkout would ship into prebuilt-apps/, runs the example the way its README says, and prints the Insight link or the output folder. A customer's installed bundle belongs to sima-run-example.
---

# Run an Example from Source

Build what this checkout ships, then run the example from that bundle the way a customer
would, so the run checks the README, the config, and the package together. This skill covers
the source part: the checkout, the Core, the build, and the bundle. Reading the README,
finding Insight, the models, the input, the config, the run, and its check follow the
customer skill [`sima-run-example`](../../../skills/sima-run-example/SKILL.md) and its
references, with the bundle this skill installs as the bundle root. Read
[source](references/source.md) before the first step.

## Steps

1. **Choose the source and the example.** Use the current checkout, unless the user names a
   branch or a pull request. Then fetch and check it out as
   [source](references/source.md#the-checkout) says. Never discard a local change to do it:
   if the working tree has one, ask the user. Choose the example as `sima-run-example` step 1
   says, from `examples/*/*` of the checkout. Done when one example folder is chosen and
   `git rev-parse --short HEAD` and `git status --short` are written down.

2. **Find the environment.** Find where the agent runs as the customer skill's
   [environment](../../../skills/sima-run-example/references/environment.md#where-the-agent-runs)
   says, and where the build runs as [source](references/source.md#where-the-build-runs)
   says. Done when the DevKit answers and the folder the DevKit runs the bundle from is known.

3. **Check the Core.** Write down the Core the checkout builds against and the Core the
   DevKit runs, as [source](references/source.md#the-core) says. Install nothing yet. Done
   when both are known and they match, or the mismatch is noted for the plan.

4. **Read the requirements and find Insight.** Follow `sima-run-example` steps 3 and 4 with
   the example's README and config in the checkout. The bundle installs them unchanged. Done
   as those steps say.

5. **Show the plan and wait for the user.** Print the plan of `sima-run-example` step 5. Put
   these first:
   - the source: the branch or pull request, the commit, and any local change it includes
   - the Core the checkout wants and the Core the DevKit runs, and what the user must decide
     when they differ
   - the build command, where it runs, and the bundle folder it installs to

   Stop until the user answers. Done when the user agreed.

6. **Build and install the bundle.** Build and install as
   [source](references/source.md#build-and-install) says. When the build fails, print the
   first error and stop: a broken build is a result for the user, not a step to work around.
   Done when the example's executable is in `prebuilt-apps/` under
   `examples/<category>/<example>/src/cpp/pre-built/`, and its Python entrypoint, when it has
   one, under `src/python/`.

7. **Run and check.** From the bundle root, follow `sima-run-example` steps 6 to 10:
   prepare the models and files, get the input, set the config, run, and check. The bundle
   root is `prebuilt-apps/`, so README commands run there unchanged. For Python, set up the
   environment as [source](references/source.md#python) says. Run C++ unless the user asked
   for Python or both.

   Then check that the run finds something, not only that it sends. Insight counts metadata
   messages, and an example sends one per frame even when it finds nothing. Read the result
   counts the example prints, such as `poses=` or `(<n> detections)`. When it prints them
   only at exit, stop it after the Insight check, read them, and start it again for the user.
   When it prints none, such as `single-stream-object-detector`, whose `processed=` counts
   frames, count them as
   [requirements](../../../skills/sima-run-example/references/requirements.md#count-the-results)
   says. A count near zero on most frames fails the check: name the input and the count,
   because the input shows nothing the model finds, or the example is broken. Done when the
   counts are above zero on most frames, or the failure is reported.

8. **Show the result.** Print what `sima-run-example` step 11 prints, and first the source
   and the commit that ran, and whether the working tree held local changes. Then print one
   line in the form `apps-write-pr-description` wants under Validation: the claim, the
   venue, such as `Modalix DevKit, firmware <version>, Core <version>, C++`, and the result.
   Name a Core mismatch the user accepted in that line.

## Rules

- Ask the user as `sima-run-example` "Rules" says, and also before checking out another
  branch over local changes, and before installing a Core.
- Never commit, push, or change a file the checkout tracks. The run changes only
  `prebuilt-apps/`, which git ignores, and the files outside the checkout the steps name.
- Never change the example to make it run. Report what fails, with the command and its
  output, because the run checks the checkout as it is.

## Related work

- Writing or converting the example belongs to `apps-add-or-convert-example`.
- Its tests belong to `apps-write-example-tests`, and `CONTRIBUTING.md` "Run one example's
  tests" runs them.
- The pull request description belongs to `apps-write-pr-description`.
