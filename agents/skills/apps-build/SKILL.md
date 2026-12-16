---
name: apps-build
description: Check the Neat Core and build a sima-neat/apps checkout into the prebuilt-apps/ bundle customers get. Use before running or testing an example from source, after changing C++ code, CMake, shared support code, or packaged files, and when a build or a run fails because of the Core version.
---

# Build the Checkout

Build in the Palette SDK that is paired with the DevKit, or on the DevKit.
[Building](references/building.md) says how each place works, how to take a pull request, and
what each failure means.

## Steps

1. Run the Core check from the repository root:

   ```bash
   agents/skills/apps-build/scripts/check_dependencies.sh
   ```

   It prints the Core the checkout builds against, the installed Cores, and whether they match.
   If one differs, stop. Show the user the output and the install command it prints, and
   install only after the user agrees. Pass `--branch <name>` when the checkout is detached or
   has no `.git`.

2. Build and stage the bundle:

   ```bash
   agents/skills/apps-build/scripts/build.sh
   ```

   Add `--clean` for the first build after the installed Core changed. The script ends with the
   bundle folder, the commit, and the number of uncommitted changes. Put all three in the
   report.

If a script fails, report its first error and stop. Fix the code when the error comes from the
change you are working on. Do not build with other commands, skip the Core check, or use a Core
that is not installed.

## Related skills

- `apps-run-example` runs an example from the bundle.
- `apps-test` runs the tests of the build.
