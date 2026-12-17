---
name: apps-build
description: Check the Neat Core, build a sima-neat/apps checkout with ./build.sh, and stage the bundle customers get. Use before running or testing an example from source, after changing C++ code, CMake, shared support code, or packaged files, and when a build or a run fails because of the Core version.
---

# Build the Checkout

Build in the Palette SDK that is paired with the DevKit, or on the DevKit.
[Building](references/building.md) says how each place works, how to take a pull request, and
what each failure means.

## Steps

Run every command from the repository root.

1. **Check the Core**, also when you reuse an existing build:

   ```bash
   agents/skills/apps-build/scripts/check_dependencies.sh
   ```

   It prints the Core the checkout builds against, the installed Cores, and whether they match.
   If one differs, stop. Show the user the output and the install command it prints, and
   install only after the user agrees. Pass `--branch <name>` when the checkout is detached or
   has no `.git`.

2. **Build:**

   ```bash
   ./build.sh --build-dir build
   ```

   Add `--clean` for the first build after the Core or the toolchain changed. This builds the
   examples and their tests, so stop here when you only need the tests.

3. **Stage the bundle** when you will run an example:

   ```bash
   agents/skills/apps-build/scripts/stage_bundle.sh
   ```

   It prints the bundle folder, the commit, and the number of uncommitted changes. Put all three
   in the report.

If a command fails, report its first error and stop. Fix the code when the error comes from the
change you are working on. Do not skip the Core check, or use a Core that is not installed.

## Related skills

- `apps-run-example` runs an example from the staged bundle.
- `apps-test` runs the tests of the build.
