# Building

## Where to build

| Place | The build | The DevKit |
|---|---|---|
| Palette SDK, checkout under `/workspace` | cross-compiles | sees the same files, because it mounts `/workspace` |
| DevKit | compiles natively | is the same machine |

In the SDK, `dk` is a shell function that `~/.devkit-sync.rc` defines. Start each command that
uses it with `source ~/.devkit-sync.rc &&`. `dk status` prints the DevKit's path of
`/workspace`.

From another computer, work on the DevKit over `ssh`. Clone the branch there, or copy the
working tree with its uncommitted changes:

```bash
git ls-files -z --cached --others --exclude-standard | tar --null -T - -czf - \
  | ssh sima@<devkit> 'mkdir -p apps-src && tar -xzf - -C apps-src'
```

The copy has no `.git`, so pass `--branch` to `check_dependencies.sh`. A file you delete from
the checkout stays in the copy, so delete it there too.

## Take a pull request

Run `git status --short` first. If it prints a change, ask the user before you switch. Then run
`gh pr checkout <number>`. If that names the local branch differently from the pull request's
head branch, pass the head branch to `check_dependencies.sh --branch`, because Core publishes
under that name.

## The Core

`deps/manifest.json` selects the Core, as `CONTRIBUTING.md` "Dependency Selection" describes. A
branch takes the Core branch of the same name, or `develop` when Core has none.
`check_dependencies.sh` resolves it with `./build.sh --only-resolve-neat-core` and compares
three values of `neat --json` in each place:

- `components.core.provenance.vulcanRef` is the ref.
- `components.core.version` is the release, such as `0.6.2` for `v0.6.2`, or ends with the
  revision of a branch build.
- `components.pyneat.version` is the same version.

| Exit code | Meaning |
|---|---|
| 0 | Every Core matches. |
| 1 | A Core differs. The output names the place and the install command. |
| 2 | The check could not run. The error names the missing prerequisite. |

The install needs `sudo`, so the user types the password in their own terminal. On a DevKit
without `sudo`, the run stops here. Report the two versions, or use a DevKit that has the Core.

## The bundle

`build.sh` runs `./build.sh`, which configures CMake and builds every example, and then
`cmake --install build --component runtime --prefix prebuilt-apps`. The first build takes the
longest, and later builds compile only what changed. The bundle has the layout
`CONTRIBUTING.md` "Installed Layout" lists, without `deps/`, which only packaging writes. If `sima-cli` installed a bundle there before, the
script deletes its `deps/`, because it names another build.

Run `build.sh` again after any change to a file the bundle ships, also Python code, a README,
or `config.yaml`, because the bundle holds copies.

## Failures

| Message | Cause |
|---|---|
| `Palette SDK version <x> is not compatible` | The SDK is older than the Core needs. Update the SDK. |
| a compile error in a Neat header or API | The installed Core is not the one the checkout needs. Run `check_dependencies.sh`. |
| the old Core's version or path after an install | CMake kept it in its cache. Run `build.sh --clean`. |
| `The kernel execution failed` with `runtime-field: firmware` in a run | The Core in use may not match the firmware on the DevKit, which only a Core install updates. Run `check_dependencies.sh` and install the Core it names. |
| `libsima_neat.so.<N>: cannot open shared object file` in a run | The DevKit has another Core than the build used. |
