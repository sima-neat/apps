# Source

How to take a branch or a pull request, where the build runs, which Core it needs, and how to
build the bundle the checkout would ship.

## The checkout

For a branch, run `git fetch origin <branch>` and `git switch <branch>`. For a pull request,
run `gh pr checkout <number>`, or without `gh`,
`git fetch origin pull/<number>/head:pr-<number>` and `git switch pr-<number>`. Then
`git status --short` must be empty. When it is not, the user's local changes would mix with
the source, so ask the user first.

To run the user's local changes, stay on the current branch. The run builds the working tree,
so the result holds for the commit plus those changes. Say so in the result.

## Where the build runs

| The agent runs | The build runs | The DevKit runs the bundle from |
|---|---|---|
| in the Palette SDK, with the checkout under `/workspace` | in the SDK, which cross-compiles for the DevKit | the DevKit's copy of `/workspace`, through `dk` |
| on the DevKit | on the DevKit, which has `cmake` and `g++` | the same folder |
| on another computer | on the DevKit, in a copy of the checkout | the copy |

In the SDK, the checkout must be under `/workspace`, because the DevKit sees only that folder.

From another computer, copy the files git tracks, the local changes, and new files git does
not ignore, so the copy builds what the user sees:

```bash
git ls-files -z --cached --others --exclude-standard -- . ':!portal' ':!docs' \
  | tar --null -T - -czf /tmp/apps-src.tgz
scp /tmp/apps-src.tgz sima@<devkit>:
ssh sima@<devkit> 'rm -rf ~/apps-src && mkdir ~/apps-src && tar -xzf ~/apps-src.tgz -C ~/apps-src'
```

`portal/` and `docs/` hold the Apps Portal and documentation, which the build does not read,
and leaving them out cuts the copy to about a fifth. Copy the checkout again after each
change, and keep its `prebuilt-apps/models/` on the DevKit, because the models are large.

## The Core

`./build.sh --only-resolve-neat-core` writes `deps/neat-core.json` and prints the Core the
checkout builds against as `<ref>-<spec>`, as `CONTRIBUTING.md` "Dependency Selection"
describes. A branch takes the Core branch of the same name, or `develop`. Compare that file
with `neat --json` on the DevKit by the three checks of the customer skill's
[environment](../../../../skills/sima-run-example/references/environment.md#find-the-example).

`./build.sh` without `--all` builds against the Core already installed where it runs, not
the one the checkout names. When the two differ, the build can still pass, and the run then
checks the example on the installed Core only. Put both versions in the plan and let the user
choose:

- run on the installed Core, and name it in the result, or
- install the checkout's Core first. `./build.sh --only-install-neat-core` installs it where
  the build runs, through `sima-cli neat install core@<ref>:<spec>`. When the build runs in
  the SDK, the DevKit needs the same command too. It calls `sudo apt-get`, so the user types
  the password in their own terminal.

A run that fails with `error while loading shared libraries: libsima_neat.so.<N>` was built
against another Core than the DevKit runs.

## Build and install

From the checkout root:

```bash
./build.sh
rm -rf prebuilt-apps/assets prebuilt-apps/examples prebuilt-apps/scripts prebuilt-apps/support
cmake --install build --component runtime --prefix prebuilt-apps
```

`./build.sh` configures CMake again on each call and builds every example. Use it, not
`cmake --build` alone: CMake reads `assets/datasets.txt` and the example list when it
configures, so a build directory configured before files were added or moved installs a
stale list, and the install fails with `file INSTALL cannot find`. CMake names each
executable's target after its source path, not the example, and the install copies every
example's executable, so build them all. A later build compiles only what changed.

The install writes the layout of the bundle customers get: each executable in
`examples/<category>/<example>/src/cpp/pre-built/`, the Python code, `support/`, and the
`assets/datasets/` files of `assets/datasets.txt`. It does not write `deps/`, which the
packaging script adds for a release. The `rm -rf` removes the files of an earlier install, so
a file the branch deleted does not stay, and keeps `prebuilt-apps/models/`, which the README's
model commands fill.

## Python

The README activates `~/pyneat` and installs the example's `requirements.txt` into it. On some
DevKits `~/pyneat` links to a folder that only root may change, and the install fails with
`Permission denied`. Then make a venv that sees PyNeat, and use it in place of `~/pyneat`:

```bash
python3 -m venv ~/venv-apps
echo "$(~/pyneat/bin/python3 -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')" \
  > "$(~/venv-apps/bin/python3 -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')/pyneat.pth"
source ~/venv-apps/bin/activate
pip install -r ${APP_DIR}/src/python/requirements.txt
```

Check it with `python3 -c 'import pyneat'` before the run.
