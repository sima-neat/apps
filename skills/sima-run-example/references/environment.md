# Environment

Where commands run, which bundle and Core the run uses, and how to start and stop it.

- [Where the agent runs](#where-the-agent-runs)
- [Find the bundle](#find-the-bundle)
- [Check the release](#check-the-release)
- [Check the Core](#check-the-core)
- [Install or update the bundle](#install-or-update-the-bundle)
- [Run on the DevKit](#run-on-the-devkit)

## Where the agent runs

Run `neat --json` and read `environment.mode`:

| `environment.mode` | The agent runs | The example runs |
|---|---|---|
| `elxr-sdk` | in the Palette SDK container | on the paired DevKit, through `dk` |
| `modalix-board` | on the DevKit | in the same shell |

If `neat` is missing, the agent runs on another computer. Ask the user for the DevKit address,
run `neat --json` over `ssh sima@<devkit>`, and follow the `modalix-board` row from then on,
with every command on the DevKit sent over `ssh sima@<devkit>` in place of `dk shell`.

In the SDK, `dk` is a shell function that `~/.devkit-sync.rc` defines, and only interactive
shells load that file. In an agent's shell, start each command that uses `dk` with
`source ~/.devkit-sync.rc &&`. If the file is missing, no DevKit is paired.

`dk status` prints the paired DevKit, its address, and the workspace sync. If it
reports no DevKit, tell the user to pair one with `sima-cli sdk setup --devkit <ip>`, and stop.
The SDK maps `/workspace` to a folder on the DevKit, so the bundle must be under `/workspace`.

If `dk` commands hang or the example runs far below its rate, the share is slow. Tell the user, and
with their consent copy the bundle to the DevKit's own disk and run it there with `dk shell`.

## Find the bundle

The installed bundle is a folder named `prebuilt-apps` that holds `deps/neat-apps.json`,
`deps/neat-core.json`, and more than one `examples/<category>/<example>/`. Use the first one found:

1. the current folder or one of its parents
2. `prebuilt-apps/` under the current folder or under one of its parents
3. in the SDK, `/workspace/prebuilt-apps/`
4. on the DevKit, `~/prebuilt-apps/`

Two other folders hold the same files. Skip them, also when the agent starts inside one, and look
further: `.prebuilt-apps-backup/`, the previous bundle that the installer keeps, and a folder with
one example, which is a single-example download.

`ls -d examples/*/*/` lists its examples. Set `APP_DIR=examples/<category>/<example>` and run every
command from the bundle root, as the README does.

## Check the release

`deps/neat-apps.json` names the installed bundle: `ref` is `main` or a release tag such as
`v0.6.2`, and `spec` its commit. This prints the latest `main` bundle as `resolved_spec`:

```bash
SIMA_CLI_CHECK_FOR_UPDATE=0 sima-cli neat install --json apps
```

For an installed `main` or release bundle, a newer one exists when its `spec` does not start with
`resolved_spec`.

Run only a `main` or release bundle. If `ref` is another branch, such as `develop`, do not run the
bundle, even when its Core matches: offer a replacement from
[the table](#install-or-update-the-bundle), and stop if the user declines it.

If the user named a release, such as `v0.6.2`, it takes the place of the latest bundle in the table,
and `apps@v0.6.2` the place of `apps` in the commands. An installed bundle with another `ref` is not
the one they asked for. If they named another branch, say that this skill runs only `main` and
releases.

To learn the Core of a bundle without installing it, read `deps/neat-core.json` from the download,
and remove the folder after:

```bash
T=$(mktemp -d) && cd "$T" && SIMA_CLI_CHECK_FOR_UPDATE=0 sima-cli neat install apps --download-only -d . > /dev/null 2>&1 \
  && tar -xzOf neat-apps-*.tar.gz --wildcards '*deps/neat-core.json'
```

When no bundle is installed, read the example's `README.md` and config for the plan from the same
download.

## Check the Core

`deps/neat-core.json` names the Core a bundle needs, as `ref` and `spec`. Compare it with
`components` of `neat --json` on the DevKit. The Core matches only when all three hold:

- `core.provenance.vulcanRef` equals `ref`.
- `core.version` is the tag without `v` for a release, such as `0.6.2` for `v0.6.2`, or ends with
  `.<spec>` for a branch.
- `pyneat.version` equals `core.version`, when `-`, `_`, and `.` count as the same character.

`error while loading shared libraries: libsima_neat.so.<N>` in a run means that they differ.

## Install or update the bundle

| The installed bundle | The latest bundle's Core | Offer |
|---|---|---|
| is the latest, and its Core matches | matches | nothing |
| is older, and its Core matches | matches | keep it, or update it |
| is older, and its Core matches | differs | keep it, or update the Core with the bundle |
| is missing, of another branch, or its Core differs | matches | install the latest bundle |
| is missing, of another branch, or its Core differs | differs | update the Core with the bundle, or install the bundle of the DevKit's Core |

The installer works in the current folder. Run it in the folder that holds the installed
`prebuilt-apps/`, or, when there is none, in the home folder on the DevKit or `/workspace` in the
SDK. Name the full path of `prebuilt-apps/` in the plan.

**Ask about an old backup first.** Replacing a bundle moves it to `.prebuilt-apps-backup/` next to it,
except `models/`, which stays. The installer first deletes the backup of an earlier update, which can
hold the only copy of a config the user changed. If `.prebuilt-apps-backup/` exists, give its full path
in the plan and ask whether to delete it or to keep it. Delete it only when the user says so: after a
yes to the plan alone, keep it. To keep it, rename it before the install:

```bash
mv .prebuilt-apps-backup ".prebuilt-apps-backup-$(date +%Y%m%d-%H%M%S)"
```

**Install or update a bundle** whose Core matches yourself, in that folder:

```bash
SIMA_CLI_CHECK_FOR_UPDATE=0 NEAT_APPS_OVERWRITE=1 NEAT_APPS_SKIP_DEPENDENCIES=1 sima-cli neat install apps
```

The variables answer the installer's questions, which an agent's shell cannot, so it does not ask
about the backup either.

**The bundle of the DevKit's Core** is the Apps release with the same tag: for `vulcanRef`
`v0.6.2`, put `apps@v0.6.2` in place of `apps` in the command. Check its `deps/neat-core.json` first,
as above. A Core that is not a release has no such bundle: then only the Core update is left.

**Update the Core** only through the user. Name both Core versions, and say that the update changes
the Core for every program on the DevKit. The user runs `sima-cli neat install apps` in their own
terminal, because it asks questions and needs the `sudo` password. Then check the Core again.

## Run on the DevKit

On the DevKit, run the README's command from the bundle root.

In the SDK, run the same command through `dk` from the bundle root under `/workspace`. `dk`
maps the executable, the current folder, and path arguments to the DevKit's copy of
`/workspace`:

```bash
dk ./${APP_DIR}/src/cpp/pre-built/<binary> --config ${APP_DIR}/src/common/config.yaml
```

For Python, run the script the same way, after the README's `pip install` ran once on the
DevKit through `dk shell`:

```bash
dk shell "cd <bundle root on the DevKit> && source ~/pyneat/bin/activate && pip install -r ${APP_DIR}/src/python/requirements.txt"
dk ${APP_DIR}/src/python/main.py --config ${APP_DIR}/src/common/config.yaml
```

If that `pip install` fails with `Permission denied`, `~/pyneat` belongs to root, as on a shared
DevKit. Do not change it. Install the requirements into a folder of your own, and set
`PYTHONPATH` to it in the same command as the run:

```bash
source ~/pyneat/bin/activate && pip install --target /tmp/<example>-pydeps -r ${APP_DIR}/src/python/requirements.txt
PYTHONPATH=/tmp/<example>-pydeps python3 -u ${APP_DIR}/src/python/main.py --config ${APP_DIR}/src/common/config.yaml
```

`dk shell "<command>"` runs one command on the DevKit over SSH. `dk status` prints the
DevKit's path for `/workspace`.

Start a run that does not end by itself in the background, and keep the printed process ID:

```bash
dk shell "cd <bundle root on the DevKit> || exit 1; setsid nohup stdbuf -oL -eL ./${APP_DIR}/src/cpp/pre-built/<binary> --config ${APP_DIR}/src/common/config.yaml > /tmp/<example>.log 2>&1 < /dev/null & echo \$!"
```

Keep `||` and `;` as written: after `&&`, the SSH command does not return. For Python, replace
`stdbuf -oL -eL <binary>` with `~/pyneat/bin/python3 -u <script>`, because the system Python has no
PyNeat. If you installed the requirements with `--target`, put `env PYTHONPATH=<folder>` before it.
Before a launcher script such as `run.sh`, use no `stdbuf`, because it breaks the script's pipelines,
and put `env PYTHONUNBUFFERED=1` there.

Stop only that process, and check first that the ID still belongs to it. `SIGINT` comes first,
because a C++ example of a released bundle prints its last lines only then. A Python example started
in the background can ignore it:

```bash
dk shell "ps -p <pid> -o args= | grep -q <binary, main.py, or run.sh> && kill -INT <pid>"
dk shell "sleep 10; ps -p <pid> -o args= | grep -q <binary, main.py, or run.sh> && kill -TERM <pid>"
```

Read the log after the process exits. A last line can be missing from it.

An example under `examples/ros2/` needs ROS 2 sourced before the Neat environment, which `dk`
does not do. Run it through `dk shell`, with the run command of its README: `ros2 launch` for an
example of several nodes, or `python3 -u ${APP_DIR}/src/python/main.py --config <config>` for
one node:

```bash
dk shell "cd <bundle root on the DevKit> || exit 1; source /usr/local/ros2/setup.bash; source ~/pyneat/bin/activate; setsid nohup <run command> > /tmp/<example>.log 2>&1 < /dev/null & echo \$!"
```

Stop it by its process group, with the minus sign before the ID. The `&` in the command above
makes `ros2 launch` ignore `SIGINT`, but its nodes handle it, and the launcher ends after them:

```bash
dk shell "ps -p <pid> -o args= | grep -q <app.launch.py or main.py> && kill -INT -- -<pid>"
```
