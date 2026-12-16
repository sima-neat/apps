# Environment

Where the agent runs, which bundle and Core it uses, and how a command runs on the DevKit.

**Contents**

- [Where the agent runs](#where-the-agent-runs)
- [Find the example](#find-the-example)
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

`dk status` does not show how fast that share is. Over a slow network, `dk` commands can
hang and the example can run far below its rate, because it reads its files over the share.
When that happens, tell the user, and with their consent copy the bundle to a folder on the
DevKit's own disk and run it there with `dk shell`.

## Find the bundle

Examples run only from a `prebuilt-apps/` bundle that `sima-cli neat install apps` installed.
Look for one in this order, and use the first that holds `examples/` and `deps/neat-apps.json`:

1. the current folder or one of its parents
2. `prebuilt-apps/` under the current folder
3. in the SDK, `/workspace/prebuilt-apps/`, then any `prebuilt-apps/` under `/workspace`
4. on the DevKit, `~/prebuilt-apps/`

A folder without `deps/neat-apps.json` is not a bundle. If none is found, the plan offers to
install one, as [Install or update the bundle](#install-or-update-the-bundle) says.

When the user named no example, list the bundle's examples with `ls examples/*/`. The example
folder is `examples/<category>/<example>`. Set `APP_DIR=examples/<category>/<example>` and run
every command from the bundle root, as the README does.

## Check the release

`deps/neat-apps.json` names the installed bundle as `neat-apps.ref`, such as `main` or a
release tag like `v0.6.2`, and `neat-apps.spec`, its commit. Ask `sima-cli` which bundle it
installs now. It prints status lines before the JSON:

```bash
SIMA_CLI_CHECK_FOR_UPDATE=0 sima-cli neat install --json apps
```

`resolved_spec` is the latest `main` bundle. A newer bundle exists when the installed
`neat-apps.spec` does not start with it. Find the Core the newer bundle needs without
installing it: download it to a new temporary folder and read `deps/neat-core.json` from the
archive:

```bash
T=$(mktemp -d) && cd "$T" && SIMA_CLI_CHECK_FOR_UPDATE=0 sima-cli neat install apps --download-only -d . > /dev/null 2>&1 \
  && tar -xzOf neat-apps-*.tar.gz --wildcards '*deps/neat-core.json'
```

Remove that folder after the check. Run [Check the Core](#check-the-core) on that file, and
on the installed bundle's `deps/neat-core.json`, because the DevKit's Core may have changed
since the bundle was installed. Put both results in the plan.

## Check the Core

`deps/neat-core.json` names the Core a bundle was built for, as `ref` and `spec`. Read
`components` of `neat --json` on the DevKit. The DevKit runs that Core only when all three of
these hold, as the Apps installer checks:

- `core.provenance.vulcanRef` equals `ref`. A local Core build keeps the release version but
  has another or no `vulcanRef`.
- `core.version` is the Core version of `ref` and `spec`. For a release tag it is the tag
  without `v`, such as `0.6.2` for `v0.6.2`. For a branch it ends with `+<ref>.<spec>`, such as
  `0.7.0+develop.88cf42a3938f`. `sima-cli neat install --json -t minimal core@<ref>:<spec>`
  prints its `metadata_url`, and the `version` in that file is the Core version.
- `pyneat.version` equals `core.version`, after each `-` and `_` becomes `.`.

A run that fails with `error while loading shared libraries: libsima_neat.so.<N>` has failed
this check: the example was built for another Core than the DevKit runs.

## Install or update the bundle

Install or update nothing before the user agrees to the plan. The plan names what applies:

| The bundle | The latest bundle's Core | The plan offers |
|---|---|---|
| none | matches the DevKit | install the latest bundle |
| none | differs | update the DevKit's Core with the bundle, or install the bundle of the DevKit's Core |
| installed and latest, Core matches | — | nothing |
| installed, a newer one exists | matches the DevKit | keep the installed bundle, or update it |
| installed, a newer one exists | differs | keep the installed bundle, update the DevKit's Core with the bundle, or install the bundle of the DevKit's Core |
| installed, its own Core differs | any | the rows above for the latest bundle, because the installed one cannot run |

When the Core differs, name both Core versions, the DevKit's and the bundle's, and say that
updating the Core changes it for every program on the DevKit.

Install in the folder that holds `prebuilt-apps/`, or that will: the home folder on the
DevKit, or `/workspace` in the SDK. The installer asks before it replaces a bundle and before
it installs the Core or Insight, and an agent's shell cannot answer. When the bundle's Core
matches the DevKit's, run it yourself with the answers set:

```bash
SIMA_CLI_CHECK_FOR_UPDATE=0 NEAT_APPS_OVERWRITE=1 NEAT_APPS_SKIP_DEPENDENCIES=1 sima-cli neat install apps
```

`NEAT_APPS_OVERWRITE=1` replaces an installed bundle, keeps its `models/`, and moves its other
files to `.prebuilt-apps-backup/`. `NEAT_APPS_SKIP_DEPENDENCIES=1` leaves the Core and
Insight as they are. A missing Insight is installed as [Insight](insight.md#find-insight) says.

To update the DevKit's Core with the bundle, the user runs `sima-cli neat install apps` in
their own terminal from that folder and answers its questions. It runs `sudo apt-get`, so it
asks for the user's password. In the SDK it installs the Core on the paired DevKit too.
Wait for the user, then check the Core again.

The bundle of the DevKit's Core is the Apps release of the same tag: when
`core.provenance.vulcanRef` is a release tag such as `v0.6.2`, install `apps@v0.6.2` with the
command above, after checking its `deps/neat-core.json` as for the latest bundle, with
`apps@<tag>` in both `sima-cli` commands. A DevKit whose Core is not a release has no such
bundle. Tell the user, and offer only the Core update.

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

For a run that does not end by itself, start it in the background on the DevKit, so that it
survives a closed terminal, and write its output to a log file. Put only the program after
`setsid nohup`, with its input, output, and errors redirected, and end the `cd` with `||` and
`;`, not `&&`. If `&` follows an `&&` list, the shell keeps the whole list in a child that holds
the SSH session's output, and the SSH command does not return:

```bash
dk shell "cd <bundle root on the DevKit> || exit 1; setsid nohup stdbuf -oL -eL ./${APP_DIR}/src/cpp/pre-built/<binary> --config ${APP_DIR}/src/common/config.yaml > /tmp/<example>.log 2>&1 < /dev/null & echo \$!"
```

`stdbuf -oL -eL` writes each line to the log when the program prints it. Without it, a C++
example's output to a file stays in its buffer until the program exits, so the startup lines
that `Expected Result` shows are missing while it runs. Never put `stdbuf` before a launcher
script such as `run.sh`: every command in the script inherits it, and a pipeline such as `sed |
head` then fails under `pipefail` and stops the script. Keep the printed process ID (PID).

Stop only that process, never by name with `pkill -f`, which can stop another program. Check
that the PID still runs the example, then send it `SIGINT`, as Ctrl-C does. A C++ example of a
released bundle handles only `SIGINT`, and `SIGTERM` ends it before it prints its last lines. If
it still runs after about 10 seconds, send `SIGTERM`: a Python example started in the
background can ignore `SIGINT`. The stop command you print for the user carries the same check.
Name the binary, `main.py`, or the launcher script, such as `run.sh`. On the DevKit, drop the
`dk shell` wrapper:

```bash
dk shell "ps -p <pid> -o args= | grep -q <binary, main.py, or run.sh> && kill -INT <pid>"
dk shell "sleep 10; ps -p <pid> -o args= | grep -q <binary, main.py, or run.sh> && kill -TERM <pid>"
```

A command that sends nothing means that the process has already exited, or that the PID now
belongs to another program.

If it still runs about 10 seconds after `SIGTERM`, read its log before you send `SIGKILL` to
that PID. An example that promises lines at exit, such as `processed=`, prints them then, so
read the log after it exits. Core forwards a program's output through its own thread, and a
line still in that thread at exit can be lost. A missing line at exit fails no check when the
Insight counters rose while it ran.

Python buffers its own output when it writes to a file, and `stdbuf` does not change that.
Start a Python example in the background with `python3 -u`, or with `PYTHONUNBUFFERED=1` set
for a launcher script, so that its lines reach the log as it prints them.
