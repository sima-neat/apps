# Environment

Where the agent runs, where the example's files are, and how a command runs on the DevKit.

## Where the agent runs

Run `neat --json` and read `environment.mode`:

| `environment.mode` | The agent runs | The example runs |
|---|---|---|
| `elxr-sdk` | in the Neat SDK container | on the paired DevKit, through `dk` |
| `modalix-board` | on the DevKit | in the same shell |

If `neat` is missing, the agent is on neither. Ask the user for the DevKit address and run
every later command over `ssh sima@<devkit>`.

In the SDK, `dk` is a shell function that `~/.devkit-sync.rc` defines, and only interactive
shells load that file. In an agent's shell, start each command that uses `dk` with
`source ~/.devkit-sync.rc &&`. If the file is missing, no DevKit is paired.

`dk status` prints the paired DevKit, its address, and the workspace sync. If it
reports no DevKit, tell the user to pair one with `sima-cli sdk setup --devkit <ip>`, and stop.
The SDK maps `/workspace` to a folder on the DevKit, so the bundle must be under `/workspace`.

## Find the example

Look for an installed bundle in this order, and use the first that holds the example:

1. the current folder or one of its parents, when it holds `examples/` and `deps/neat-apps.json`
2. `prebuilt-apps/` under the current folder
3. in the SDK, `/workspace/prebuilt-apps/`, then any `prebuilt-apps/` under `/workspace`
4. on the DevKit, `~/prebuilt-apps/`

The example folder is `examples/<category>/<example>`. Set
`APP_DIR=examples/<category>/<example>` and run every command from the bundle root, as the
README does.

If no bundle holds the example, fetch only that example. In the SDK, run it under `/workspace`:

```bash
curl -fsSL https://raw.githubusercontent.com/sima-neat/apps/main/scripts/get-example.sh | bash -s -- <example>
cd <example>
```

The fetched folder holds the example, the `assets/datasets/` folders it names, `support/`,
and `deps/`. It installs neither the Neat Library nor Insight. Compare the Core version in
`deps/neat-core.json` with `components.core.version` of `neat --json` on the DevKit. If they
differ, tell the user, because `sima-cli neat install apps` installs the matching Core. Do not
install it without the user's consent.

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

`dk shell "<command>"` runs one command on the DevKit over SSH. `dk status` prints the
DevKit's path for `/workspace`.

For a run that does not end by itself, start it in the background on the DevKit, so that it
survives a closed terminal, and write its output to a log file:

```bash
dk shell "cd <bundle root on the DevKit> && setsid nohup ./${APP_DIR}/src/cpp/pre-built/<binary> --config ${APP_DIR}/src/common/config.yaml > /tmp/<example>.log 2>&1 & echo \$!"
```

Keep the printed process ID. To stop the run, send it `SIGINT` with `kill -INT <pid>`, as
Ctrl-C does, so the example prints its final line.
