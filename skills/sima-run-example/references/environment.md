# Environment

Where the agent runs, where the example's files are, and how a command runs on the DevKit.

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

## Find the example

Look for an installed bundle or a previously fetched example in this order, and use the first
that holds the example:

1. the current folder or one of its parents, when it holds `examples/` and `deps/neat-apps.json`
2. `<example>/` under the current folder, when it holds `examples/` and `deps/neat-apps.json`
3. `prebuilt-apps/` under the current folder
4. in the SDK, `/workspace/prebuilt-apps/`, any `prebuilt-apps/` under `/workspace`, then
   `/workspace/<example>/` when it holds `examples/` and `deps/neat-apps.json`
5. on the DevKit, `~/prebuilt-apps/`, then `~/<example>/` when it holds `examples/` and
   `deps/neat-apps.json`

When the user explicitly names a branch or tag, reuse a local bundle or folder only when
`neat-apps.ref` in its `deps/neat-apps.json` equals that ref. Treat a missing file as a
mismatch and fetch the requested ref instead.

The example folder is `examples/<category>/<example>`. Set
`APP_DIR=examples/<category>/<example>` and run every command from the bundle root, as the
README does.

If no matching bundle holds the example, fetch only that example. In the SDK, run it under
`/workspace`. Always take the script from `main`, because the script of an older ref has no
`--ref`. `--ref` picks the bundle:

```bash
curl -fsSL https://raw.githubusercontent.com/sima-neat/apps/main/scripts/get-example.sh | bash -s -- --ref <ref> <example>
cd <example>
```

`<ref>` is `main` unless the user named a branch or tag. If `<example>/` already exists for
another ref, pass `--dest <folder>` and enter that folder. To replace a folder that
`get-example.sh` fetched earlier, pass `--force` only when the user asks to refresh it. That
keeps its `models/`.

The fetched folder holds the example, the `assets/datasets/` folders it names, `support/`,
and `deps/`. It installs neither the Neat Library nor Insight. `deps/neat-core.json` names the
Core the example was built for, as `ref` and `spec`. Read `components` of `neat --json` on the
DevKit. The DevKit runs that Core only when all three of these hold, as the Apps installer
checks:

- `core.provenance.vulcanRef` equals `ref`. A local Core build keeps the release version but
  has another or no `vulcanRef`.
- `core.version` is the release, the tag without `v` such as `0.6.2` for `v0.6.2`, or for a
  branch ends with `+<ref>.<spec>`, such as `0.7.0+develop.88cf42a3938f`.
- `pyneat.version` equals `core.version`, after each `-` and `_` becomes `.`.

Run this check on every bundle you use, an installed one too, because the DevKit's Core may
have changed since the bundle was installed. If one fails, tell the user, because `sima-cli neat install apps@<ref>` installs the matching
Core, and stop until the user answers. Do not install it without the user's consent. The install runs `sudo apt-get`, so the user
types the password in their own terminal. The install also puts the whole bundle in
`prebuilt-apps/`. Use that bundle from then on, in place of the fetched folder.

A run that fails with `error while loading shared libraries: libsima_neat.so.<N>` has the same
cause: the example was built for another Core than the DevKit runs.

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
survives a closed terminal, and write its output to a log file. Put only the program after
`setsid nohup`, with its input, output, and errors redirected, and end the `cd` with `||` and
`;`, not `&&`. If `&` follows an `&&` list, the shell keeps the whole list in a child that holds
the SSH session's output, and the SSH command does not return:

```bash
dk shell "cd <bundle root on the DevKit> || exit 1; setsid nohup stdbuf -oL -eL ./${APP_DIR}/src/cpp/pre-built/<binary> --config ${APP_DIR}/src/common/config.yaml > /tmp/<example>.log 2>&1 < /dev/null & echo \$!"
```

`stdbuf -oL -eL` writes each line to the log when the program prints it. Without it, a C++
example's output to a file stays in its buffer until the program exits, so the startup lines
that `Expected Result` shows are missing while it runs. Keep the printed process ID (PID).

Stop only that process, never by name with `pkill -f`, which can stop another program. Check
that the PID still runs the example, then send it `SIGTERM`, which every example that runs until
stopped handles as it does Ctrl-C. The stop command you print for the user carries the same check. Name the binary, `main.py`,
or the launcher script, such as `run.sh`. On the DevKit, drop the `dk shell` wrapper:

```bash
dk shell "ps -p <pid> -o args= | grep -q <binary, main.py, or run.sh> && kill -TERM <pid>"
```

A command that sends nothing means that the process has already exited, or that the PID now
belongs to another program.

If it still runs after about 10 seconds, read its log before you send `SIGKILL` to that PID.
An example that promises lines at exit, such as `processed=`, prints them then, so read the
log after it exits. Core forwards a program's output through its own thread, and a line still
in that thread at exit can be lost. A missing line at exit fails no check when the Insight
counters rose while it ran.

Python buffers its own output when it writes to a file, and `stdbuf` does not change that.
Start a Python example in the background with `python3 -u`, or with `PYTHONUNBUFFERED=1` set
for a launcher script, so that its lines reach the log as it prints them.
