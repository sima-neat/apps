---
name: apps-run-example
description: Run a sima-neat/apps example from this checkout on a Modalix DevKit and verify its results. Use when a contributor asks to run, try, demo, or check an example from a branch, a pull request, or local changes, to rerun it with another input, model, or setting, and as the final check after changing an example. An installed customer bundle belongs to sima-run-example.
---

# Run an Example from Source

Run the example from the bundle `apps-build` stages, so the run checks the code, the config, and
the package together. The scripts do the steps that must work the same way every time, and stop
with an error that names the cause. Report that error. Do not change the example to make it run.

The scripts run on the DevKit, from the repository root, with PyNeat's Python:

```bash
S=agents/skills/apps-run-example/scripts
PY=~/pyneat/bin/python3
```

The example's Python packages, which include the PyYAML the scripts need, must be installed in
that Python, as [running](references/running.md#python-packages) shows.

From the Palette SDK, send each command through `dk shell`, as
[running](references/running.md#from-the-palette-sdk) shows.

## Steps

1. **Read the example.** Read its `README.md` and `src/common/config.yaml`. Note the input, the
   keys `Configure` names, each `Prepare` section, and `Expected Result`. Use the language the
   user asked for. Otherwise choose C++ when the example has `src/cpp/main.cpp`, and Python when
   it has only `src/python/main.py`.

2. **Show the plan and wait.** Print the example, the commit and local changes, the models to
   download, the input, the keys to set, and the commands. Continue after the user agrees. Skip
   the wait when the user already approved this run, such as in the plan of
   `apps-add-or-convert-example`.

3. **Build and stage** with [`apps-build`](../apps-build/SKILL.md). When you staged
   this source earlier and nothing changed since, run only its Core check.

4. **Start the input.** For RTSP, stream the video the README names from a free Insight slot, as
   [Insight](references/insight.md#stream-a-video) shows. For images, the bundle already holds the
   folder.

5. **Configure.** Set every key that holds a `<placeholder>`. Call the script also when you set no
   key, because the later steps read the config it writes. See
   [configuration](references/configuration.md).

   ```bash
   $PY $S/configure.py <example> --set input.source=<rtsp url> --set output.insight.host=<host>
   ```

6. **Download the models** the config names. See [models](references/models.md).

   ```bash
   $PY $S/download_models.py <example>
   ```

7. **Run.** For an example that ends by itself, use the README's command with `config.run.yaml`.
   For one that runs until it is stopped, start it in the background:

   ```bash
   $PY $S/run.py start <example> --language cpp
   ```

   [Running](references/running.md) shows both.

8. **Check the output** of this run, without starting it again. Compare the log with
   `Expected Result`, and check the files it wrote or the channels it sends to, as
   [running](references/running.md#check-the-output) says.

9. **Report.** Print the commit and local changes, the Core, the language, each check with its
   numbers, and what was not verified.

   If the example still runs, print the Insight link, and wait until the user has looked. Then
   stop it with `$PY $S/run.py stop <example>`, check its last lines, and stop the slots you
   started.

## Rerun with a change

| Change | Repeat |
|---|---|
| input or another key | steps 4 and 5, then 7 and 8. `configure.py` starts from the packaged config, so pass every `--set` again |
| model | steps 5 to 8 |
| code, README, or packaged config | steps 3 and 5 to 8 |

Stop the example before you start it again.

## Examples these scripts do not run

Follow the README for `neat-genai-studio`, which has its own launcher,
`pcie-high-density-multi-stream-object-detector`, which also runs a host program,
`parallel-apps`, which runs containers, and `speech-transcriber` and `live-speech-transcriber`,
whose models are whole folders and whose result is text in the log. Do the same for the examples
under `examples/ros2/`, which need ROS 2 sourced before the Neat environment.
