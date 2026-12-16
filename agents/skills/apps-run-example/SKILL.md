---
name: apps-run-example
description: Run a sima-neat/apps example from this checkout on a Modalix DevKit and verify its results. Use when a contributor asks to run, try, demo, or check an example from a branch, a pull request, or local changes, to rerun it with another input, model, or setting, and as the final check after changing an example. An installed customer bundle belongs to sima-run-example.
---

# Run an Example from Source

Run the example from the bundle `apps-build` stages, so the run checks the code, the config, and
the package together. Each step is one script. The scripts stop with an error that names the
cause. Report that error. Do not replace a script with commands of your own, and do not change
the example to make it run.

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

3. **Build** with [`apps-build`](../apps-build/SKILL.md), unless the bundle already holds the
   current source.

4. **Start the input.** For RTSP, stream the video the README names from Insight. For images,
   the bundle already holds the folder. See
   [configuration](references/configuration.md#the-input).

   ```bash
   $PY $S/stream_input.py start --video <catalog asset path> --fps <fps>
   ```

5. **Configure.** Set every key that holds a `<placeholder>`:

   ```bash
   $PY $S/configure.py <example> --set input.source=<rtsp url> --set output.insight.host=<host>
   ```

6. **Download the models** the config names. See [models](references/models.md).

   ```bash
   $PY $S/download_models.py <example>
   ```

7. **Run.** See [running](references/running.md).

   ```bash
   $PY $S/run.py start <example> --language cpp
   ```

   For an example that ends by itself, then run `$PY $S/run.py wait <example>`.

8. **Verify.** Check the output first. For an example that sends to Insight, stop it and count
   its results too, because it sends a message for a frame in which it found nothing:

   ```bash
   $PY $S/verify.py output <example>
   $PY $S/run.py stop <example>
   $PY $S/verify.py results <example> --language cpp
   ```

   Compare the log with `Expected Result`. See [running](references/running.md#verify).

9. **Report.** Print the commit and local changes, the Core, the language, each check with its
   numbers, and what was not verified. Start the example again if the user wants to watch it,
   and print the Insight link. Otherwise stop the slots you started with
   `$PY $S/stream_input.py stop <slot>`.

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
whose models are whole folders and whose result is text in the log.
