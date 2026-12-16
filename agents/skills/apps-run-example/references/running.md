# Running

## Start, wait, and stop

| Command | What it does |
|---|---|
| `run.py start <example> [--language cpp\|python]` | Starts the example in the background with `config.run.yaml`, watches it for 10 seconds, and prints its log. It fails when the example ended with an error. |
| `run.py wait <example> [--timeout <seconds>]` | Waits for an example that ends by itself, and prints its exit code. |
| `run.py status <example>` | Prints whether the example runs, and the end of its log. |
| `run.py stop <example>` | Sends `SIGTERM`, which an example handles as Ctrl-C, and prints its exit code. |

The example runs from `prebuilt-apps/`, as the README's commands do. Its log is
`prebuilt-apps/sandbox/run/<example>/run.log`. Only one run of an example can be active.

## Python packages

Install the example's packages once. The scripts need PyYAML from them, also for a C++ run:

```bash
~/pyneat/bin/pip install -r examples/<category>/<example>/src/python/requirements.txt
```

If the install fails with `Permission denied`, report it, because the user does not own
`~/pyneat` on that DevKit.

## From the Palette SDK

`dk shell` runs a command on the DevKit. Take the DevKit's path of the checkout from
`dk status`:

```bash
source ~/.devkit-sync.rc && dk shell "cd <checkout on the DevKit> && ~/pyneat/bin/python3 agents/skills/apps-run-example/scripts/run.py start <example>"
```

## Verify

`verify.py output <example>` checks the last run. It prints one `PASS` or `FAIL` line per check
and exits 0 only when all pass:

- **Image example:** the run ended with exit code 0, and `output.dir` holds one new image per
  input image, or a report file, and no empty file.
- **Insight example:** the example runs, and the video and metadata counters of each channel rise
  between two readings. If Insight runs in the SDK with remapped ports, pass `--first-channel 0`.
  The readings repeat until 180 seconds after the start, because an example loads its models
  before it sends. `--startup <seconds>` changes that limit, also for `results`.

`verify.py results <example> [--language cpp|python]` runs the example once more with its
output sent to the script instead of Insight, until 40 seconds after the first message. For each stream, it prints how many
messages hold results, and it fails when fewer than half do. A failure means that the input
shows nothing the model finds, or that the example is broken. Look at the input before you
decide. `--min-share 0.1` fits an input that shows its objects only at times. Say so in the
report.

For an image example, read the counts in the log. `0 detections` on every image is a failure.

The scripts do not compare the log with the README. Check that each line `Expected Result` shows
appears with values of the same kind, and that no error from `Troubleshooting` does.

## Failures

| Symptom | Cause |
|---|---|
| `libsima_neat.so.<N>: cannot open shared object file` | The build used another Core. Run `apps-build`'s Core check. |
| the run ends while it opens the stream | The RTSP URL does not answer from the DevKit, or `input.codec` differs from the stream. |
| the video counter does not rise | `output.insight.host` or the port is wrong as the DevKit sees it. |
| the example still runs after `stop` | Report it with the log. An example that ignores `SIGTERM` has a bug. |
