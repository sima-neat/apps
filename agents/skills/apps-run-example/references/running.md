# Running

Every example runs from `staged-apps/`, as the README's commands do from `prebuilt-apps/`.

## An example that ends by itself

Run the README's command with `config.run.yaml` in place of `config.yaml`, and keep its log:

```bash
(
  cd staged-apps && mkdir -p sandbox/run && touch sandbox/run/<example>.start && set -o pipefail
  APP_DIR=examples/<category>/<example>
  ./$APP_DIR/src/cpp/pre-built/<example> --config $APP_DIR/src/common/config.run.yaml 2>&1 | tee sandbox/run/<example>.log
  echo "exit code $?"
)
```

For Python, the command starts with `~/pyneat/bin/python3 -u $APP_DIR/src/python/main.py`.

## An example that runs until it is stopped

| Command | What it does |
|---|---|
| `run.py start <example> [--language cpp\|python]` | Starts the example in the background with `config.run.yaml`, watches it for 10 seconds, and prints its log. It fails when the example ended with an error. |
| `run.py status <example>` | Prints whether the example runs, and the end of its log. |
| `run.py stop <example>` | Sends `SIGTERM`, which an example handles as Ctrl-C, and prints its exit code. |

The log is `staged-apps/sandbox/run/<example>/run.log`. Only one run of an example can be active.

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

## Check the output

Judge the run by the README's `Expected Result`:

- Each line it shows, if any, appears in the log, with values of the same kind, and no error
  appears that the README describes beside a step or, in an older README, under
  `Troubleshooting`. An example can print some lines only when it stops.
- **Files:** the run ended with exit code 0. The output folder holds the files `Expected Result`
  names, each written by this run and not empty. When it promises one file per image, count the
  input images and the files. Files of an earlier run stay in the folder, so count only
  those of `find <folder> -type f -newer sandbox/run/<example>.start`.
- **Insight:** the counters of every channel rise, as
  [Insight](insight.md#check-that-the-output-arrives) shows.

Rising counters prove only that the output arrives. An example sends a message for a frame in
which it found nothing. Read the counts the example prints, and decide from `Expected Result`
what they should be. Zero can be right, such as zero defects on good parts. Zero objects on a
video full of them means that the example is broken.

When the example prints no counts, [read its metadata](insight.md#read-the-metadata), or run its
end-to-end tests with [`apps-test`](../../apps-test/SKILL.md), which check the results. Without
either, report that the run confirmed only the delivery, and ask the user to look at the Insight
link.

## Failures

| Symptom | Cause |
|---|---|
| `libsima_neat.so.<N>: cannot open shared object file` | The build used another Core. Run `apps-build`'s Core check. |
| the run ends while it opens the stream | The RTSP URL does not answer from the DevKit, or `input.codec` differs from the stream. |
| a counter does not rise in Insight | The example still loads its models, or `output.insight.host` or a port is wrong as the DevKit sees it. |
| the example still runs after `stop` | Report it with the log. An example that ignores `SIGTERM` has a bug. |
