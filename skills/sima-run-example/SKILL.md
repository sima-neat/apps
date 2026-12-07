---
name: sima-run-example
description: Run a Neat Apps example on a Modalix DevKit from one request. Use when the user asks to run, try, or demo an Apps example, such as single-stream-object-detector or yolo26-object-detector, from the Neat SDK or on the DevKit. It gets the model and the input, starts the RTSP stream in Insight, sets config.yaml, runs the example, checks the output, and prints the Insight link or the output folder.
---

# SiMa Run Example

Run one Apps example the way its README says, without asking the user anything the README,
the config, or the environment answers. The example itself always runs on the DevKit. The
agent may work in the Neat SDK container that is paired with the DevKit, or on the DevKit.

## Steps

1. **Choose the example.** If the user named an example, use it. A name matches the folder
   name under `examples/<category>/`, such as `single-stream-object-detector`. If the user
   named none, list the examples of the installed bundle (`ls examples/*/`) or of the
   [Apps catalog](https://github.com/sima-neat/apps#examples) and ask which one to run. Ask
   nothing else at this step. Done when one example folder is chosen.

2. **Find the environment and the example.** Read [environment](references/environment.md).
   It tells where the agent runs, how to reach the DevKit, and where the example's files are.
   If the example is not on disk, fetch only that example with `get-example.sh`, as that page
   says, because it brings only the `assets/datasets/` folders the example names. Done when
   `APP_DIR` points at the example folder, the commands run from the bundle root, and the
   DevKit answers.

3. **Read the requirements.** Read the example's `README.md` from `Prerequisites` to
   `Troubleshooting`, and its `src/common/config.yaml` with its comments. Write down, as
   [requirements](references/requirements.md) says:
   - each model the config names and the commands that download it
   - the input kind: RTSP streams, a folder of images, a USB or MIPI camera, or none
   - the input the README names for it, such as a catalog video, its FPS, or an image folder
   - each key the `Configure` section names, and the value it needs
   - the run command, and the lines and files `Expected Result` promises

   Done when every item has a value or a named source that the next steps supply.

4. **Prepare the models.** Run the commands of `Prepare the Model` from the bundle root for
   each model the config names: `model.path`, every `path` of a `model:` list, and any other
   model file or directory the README prepares. Skip a model whose file or directory already
   exists. Done when every file or directory the README's commands make exists. A config that
   holds a `<placeholder>` model path gets the README's path in step 7.

5. **Find Insight.** Skip this step when the example neither sends to Insight nor reads RTSP.
   Otherwise follow [Insight](references/insight.md) to find where Insight runs: in the SDK,
   on the DevKit, or on another host. Check every place it lists before asking the user. Done
   when the Insight API answers and the host and ports the DevKit must use are known.

6. **Get the input.** Get only what the README names. For a folder of images, use the folder
   the README names under `assets/datasets/`. For RTSP, import the catalog video the README
   names into Insight, start it as a stream at the README's FPS, and read its RTSP URL, as
   [Insight](references/insight.md#start-the-input-stream) says. For a camera, find it as the
   README's `Configure` section says. If the README tells you to verify a source, such as
   with `ffprobe` from the DevKit, run that check. Done when every input the config needs
   exists and each RTSP stream's Insight slot is `playing`.

7. **Set config.yaml.** Use the packaged `src/common/config.yaml`, unless the user named
   another config or profile that the README lists. Copy it to `<name>.orig` next to it once,
   then change only the keys step 3 listed. Replace each value on its own line and keep the
   line's comment. Keep a relative
   path relative to the place the config comment names. If the README's `Run` section sets
   shell variables, such as `CONFIG`, set them in the same command as the run, and keep only
   the line that names the chosen config. Done when every key has its value and
   no `<placeholder>` is left in the keys the run reads.

8. **Run the example.** Run the command of the README's `Run` section as written, such as a
   C++ executable, a Python script, or a launcher script. If it offers both C++ and Python, run
   the C++ executable, unless the user asked for Python. Run it on the DevKit as [environment](references/environment.md#run-on-the-devkit)
   says. Run an example that ends by itself in the foreground. Start an example that runs
   until stopped in the background with its output in a log file, and keep it running for the
   user. Done when the process started and printed its first line.

9. **Check the run.** Compare what the run printed and wrote with `Expected Result`, as
   [requirements](references/requirements.md#check-the-run) says. For Insight output, read
   the ingest statistics twice, a few seconds apart, as
   [Insight](references/insight.md#check-the-output) says. If a check fails, read
   `Troubleshooting`, fix the cause, and run again. Done when every promised line, file, or
   rising counter is seen, or the failing check is named with its output.

10. **Show the result.** Print the example name, the command that ran, and the checks that
    passed. Print the Insight viewer link for Insight output, or the absolute path of the
    output folder and its file count for files. For a run that keeps running, print its process
    ID and how to stop it, the Insight slots you started and how to stop them, and how to
    restore `config.yaml` from `config.yaml.orig`.

## Rules

- Ask the user only for the example name, for a value that no file, command, or API gives,
  such as a password, or before an action the README does not call for, such as installing
  software.
- Download only the model, the images, and the video the chosen example needs.
- Never stop or reassign an Insight stream that another program reads, and never take over a
  stream with the `external` or `pulled` state. Use a free source slot.
- If the README and the config disagree, follow the config and report the difference.

## Related work

- Changing what the example does, or writing a new application, belongs to the
  `sima-application-builder` skill.
- Making the example faster belongs to the `sima-application-optimizer` skill.
- Insight API details beyond this skill belong to the `sima-use-neat-insight` skill when it is
  installed, otherwise to the [Insight documentation](https://developer.sima.ai/software/tools/insight/).
