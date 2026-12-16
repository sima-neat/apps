---
name: sima-run-example
description: Run a Neat Apps example on a Modalix DevKit from one request. Use when the user asks to run, try, or demo an Apps example, such as single-stream-object-detector or yolo26-object-detector, from the Palette SDK or on the DevKit. It runs the examples of the prebuilt-apps bundle that sima-cli neat install apps installs, checks for a newer bundle and the Core it needs, shows one plan and waits for the user's yes, then installs or updates the bundle when the plan says so, gets the model and the input, starts the RTSP stream in Insight, sets config.yaml, runs the example, checks the output, and prints the Insight link or the output folder.
---

# SiMa Run Example

Run one example of the installed `prebuilt-apps/` bundle the way its README says, without asking the user anything the README,
the config, or the environment answers. Work out the whole run first, show it to the user as
one plan, and after one yes carry it out to a checked result. The example runs on the DevKit.
The agent may work in the Palette SDK container that is paired with the DevKit, or on the DevKit.

Two kinds of example do not fit these steps. Tell the user, and follow the example's README
with them instead:

- an example whose README runs a program on an x86-64 host, such as a PCIe example, whose
  host program needs the PCIe driver on that host
- an example that has no `src/common/config.yaml`, such as `parallel-apps`, which packages
  other examples

## Steps

1. **Choose the example.** If the user named an example, use it. A name matches the folder
   name under `examples/<category>/`, such as `single-stream-object-detector`. If the user
   named none, list the examples of the installed bundle, as
   [environment](references/environment.md#find-the-bundle) says, and ask which one to run.
   With no bundle, list the [Apps catalog](https://github.com/sima-neat/apps#examples). Ask
   nothing else at this step. Done when one example folder is chosen.

2. **Find the environment and the bundle.** Read [environment](references/environment.md).
   It tells where the agent runs, how to reach the DevKit, where the `prebuilt-apps/` bundle
   is, whether a newer bundle exists, and whether each bundle's Core matches the DevKit's.
   Install and update nothing yet. Done when the DevKit answers, and either `APP_DIR` points at
   the example in a bundle whose Core matches the DevKit's and no newer bundle exists, or the
   plan's choices are noted as
   [Install or update the bundle](references/environment.md#install-or-update-the-bundle)
   says. Read the example's files from the installed bundle, or from the
   [Apps catalog](https://github.com/sima-neat/apps#examples) until the bundle is installed.

3. **Read the requirements.** Read the example's `README.md` from `Prerequisites` to
   `Troubleshooting`. Then choose the config the README's `Run` command reads: the packaged
   `src/common/config.yaml`, unless the user named another config or profile that the README
   lists, or the README says its setup writes another file that the run then reads, such as
   `config.local.yaml`. For such a file, read the config the setup writes it from until it
   exists. Read the chosen config with its comments, and use it in every later step: the
   inputs, slots, and channels to plan, the keys to change, and the checks. Write down, as
   [requirements](references/requirements.md) says:
   - each model the config names and the commands that download it
   - each other `Prepare` section that makes a file or folder the run reads, such as
     `Prepare the Memory Bank` or `Prepare the Gallery`, and what it makes
   - the input kind: RTSP streams, a folder of images, a USB or MIPI camera, or none, as
     [requirements](references/requirements.md#the-input-kind) reads it from the config
   - the input the README names for it, such as a catalog video, its FPS, or an image folder
   - each key the `Configure` section names, and the value it needs
   - the run command, and the lines and files `Expected Result` promises

   Done when the config is chosen and every item has a value or a named source that the next
   steps supply.

4. **Find Insight.** Skip this step when the example neither sends to Insight, nor reads RTSP,
   nor has the user open an Insight page, such as the GenAI tab the `neat-genai-studio` README
   opens. Otherwise follow [Insight](references/insight.md) to find where Insight runs: in the SDK,
   on the DevKit, or on another host. Check every place it lists before asking the user. For
   RTSP input or Insight output, read the catalog, the source slots, and the active channels,
   and choose the video, the free slots, and the first free channel. Start, restart, and
   install nothing yet: if Insight is installed but stopped, or missing, note that for the
   plan. Done when the host and ports the run will use, and its video, slots, and channels
   when it streams, are known, or the plan names the Insight start or install that comes
   first.

5. **Show the plan and wait for the user.** Steps 1 to 4 only read. Before anything
   downloads, starts, or changes, print the plan and ask the user once whether to go ahead:
   - the bundle: the installed one with its `neat-apps.ref` and `neat-apps.spec`, or the one
     to install; whether a newer bundle exists; each Core it needs and the DevKit's Core; and
     the choices that apply, with your recommendation
   - the example, the bundle folder, and the C++ or Python entrypoint
   - each model and dataset to download, each other `Prepare` section to run, and each
     file or folder that is already there
   - the input: the catalog video with its FPS and why you chose it, the Insight slots to
     start, and the channels the output shows on; or the RTSP URL the user gave, with no
     slot; or the image folder or camera
   - each `config.yaml` key to change, with its current and its new value
   - the run command, whether it runs in the foreground or the background, and how to stop it
   - each service to start, such as a stopped Insight, and anything that needs the user, such
     as a Core or Insight install
   - any README and config difference

   Stop until the user answers. If the user changes the plan, update it and show it again.
   Done when the user agreed. After that, do not ask again unless a step needs something the
   plan did not name, such as a password or an install.

6. **Prepare the bundle, the models, and the files.** If the plan installs or updates the
   bundle, do that first, as
   [environment](references/environment.md#install-or-update-the-bundle) says, and check its
   Core again. Read the example's README and config again when the bundle changed, and stop
   and show the plan again when a step 5 item changed. Then run the commands of
   `Prepare the Model` from the bundle root for each model the config names: `model.path`,
   every `path` of a `model:` list, and any other model file or directory the README
   prepares. Then run every other `Prepare`
   section that makes a file or folder the run reads, such as a memory bank or a face gallery,
   in the README's order. Step 7 does the input sections, such as `Prepare Insight`. Skip a
   command whose file or folder already exists. Run each command with
   `SIMA_CLI_CHECK_FOR_UPDATE=0` set, because `sima-cli` otherwise asks whether to update,
   finds no answer in the agent's shell, and stops. Done when the plan's bundle is installed
   and every file or folder the README's commands make exists. A config that holds a
   `<placeholder>` model path gets the README's path in step 8.

7. **Get the input.** Start Insight first if the plan says so, as
   [Insight](references/insight.md#find-insight) says. Get only what the README names. For a folder of images, use the folder
   the README names under `assets/datasets/`. For RTSP, import the catalog video the README
   names, or the plan chose, into Insight, check again that the plan's slots and channels are
   still free, start the stream at the README's FPS, and read its RTSP URL, as
   [Insight](references/insight.md#start-the-input-stream) says. When the user gave an RTSP
   URL instead, keep it: start no slot for it, and check from the DevKit that it answers, with
   `ffprobe` when the DevKit has it, otherwise by the source and frame size the example prints
   when it starts in step 9. The Insight output still needs its free channels. For a camera, find it as the
   README's `Configure` section says. For a speech example, the shipped WAV file is already
   in the bundle; for `live-speech-transcriber`'s microphone, pick a capture device from `arecord -L` on the DevKit,
   as [requirements](references/requirements.md#the-input-the-readme-names) says. If the README tells you to verify a source, such as
   with `ffprobe` from the DevKit, run that check. Done when every input the config needs
   exists, and each RTSP stream's Insight slot is `playing` or the URL the user gave answers.

8. **Set config.yaml.** Use the config that step 3 chose. Copy it to `<name>.orig` next to
   it once,
   then change only the keys the plan listed. Replace each value on its own line and keep the
   line's comment, with a space before its `#`: without one, YAML reads the comment as part of
   the value. Keep a relative path relative to the place the config comment names. If the README's `Run` section sets
   shell variables, such as `CONFIG`, set them in the same command as the run, and keep only
   the line that names the chosen config. Done when every key has its value and
   no `<placeholder>` is left in the keys the run reads.

9. **Run the example.** Run the command of the README's `Run` section as written, such as a
   C++ executable, a Python script, or a launcher script. If it offers both C++ and Python, run
   the C++ executable, unless the user asked for Python. Run it on the DevKit as [environment](references/environment.md#run-on-the-devkit)
   says. Run an example that ends by itself in the foreground. Start an example that runs
   until stopped in the background with its output in a log file, and keep it running for the
   user. Done when the process started and printed its first line.

10. **Check the run.** Compare what the run printed and wrote with `Expected Result`, as
   [requirements](references/requirements.md#check-the-run) says. For Insight output, read
   the ingest statistics twice, a few seconds apart, as
   [Insight](references/insight.md#check-the-output) says. If a check fails, read
   `Troubleshooting`, fix the cause, and run again. Done when every promised line, file, or
   rising counter is seen and the result counts are above zero on most frames, or the failing
   check is named with its output.

11. **Show the result.** Print the example name, the command that ran, and the checks that
    passed. Print the Insight viewer link for Insight output, the Insight page the README
    names, such as its GenAI tab, for an example the user drives from Insight, or the absolute
    path of the output folder and its file count for files. For a run that keeps running, print its process
    ID and how to stop it, the Insight slots you started and how to stop them, and how to
    restore the config the run used from its `.orig` copy, such as
    `cp config-30x720p20fps.yaml.orig config-30x720p20fps.yaml`, in its folder.

## Rules

- Ask the user for the example name when none was given, once for the plan in step 5, for a
  value that no file, command, or API gives, such as a password, and before an action the
  README does not call for, such as installing software. Ask nothing that the README, the
  config, or the environment answers.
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
