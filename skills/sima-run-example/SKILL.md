---
name: sima-run-example
description: Run a Neat Apps example on a Modalix DevKit from one request. Use when the user asks to run, try, or demo an Apps example, such as single-stream-object-detector or yolo26-object-detector, from the Palette SDK or on the DevKit. It runs the examples of the prebuilt-apps bundle that sima-cli neat install apps installs, checks for a newer bundle and the Core it needs, shows one plan and waits for the user's yes, then gets the model and the input, sets config.yaml, runs the example, checks its results, and prints the Insight link or the output folder.
---

# SiMa Run Example

Run one example of the installed `prebuilt-apps/` bundle the way its README says. Work out the
whole run first, show it as one plan, and after one yes carry it out to a checked result. The
example runs on the DevKit. The agent works on the DevKit, or in the Palette SDK paired with it.

## Steps

1. **Find the environment and the bundle.** Follow [environment](references/environment.md):
   where commands run, where the bundle is, whether it is `main` or a release, whether a newer one
   exists, and whether each Core matches. Install nothing yet.

2. **Choose the example.** A name matches a folder `examples/<category>/<example>/`. If the user
   named none, list the bundle's examples and ask which one to run. With no bundle, use the
   [Apps catalog](https://github.com/sima-neat/apps#examples).

3. **Read the example.** Read its `README.md` from `Prerequisites` to the end, and
   `src/common/config.yaml` with its comments, or the other config the user named or the README's
   `Run` section reads. Note the models, each `Prepare` section, the input, the keys `Configure`
   names, the run command, and `Expected Result`, as [requirements](references/requirements.md)
   says.

4. **Find Insight**, if the example reads RTSP, sends to Insight, or has the user open an Insight
   page, as [Insight](references/insight.md) says. Choose the video, the free source slots, and the first
   free channel. Start nothing yet.

5. **Show the plan and wait.** Steps 1 to 4 only read. Print:
   - the bundle's `ref` and `spec`, whether a newer bundle exists, the Core of each and of the
     DevKit, and the choices from
     [Install or update the bundle](references/environment.md#install-or-update-the-bundle), with
     your recommendation
   - for an install or update, the full path of `prebuilt-apps/`, and a question of its own whether
     to delete or keep an existing `.prebuilt-apps-backup/`
   - the example, and C++ or Python: C++ when the example has it, unless the user asked for Python
   - what to download or prepare, and what is already there
   - the input, with the Insight slots and channels, and why you chose a video the README does
     not name. For an input that shows nothing to find, also the video of the second run that
     [the check](references/requirements.md#check-the-run) needs
   - each config key to change, with its old and new value
   - the run command, and how to stop it
   - each service to start, and each step the user must do, such as a Core update
   - each difference between the README and the config

   Continue only after the user agrees. Ask again only for something the plan did not name.

6. **Install or update the bundle**, if the plan says so. Check its Core again. If its README or
   config changes the plan, show the plan again.

7. **Prepare.** From the bundle root, run the README's `Prepare the Model` commands for each model
   the config names, then each other `Prepare` section that makes a file the run reads. Skip what
   exists. Set `SIMA_CLI_CHECK_FOR_UPDATE=0` for each `sima-cli` command, because its update
   question stops an agent's shell. Then supply the input:
   - an RTSP stream from Insight, as [Insight](references/insight.md#start-the-input-stream) says
   - an RTSP URL the user gave: start no slot, and check from the DevKit that it answers, with
     `ffprobe` if it is there, otherwise by the source line the example prints in step 9
   - images, a recording, a camera, or a microphone, as
     [requirements](references/requirements.md#the-input-the-readme-names) and the README's
     `Configure` section say

8. **Set the config.** Copy it to `<name>.orig` in its folder, unless that copy exists from an
   earlier run. Change only the keys of the plan, each on its own line, and keep a space before a
   comment's `#`. No `<placeholder>` may be left in a key the run reads.

9. **Run** the README's `Run` command, as
   [environment](references/environment.md#run-on-the-devkit) says: in the foreground when the
   example ends by itself, otherwise in the background with a log.

10. **Check the results**, as [requirements](references/requirements.md#check-the-run) says. A
    running process and rising counters are not enough: the results must fit what the input shows.
    If a check fails, apply the fix the README gives beside the step that failed, or in an older
    README's `Troubleshooting`, and run again, or report the check with its output.

11. **Report.** Print the example, the command, each check with its numbers, and what you could not
    check. Print the Insight link, or the output folder and its file count. For a run that goes on,
    print how to stop it and the slots you started, and how to restore the config from `.orig`.

## Rules

- Ask only for what the README, the config, or the environment does not answer, and before an
  action the README does not call for.
- If a step fails, report the cause. Do not build from source, change the example, or use a Core
  that does not match.
- Never stop or reassign an Insight stream you did not start. The one exception is a `stopped`
  slot that holds a file: use it only with the user's yes, and assign its `file` and `fps` again
  after the run (see `references/insight.md`). Never take a `playing`, `external`, or `pulled` slot.
- If the README and the config disagree, follow the config and report the difference.

## Examples with their own steps

Follow the README for an example that also runs a program on an x86-64 host, such as a PCIe
example, and for one without `src/common/config.yaml`, such as `parallel-apps`.

## Related skills

`sima-application-builder` changes an example or writes a new application.
`sima-application-optimizer` makes it faster.
