---
name: sima-application-containerizer
description: Package a working Neat application, C++ or Python, as a Docker image and run it on a SiMa Modalix DevKit. Use when someone wants to containerize or dockerize an application, build an ARM64 image in the Palette SDK, push it to the SDK's container registry, start, stop, or read the logs of a container on the DevKit with `dk container` or plain `docker`, or when a container cannot load Neat, open the accelerator, or stop cleanly.
---

# SiMa Application Containerizer

Start from an application that runs on the DevKit and produces its output there. The image
holds the application: its binary or Python files, its config, its model, and its label files.
It starts `FROM scratch` unless the user names a base image, as [image](references/image.md)
explains. The container takes Neat, the MLA runtime, GStreamer, and the system libraries from
the DevKit, read-only, and opens the DevKit's accelerator and codec devices. It runs the same
Neat as a native run, so the binary must be built against the Core the DevKit runs. Building or
fixing the application belongs to the `sima-application-builder` skill.

Work in the Palette SDK shell. On a host with the Palette SDK installed, `sima-cli neat sdk`
opens that shell, and `sima-cli neat sdk "<command>"` runs one command in it, with the registry
addresses and `dk` in place. Both need a terminal, and with several SDK containers they ask
which one. The user installs the SDK on a host without it, as the Developer Portal's
[development environment](https://developer.sima.ai/software/getting-started/dev-environment/)
page describes, and `sima-cli sdk setup --devkit <devkit-ip>` pairs it with the DevKit, as
[setup](references/setup.md) says. The build and the push run in that shell, and
`dk container` runs every DevKit command over SSH. Prefer `dk container`. When it is blocked,
because no paired SDK shell is at hand or the DevKit cannot reach the registry, the same work
runs on the DevKit itself with plain `docker`: the build, without a push or a registry, and the
run, as [operate](references/operate.md) says.

## Steps

1. **Check the registry, Docker, and the Core.** Read [setup](references/setup.md). In the SDK
   shell, `echo "$SIMA_CONTAINER_REGISTRY $SIMA_DEVKIT_CONTAINER_REGISTRY $DEVKIT_SYNC_DEVKIT_IP"`
   prints the address the SDK pushes to, the address the DevKit pulls from, and the DevKit's
   address. They have to name the DevKit as it is reachable now and the host as the DevKit
   reaches it: when either changed address since setup, move the shell for one session first,
   as setup says. `dk container list` shows whether Docker runs on the DevKit. On a DevKit without Docker, that command itself asks
   `Set up Docker on the DevKit now? [y/N]`, or without a terminal prints
   `Docker is not ready on the DevKit.` and names `dk container setup --yes`. Answer `N` and ask
   the user, because the install changes the board's packages and needs internet access there.
   Run `dk container setup --yes` only after they agreed.
   Read the DevKit's Core with `neat --json` on the DevKit: `components.core.tag` names its
   build. A C++ binary has to be built against that same build. For a binary built in this SDK,
   `/etc/sdk-release` in the SDK shell names its Core. For the pre-built binary of an installed
   Apps bundle, `deps/neat-core.json` in the bundle root names it under `spec`. A binary built
   against another build of the same `libsima_neat.so.<N>` loads and runs and can still abort,
   as setup explains. Done when the three addresses are current, Docker answers on the DevKit,
   the DevKit's Core is 0.6.0 or newer, and the binary's Core build is the DevKit's.

2. **Lay out the image.** Read [image](references/image.md). List the files the application
   reads at run time: the binary, or the Python entry point and the modules it imports, the
   config, the model archive, and the label files. Choose `WORKDIR` as the folder the config's
   relative paths start from, and copy each file to the path the config expects under it. If
   the entry point imports modules from a folder above itself, such as an Apps example's
   `support/python`, copy that folder at the same place relative to the entry point. The DevKit's
   pyneat virtual environment stays outside the image. Done when every path
   the config or the code reads resolves to a file in the image, or to a mount the run settings
   provide.
   A build with the local output that image describes lists the files before any push.

3. **Build and push.** Write the `Dockerfile` from the template in [image](references/image.md).
   Stage the files it copies in a folder of their own, because the build sends that whole folder
   to Docker, and in the SDK shell run
   `docker buildx build --platform linux/arm64 --tag "$SIMA_CONTAINER_REGISTRY/<image>:<tag>" --push .`
   from it. Done when the build log ends with
   `pushing manifest for <registry>/<image>:<tag>@sha256:<digest> done`. On the DevKit itself,
   `docker build --tag <image>:<tag> .` from the same folder builds the image without a push, as
   [operate](references/operate.md) says.

4. **Deploy and start.** Read [run](references/run.md) for every setting and its reason.
   `dk container deploy <image>:<tag> --detach --name <name> <settings>` pulls the image onto
   the DevKit and starts it. An application that runs until stopped
   gets `--detach --name <name>`. A one-shot run gets `--rm` and no `--detach`, and its output
   prints in the SDK shell. `dk container run` starts an image that is already on the DevKit
   without pulling it again. An image built on the DevKit starts there with `docker run`, the
   same settings, and its local name. Done when `dk container list` shows the container `Up` and
   `dk container logs <name>` shows Core's `[4/4] Graph ready` line and the application's first
   output line, or the one-shot run ended with its output and exit code 0. An application that
   quiets Core's build messages through `RouteOptions::verbose` shows its own first line only.

5. **Read the logs and stop.** Read [operate](references/operate.md).
   `dk container logs <name> --follow` follows the log. `dk container stop <name>` sends the
   container's stop signal, `SIGINT`, and the application shuts down as it does on Ctrl-C.
   `dk container remove <name>` deletes the stopped container. On the DevKit, `docker ps`,
   `docker logs -f <name>`, `docker stop <name>`, and `docker rm <name>` do the same for a user
   in group `docker`. Done when the log shows the application's own shutdown lines and
   `dk container list` shows the container `Exited (0)`, or no longer lists it.

Return the Dockerfile, the commands, and the output you observed.

## Rules

- Copy no Neat, GStreamer, or system library into the image, and install none in it. The
  container mounts the DevKit's, so it never runs a Neat other than the DevKit's.
- Run the container as the DevKit user, never as root, and pass each device with `--device`.
- Ask before `dk container setup`, before `sima-cli sdk setup`, and before installing or
  updating Neat on the DevKit, because each changes the user's machine: setup installs the SDK's
  own Core on the DevKit and recreates the SDK container. Stop every container before a Neat
  install or update on the DevKit.
- Build and deploy again after a config change, because the config is copied into the image.

## Related work

- Building or changing the application belongs to the `sima-application-builder` skill.
- Making it faster belongs to the `sima-application-optimizer` skill.
- The Insight viewer belongs to the `sima-use-neat-insight` skill when it is installed,
  otherwise to the [Insight documentation](https://developer.sima.ai/software/tools/insight/).
- `dk`, the SDK's container registry, and `sima-cli sdk setup` beyond this skill belong to the
  SDK [DevKit workspace guide](https://github.com/sima-neat/sdk/blob/main/docs/devkit-workspace.md)
  and the sima-cli [SDK setup guide](https://github.com/sima-neat/sima-cli/blob/main/docs/sima-cli/guides/sdk-setup.md).
