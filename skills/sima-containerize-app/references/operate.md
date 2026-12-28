# Operate

Deploy the image to the DevKit, run the container, and read its logs, from the SDK shell or on
the DevKit itself.

**Contents**

- [From the SDK shell](#from-the-sdk-shell)
- [On the DevKit](#on-the-devkit)
- [Build and run on the DevKit](#build-and-run-on-the-devkit)
- [Build in the SDK shell, load on the DevKit](#build-in-the-sdk-shell-load-on-the-devkit)
- [Version coupling](#version-coupling)
- [Troubleshooting](#troubleshooting)

## From the SDK shell

`dk container` runs each command on the DevKit over SSH. `dk` is a shell function of the SDK
shell, not a program, so `timeout`, `xargs`, `env`, and `sudo` cannot call it. In an agent's
shell, `source ~/.devkit-sync.rc &&` comes before each `dk` command. To read a log for a fixed
time, run `timeout 30 docker logs -f <name>` on the DevKit.

| Command | Does |
|---|---|
| `dk container list` | `docker ps -a`: every container with its state and name |
| `dk container images` | The images pulled from the SDK's registry |
| `dk container pull <image>:<tag>` | Pulls the image and checks that it is ARM64, without starting it |
| `dk container logs <name> [--follow] [--tail <n>]` | `docker logs` of one container, with the options `docker logs` takes |
| `dk container stop <name>` | `docker stop`: sends the stop signal that [run](run.md) explains |
| `dk container remove <name> [--force]` | `docker rm`, after the container stopped, or at once with `--force` |

`dk container help` prints the summary. `dk shell` opens a shell on the DevKit.

## On the DevKit

For a user in group `docker`, plain `docker` does the same:

```bash
docker ps -a
docker logs -f <name>
docker stop <name>
docker rm <name>
docker images
```

On the DevKit the image name carries the registry address, `<devkit-registry>/<image>:<tag>`,
as `docker images` prints it, and `docker rmi <devkit-registry>/<image>:<tag>` removes the
pulled image. `docker images` lists what the DevKit pulled or built, not what the registry
holds: a pushed tag appears there after its first deploy or pull. The SDK's registry does not
delete tags: a push with the same tag replaces the image behind it.

## Build and run on the DevKit

Prefer `dk container`. When no paired SDK shell is at hand, or the DevKit cannot reach the
registry, the DevKit builds and runs the image itself. Copy the staged folder of
[image](image.md), `Dockerfile` included, to the DevKit, and there:

```bash
docker build --tag <image>:<tag> .
docker run --detach --name <name> <settings> <image>:<tag>
```

The DevKit is ARM64, so the build needs no `buildx`, no `--platform`, no push, and no registry,
and a `RUN` line in the `Dockerfile` runs natively. A base image the user names is pulled by
the DevKit from its registry, which the DevKit needs access to. `<settings>` are the ones
[run](run.md) gives, placed before the image name. `docker images` lists the image under its
local name, `<image>:<tag>`, and the container is stopped and removed as above.

## Build in the SDK shell, load on the DevKit

When the SDK shell is at hand but the DevKit cannot reach the registry, or the image is for a
DevKit that is not paired, build the image into the host's Docker with `--load` instead of
`--push`, and write it to a file with `docker save`:

```bash
docker buildx build --platform linux/arm64 --tag <image>:<tag> --load .
docker save --output <image>.tar <image>:<tag>
```

Do not write the file with `--output type=docker,dest=<image>.tar`: with Docker's default
builder and image store, that build stops with
`Docker exporter is not supported for the docker driver`.

Copy the file to the DevKit, and there:

```bash
docker load --input <image>.tar
docker run --detach --name <name> <settings> <image>:<tag>
```

`docker load` prints `Loaded image: <image>:<tag>`, the name `docker run` takes, and `docker
images` lists it. The file holds the whole image, so a large model copied into the image makes
a large file: mount the model folder instead, as [image](image.md) says. `<settings>` are the ones
[run](run.md) gives.

## Version coupling

The container runs the DevKit's Core, and the binary was built against one Core. After a Neat
install or update on the DevKit, build the binary again in an SDK with the new Core and deploy
again. Stop every container before the install or update: the installer's DSP (EV74) firmware
activation refuses to run while another Neat process holds the accelerator.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| Every application exits with `closed owned platform capability unavailable` | The DevKit's Core predates container support, as [setup](setup.md) explains. Update Core on the DevKit and in the SDK. |
| The application runs natively but cannot open the MLA in a container | A device is missing from `--device`, `--user` is not the DevKit user, or a `/dev` path was bind-mounted instead of passed with `--device`. |
| The container exits at startup | Read `dk container logs <name>`. Configuration and model errors read as in a native run. A path that resolves outside the image after a config edit is the usual cause: check `WORKDIR` and the config's relative paths. |
| `error while loading shared libraries`, or `libsima_neat.so.<N>` cannot be opened | A mount is missing, `/usr`, `/lib`, or `/etc/ld.so.cache`, or the binary needs a `libsima_neat.so.<N>` the DevKit lacks: compare `readelf -d <binary> \| grep NEEDED` in the SDK shell with `ls /usr/lib/libsima_neat.so.*` on the DevKit, and install the matching Core on the DevKit or build the binary against the DevKit's. |
| `dk container logs <name>` shows Core's lines but none of the application's | The application's stdout waits in a buffer behind Core's redirect, as [run](run.md) explains. Use the `stdbuf -oL` and `PYTHONUNBUFFERED=1` entry points of the templates in [image](image.md). `--tty` does not help. |
| The log shows `External plugin loader failed`, `Fontconfig error`, `WARN:kernel-driver implies arch`, or a Core `[WARN]` advisory | Expected in a container, as [run](run.md) explains. The application runs. |
| `Container registry setup requires passwordless sudo on the DevKit` | The first deploy writes the DevKit's `insecure-registries` with `sudo -n`, as [setup](setup.md) explains. Give the DevKit user passwordless sudo, which `sima-cli sdk setup` offers, or add `<devkit-registry>` to `/etc/docker/daemon.json` on the DevKit yourself and restart Docker there. |
| `Image <image> is for amd64, not ARM64` | The build ran without `--platform linux/arm64`. Build and push again. |
| `docker buildx build` reports a missing file | Run the build from the folder that holds the files, because `COPY` paths are relative to it. |
| `The local container registry is not configured for this SDK shell` | Ask the user before rerunning `sima-cli sdk setup --devkit <devkit-ip>`, because setup recreates the SDK container and installs the SDK's Core on the DevKit, as [setup](setup.md) explains. Then open a new SDK shell, or build and run on the DevKit, as above. |
| The DevKit cannot pull the image | `SIMA_DEVKIT_CONTAINER_REGISTRY` names an address the DevKit cannot reach, for example after the host changed network. Move the shell's pairing for one session or rerun setup, as [setup](setup.md) says, then deploy again, which rewrites the DevKit's `insecure-registries`. Or build and run on the DevKit, as above. |
| `permission denied while trying to connect to the Docker daemon socket` on the DevKit | The shell does not hold group `docker` yet. If Docker was just installed, log out and back in so the new group applies. Otherwise ask the user before running Docker setup, as [setup](setup.md) explains, then log out and back in. |
| The model load fails with `output_storage_unavailable`, or the container is killed for memory | The unpacked model fills the `/tmp` tmpfs, which takes RAM. Add the `SIMA_MPK_EXTRACT_ROOT` settings that [run](run.md) gives. |
| `resource.device_memory_exhausted` | The running containers together exceed the shared device memory, as [run](run.md) explains. |
| `docker stop` takes 10 seconds and the log shows no shutdown line | The application does not handle the container's stop signal. Set `--stop-signal` to the signal it handles as a clean shutdown. |
| The container stops within seconds with `free(): invalid pointer` or `double free or corruption`, no shutdown line, and `Exited (133)` or `(134)` | The binary was built against another build of Core than the DevKit runs, as [setup](setup.md) explains. A native run of the same binary aborts the same way. Build it against the DevKit's Core, or install that Core on the DevKit. |
| Two applications appear on one Insight channel | Their configs use the same Insight ports. |
| Insight in the SDK on macOS shows blank channels | Docker Desktop drops some of Insight's UDP ports, as [run](run.md) explains. Run Insight on the DevKit and send to `127.0.0.1`. |
