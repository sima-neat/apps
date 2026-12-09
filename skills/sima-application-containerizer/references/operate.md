# Operate

## From the SDK shell

`dk container` runs each command on the DevKit over SSH. `dk` is a shell function of the SDK
shell, not a program, so `timeout`, `xargs`, `env`, and `sudo` cannot call it: a `dk` command
stands alone on its line.

| Command | Does |
|---|---|
| `dk container list` | `docker ps -a`: every container with its state and name |
| `dk container images` | The images pulled from the SDK's registry |
| `dk container pull <image>:<tag>` | Pulls the image and checks that it is ARM64, without starting it |
| `dk container logs <name> [--follow] [--tail <n>]` | `docker logs` of one container, with the options `docker logs` takes |
| `dk container stop <name>` | Sends the stop signal and waits up to 10 seconds, then kills the container |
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

A user that `dk container setup` added to the group logs out and in once before the first
`docker` command. On the DevKit the image name carries the registry address,
`<devkit-registry>/<image>:<tag>`, as `docker images` prints it.

## Version coupling

The container runs the DevKit's Core, and the binary was built against one Core. After a Neat
install or update on the DevKit, build the binary again in an SDK with the new Core and deploy
again. Stop every container before the install or update: the installer's EV74 firmware
activation refuses to run while another Neat process holds the accelerator. Core 0.6.0 or newer
is required in a container, as [setup](setup.md) says.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| Every application exits with `closed owned platform capability unavailable` | The DevKit's Core predates container support. Update Core on the DevKit and in the SDK to 0.6.0 or newer. |
| The application runs natively but cannot open the MLA in a container | A device is missing from `--device`, `--user` is not the DevKit user, or a `/dev` path was bind-mounted instead of passed with `--device`. When the settings are right, update the DevKit with `sima-cli update`. |
| The container exits at startup | Read `dk container logs <name>`. Configuration and model errors read as in a native run. A path that resolves outside the image after a config edit is the usual cause: check `WORKDIR` and the config's relative paths. |
| `error while loading shared libraries`, or `libsima_neat.so.<N>` cannot be opened | A mount is missing, `/usr`, `/lib`, or `/etc/ld.so.cache`, or the binary needs a `libsima_neat.so.<N>` the DevKit lacks: compare `readelf -d <binary> \| grep NEEDED` in the SDK shell with `ls /usr/lib/libsima_neat.so.*` on the DevKit, and install the matching Core on the DevKit or build the binary against the DevKit's. |
| `dk container logs <name>` shows Core's lines but none of the application's | Core redirects the application's stdout into a pipe at init, and the application does not flush. Run a C++ binary through `stdbuf -oL` and set `PYTHONUNBUFFERED=1` in a Python image, as the templates in [image](image.md) do. `--tty` does not help. |
| The log shows `External plugin loader failed`, `Fontconfig error`, or `WARN:kernel-driver implies arch` | Expected in every container, as [run](run.md) explains. The application runs. |
| `Container registry setup requires passwordless sudo on the DevKit` | The first deploy writes the DevKit's `insecure-registries` with `sudo -n`. Give the DevKit user passwordless sudo, which `sima-cli sdk setup` offers, or add `<devkit-registry>` to `/etc/docker/daemon.json` on the DevKit yourself and restart Docker there. |
| `Image <image> is for amd64, not ARM64` | The build ran without `--platform linux/arm64`. Build and push again. |
| `docker buildx build` reports a missing file | Run the build from the folder that holds the files, because `COPY` paths are relative to it. |
| `The local container registry is not configured for this SDK shell` | Run `sima-cli sdk setup --devkit <devkit-ip>` and open a new SDK shell. |
| The DevKit cannot pull the image | `SIMA_DEVKIT_CONTAINER_REGISTRY` names an address the DevKit cannot reach, for example after the host changed network. Move the shell's pairing for one session or rerun setup, as [setup](setup.md) says, then deploy again, which rewrites the DevKit's `insecure-registries`. |
| `permission denied while trying to connect to the Docker daemon socket` on the DevKit | The user is not in group `docker` yet. Run `dk container setup`, then log out and in. |
| The model load fails with `output_storage_unavailable`, or the container is killed for memory | The unpacked model fills the `/tmp` tmpfs, which takes RAM. Set `SIMA_MPK_EXTRACT_ROOT` to a writable folder mounted from the DevKit. |
| `resource.device_memory_exhausted` | Together the containers need fewer streams, a lower resolution, or less buffering. |
| `docker stop` takes 10 seconds and the log shows no shutdown line | The application does not handle the container's stop signal. Set `--stop-signal` to the signal it handles as a clean shutdown. |
| Two applications appear on one Insight channel | Their configs use the same Insight ports. |
| Insight in the SDK on macOS shows blank channels | Docker Desktop is not forwarding all of Insight's UDP ports. Run Insight on the DevKit and send to `127.0.0.1`. |
