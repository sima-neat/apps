# Run

`dk container deploy` pulls the image onto the DevKit, checks that it is ARM64, and runs it with
the Docker options that follow the image name. `dk container run` skips the pull for an image
that is already on the DevKit. Everything after `--` goes to the application. `dk` replaces the
SDK registry address in the image name with the DevKit's, so the short name `<image>:<tag>` is
enough.

## The command

```bash
dk container deploy <image>:<tag> --detach --name <name> \
  --user <uid>:<gid> --network host --tmpfs /tmp:mode=1777 --stop-signal SIGINT \
  --mount type=bind,src=/usr,dst=/usr,readonly \
  --mount type=bind,src=/bin,dst=/bin,readonly \
  --mount type=bind,src=/lib,dst=/lib,readonly \
  --mount type=bind,src=/etc/ld.so.cache,dst=/etc/ld.so.cache,readonly \
  --mount type=bind,src=/etc/alternatives,dst=/etc/alternatives,readonly \
  --device /dev/mla --device /dev/cvu \
  --device /dev/dma_heap/linux,cma --device /dev/dma_heap/simaai,dms \
  --device /dev/allegroDecodeIP --device /dev/allegroIP
```

A Python application adds `--mount type=bind,src=<venv>,dst=<venv>,readonly`. `<uid>:<gid>` are
the DevKit user's IDs, which `id -u` and `id -g` print on the DevKit. The mounts and devices are
the ones the Apps `docker/parallel-apps` example runs its examples with, for RTSP input, the
hardware decoder, the MLA, and Insight output over UDP. `ls /dev/dma_heap` on the DevKit lists
more heaps than the two the command passes, and those two are enough: the MLA, the decoder, and
Insight output ran with no other. Start without `SIMA_MPK_EXTRACT_ROOT`: Core prints
`package storage: tmpfs` when the unpacked model fits the `/tmp` tmpfs. If the model does not
fit, the load fails with `output_storage_unavailable`. Then add
`--env SIMA_MPK_EXTRACT_ROOT=<devkit-folder> --mount type=bind,src=<devkit-folder>,dst=<devkit-folder>`,
without `readonly`, for a folder the DevKit user can write, such as one under the DevKit's NVMe
filesystem. Core then prints `package storage: NVMe`.

On the DevKit, check `docker info --format '{{json .SecurityOptions}}'`. When it lists
`name=rootless`, keep `--user` and add both options below. With host networking, rootless Docker
can omit the CPU and platform information under `/sys` and discard mounts below it. Mount
`/sys` itself read-only. The DevKit user's primary group maps to group 0 inside the container,
so add that group to open the devices it owns.

```bash
--mount type=bind,src=/sys,dst=/sys,readonly --group-add 0
```

## Each setting and its reason

| Setting | Reason |
|---|---|
| `--mount type=bind,src=P,dst=P,readonly` for `/usr`, `/bin`, `/lib`, `/etc/ld.so.cache`, and `/etc/alternatives` | The container runs the DevKit's own Neat, MLA runtime, GStreamer, Python, and system libraries, so the image holds none of them and the application runs the same Neat as a native run. `/bin` and `/lib` are the DevKit's links into `/usr`. `/etc/ld.so.cache` is the dynamic linker's library index. `/etc/alternatives` holds the links that some tools under `/usr/bin` point at. Read-only, so a container cannot change the DevKit's system. |
| `--device` for `/dev/mla`, `/dev/cvu`, `/dev/dma_heap/linux,cma`, `/dev/dma_heap/simaai,dms`, `/dev/allegroDecodeIP`, and `/dev/allegroIP` | The accelerator, the computer vision unit, their DMA memory heaps, and the video decoder and encoder. `--device` adds the node to the container and allows opening it in the container's device cgroup. A bind mount of a `/dev` path makes the node visible, but the cgroup still denies the open. |
| `--user <uid>:<gid>` | Runs the application as a non-root user. With rootless Docker, the IDs map to different host IDs, so check write permissions on any writable mount. |
| `--network host` | RTSP sources and Insight are reached through the DevKit's own interfaces, so no port is mapped, and older DevKit kernels have no NAT for Docker's bridge network. |
| `--tmpfs /tmp:mode=1777` | A scratch image has no writable folder. Neat unpacks the model archive under `/tmp`, and GStreamer writes its cache under `HOME=/tmp`. Mode 1777 lets the non-root user write there. |
| `--stop-signal SIGINT` | `docker stop` sends the container's stop signal, `SIGTERM` by default, and kills the container 10 seconds later. The application is PID 1 in the container, where a signal it has no handler for is ignored. An application that stops cleanly on Ctrl-C handles `SIGINT`, so `SIGINT` is the stop signal. |
| `--mount type=bind,src=<venv>,dst=<venv>,readonly`, Python only | `pyneat` and the packages the application installed live in the DevKit's virtual environment, not under `/usr`. The mount uses the real path that `readlink -f ~/pyneat` prints, because the link in the home folder does not exist in the container and the environment's scripts hold the real path. |
| `--env SIMA_MPK_EXTRACT_ROOT=<devkit-folder>` with a writable mount of that folder | Core unpacks the model archive there instead of into the `/tmp` tmpfs, which takes RAM. The DevKit user has to be able to write the folder, because the load fails when this root is set and not writable. Core removes its unpacked copy when the application exits. |
| `--detach --name <name>` | A long-running application runs in the background under a name that `logs`, `stop`, and `remove` take. |
| `--rm` | A one-shot run removes its container when it exits. Without `--detach`, its output prints in the SDK shell. |

## The log

`docker logs` holds what the application and Core print. Core redirects the application's
stdout and stderr into a pipe at init and forwards them. A C++ program chooses stdout's
buffering at its first write, which comes after that redirect, so a line printed without a flush
waits in the buffer until exit, and a terminal (`--tty`) changes nothing for it. Python chooses
at interpreter start, so it block-buffers whenever the container has no terminal, as a detached
one does. The C++ entry point in [image](image.md) runs the binary through `stdbuf -oL`, and the
Python image sets `PYTHONUNBUFFERED=1`, so each line appears when it is printed. The
application's stdout and Core's stderr are two streams. `dk container logs <name>` and
`ssh <devkit> docker logs <name>` carry them apart, so the merged output lists every stdout line
first, and the application's first line stands above Core's `[1/4]`. `--follow` keeps the order
of time, and so does `docker logs <name> 2>&1` run on the DevKit itself.
Four log lines are expected in every container and harmless:

- `External plugin loader failed`: GStreamer skips its plugin scanner helper inside the container.
- `Fontconfig error: Cannot load default config file`: the image has no font configuration.
- `WARN:kernel-driver implies arch: Modalix`: native runs print this too.
- Core `[WARN]` advisories, such as the model preprocess planner's: these read the same as in a
  native run.

## Several containers

All containers share one MLA and one pool of device memory. The MLA runs one model at a time,
so each application's frame rate depends on the combined model time of every running container.
`resource.device_memory_exhausted` means that together the containers need fewer streams, a lower
resolution, or less buffering. Start containers one at a time, and read each one's first log
lines before you start the next.

## Insight output

An application that sends video and metadata to Insight sends UDP to the host and ports its
config names, over the DevKit's network because of `--network host`. An application reaches
Insight on the DevKit itself at `127.0.0.1`. When Insight runs in the SDK on macOS, Docker Desktop can fail to
forward some of its UDP ports and channels stay blank, so run Insight on the DevKit. A native
run with the same Insight host and ports shows whether the channels fill before a container is
involved.
