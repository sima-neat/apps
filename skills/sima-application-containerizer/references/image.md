# Image

The image holds the application. Unless the user names a base image, it starts `FROM scratch`,
runs no command, and only copies files, so `docker buildx build --platform linux/arm64` builds
it on any SDK host without emulation. Neat, GStreamer, Python, and the system libraries come
from the DevKit at run time, through the mounts in [run](run.md).

A base image the user names, such as `debian:bookworm-slim`, takes the same `ENV`, `WORKDIR`,
`COPY`, and `ENTRYPOINT` lines and the same run settings. The mounts put the DevKit's `/usr`,
`/bin`, and `/lib` over the base's, so the base contributes only what lies elsewhere, such as
`/etc`, `/var`, `/opt`, and `/home`, and a package it installs under `/usr` is hidden at run
time. The application still runs the DevKit's Neat. The base has to be ARM64, and the build
pulls it from its registry. A `RUN` line in the `Dockerfile` executes ARM64 code: an x86 host
runs it through emulation only, and the DevKit runs it natively, as [operate](operate.md) says.

**Contents**

- [Layout](#layout)
- [C++](#c)
- [Python](#python)
- [The model](#the-model)
- [Build and push](#build-and-push)

## Layout

- `WORKDIR` is the folder the config's relative paths start from. A path the application reads
  from the working directory, such as a label file, resolves against it. A path the application
  resolves from the config file's own folder, such as `model.path` in the Apps examples, needs
  the config at the same depth as in a native run.
- `ENV HOME=/tmp`: GStreamer writes its plugin cache under `HOME`, and `/tmp` is the
  container's writable tmpfs.
- `ENV PATH=/usr/bin:/bin` finds the DevKit's tools, which the run mounts.
- `ENTRYPOINT` runs the application with its config. Arguments after `--` in
  `dk container deploy` or `dk container run` are appended to it.
- The config is copied, so a config change needs a new build and deploy. To change it without a
  build, mount a config from the DevKit over the copied path with
  `--mount type=bind,src=<devkit-path>,dst=<image-path>,readonly`.

## C++

The template is for an Apps example and keeps the layout of the installed bundle: `WORKDIR /apps` mirrors the bundle
root, so `model.labels`, read from the working directory, resolves as in a native run, and the
config keeps its depth under `examples/`, so its `model.path` climbs to `/apps/models`.
`<example>` is the example's folder under `examples/`, such as
`object-detection/single-stream-object-detector`, and `<model>` the model's top folder under
`models/`, such as `yolo26m`, so the `COPY` takes every variant under it.

```dockerfile
# Or the base image the user names: the run's mounts hide its /usr, /bin, and /lib.
FROM scratch
# GStreamer keeps its plugin cache under HOME. /tmp is the container's writable tmpfs.
ENV PATH=/usr/bin:/bin HOME=/tmp
# The bundle root: the config's working-directory paths start here.
WORKDIR /apps
COPY examples/<example>/src/cpp/pre-built/<binary> examples/<example>/src/cpp/pre-built/<binary>
COPY examples/<example>/src/common/config.yaml examples/<example>/src/common/config.yaml
COPY support/labels/ support/labels/
COPY models/<model>/ models/<model>/
# stdbuf -oL makes stdout line-buffered, so each line reaches the log when it is printed.
# run.md explains why. The DevKit's coreutils provides stdbuf through the /usr mount.
ENTRYPOINT ["/usr/bin/stdbuf", "-oL", "/apps/examples/<example>/src/cpp/pre-built/<binary>", "--config", "/apps/examples/<example>/src/common/config.yaml"]
```

Check that the binary is ARM64 before the build: `file <binary>` prints `aarch64`. The binary
needs the Core library the DevKit provides, as [setup](setup.md) says.

An application with a layout of its own chooses `WORKDIR` as the folder its config's relative
paths start from and copies each file where the config expects it. A flat layout, with the
binary, the config, the labels, and the model under one folder, needs `model.path` and
`model.labels` in the copied config changed to match. The `docker/parallel-apps` example's
[Dockerfile](https://github.com/sima-neat/apps/blob/main/examples/docker/parallel-apps/src/common/Dockerfile)
and [`parallel-apps.sh`](https://github.com/sima-neat/apps/blob/main/examples/docker/parallel-apps/src/common/parallel-apps.sh)
build the bundle layout for several examples at once.

## Python

A Python application runs with the DevKit's Python and the DevKit's pyneat virtual
environment, both mounted at run time. The image holds the Python files, the shared modules
they import, the config, the labels, and the model. On the DevKit, `readlink -f ~/pyneat`
prints the virtual environment's real path, written `<venv>` below. The template keeps the Apps
bundle layout, as the C++ one does.

```dockerfile
# Or the base image the user names: the run's mounts hide its /usr, /bin, and /lib.
FROM scratch
# PYTHONUNBUFFERED=1 makes stdout unbuffered, so each line reaches the log when it is printed.
# run.md explains why.
ENV PATH=/usr/bin:/bin HOME=/tmp PYTHONUNBUFFERED=1
WORKDIR /apps
COPY examples/<example>/src/python/ examples/<example>/src/python/
COPY examples/<example>/src/common/config.yaml examples/<example>/src/common/config.yaml
# The shared modules, which the entry point finds in a folder above itself.
COPY support/python/ support/python/
COPY support/labels/ support/labels/
COPY models/<model>/ models/<model>/
ENTRYPOINT ["<venv>/bin/python3", "/apps/examples/<example>/src/python/main.py", "--config", "/apps/examples/<example>/src/common/config.yaml"]
```

- The entry point names the virtual environment's interpreter, so the run mounts `<venv>` at the
  same path, as [run](run.md) says. Its `python3` is a link to `/usr/bin/python3`, which the
  `/usr` mount provides, and the environment sees the DevKit's system packages, such as `numpy`,
  because the Neat install creates it with system site packages.
- The user installs the packages the application needs beyond `pyneat`, such as `opencv-python`
  or `pyyaml`, into the virtual environment on the DevKit before the first run, with
  `source ~/pyneat/bin/activate` and `pip install -r requirements.txt` there. On the DevKit,
  `<venv>/bin/python3 -c "import cv2, yaml"`, with every module the application and its
  shared modules import, shows whether they are installed already. The image installs nothing.
- An Apps example finds `support/python` in a folder above its entry point, so the image copies
  `support/python/` to the bundle root and keeps the example's path under it, as the template
  does. A `support/python` copied next to the entry point is not found.

## The model

The image holds the model archive, `*_mpk.tar.gz`, at the path the config names. Each container
unpacks it at startup into `SIMA_MPK_EXTRACT_ROOT` when that variable is set, otherwise into
the first writable of a mounted NVMe filesystem, `/data`, `TMPDIR` (`/tmp` when unset), and the
working directory, as Core's [environment variables](https://github.com/sima-neat/core/blob/main/docs/reference/environment-variables/index.md)
page says. A scratch container has only the `/tmp` tmpfs, so the unpacked model takes RAM in
every container, and more than the archive's size. The `SIMA_MPK_EXTRACT_ROOT` settings in
[run](run.md) move the unpacked model to a DevKit folder. To keep the image small, mount the
model folder from the DevKit read-only at the path the config names instead of copying it. Each
container still unpacks it.

## Build and push

```bash
docker buildx build --platform linux/arm64 \
  --tag "$SIMA_CONTAINER_REGISTRY/<image>:<tag>" --push .
```

Stage the files the `Dockerfile` copies in their own folder, using the layout the `COPY` lines
name. Run the build in the SDK shell from that folder. `COPY` paths resolve from the build
folder, and Docker sends the whole folder as context, so avoid running from a bundle root that
holds every model and example. `--push` sends the image to the SDK's registry, and the DevKit
pulls it from there. To check the paths of step 2 before a push, run the same build once with
`--output type=local,dest=<folder>` in place of `--push`, and read that folder: it holds the
image's files. To list the pushed tags from the SDK shell, query the registry's API:
`curl -s http://$SIMA_DEVKIT_CONTAINER_REGISTRY/v2/<image>/tags/list`.
In the SDK shell, `localhost` is the shell's own container, so the query uses the address the
DevKit pulls from, which the host answers on as well. On the DevKit, `SIMA_DEVKIT_CONTAINER_REGISTRY`
is unset, so substitute the `<devkit-registry>` address printed in the SDK shell:
`curl -s http://<devkit-registry>/v2/<image>/tags/list`. A push puts nothing on the DevKit:
`docker images` there, and `dk container images`, list an image once `dk container deploy` or
`docker pull` pulled it.
An image name holds lowercase letters, digits, and separators only. Without the SDK shell, the
same staged folder builds on the DevKit itself, as [operate](operate.md) says.
