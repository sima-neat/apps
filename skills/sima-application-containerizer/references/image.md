# Image

The image holds the application and nothing else. It starts `FROM scratch`, runs no command,
and only copies files, so `docker buildx build --platform linux/arm64` builds it on any SDK host
without emulation. Neat, GStreamer, Python, and the system libraries come from the DevKit at run
time, through the mounts in [run](run.md).

## Layout

- `WORKDIR` is the folder the config's relative paths start from. A path the application reads
  from the working directory, such as a label file, resolves against it. A path the application
  resolves from the config file's own folder, such as `model.path` in the Apps examples, needs
  the config at the same depth as in a native run.
- `ENV HOME=/tmp`: GStreamer writes its plugin cache under `HOME`, and `/tmp` is the
  container's writable tmpfs.
- `ENV PATH=/usr/bin:/bin`: the DevKit's tools, mounted at run time.
- `ENTRYPOINT` runs the application with its config. Arguments after `--` in
  `dk container deploy` or `dk container run` are appended to it.
- The config is copied, so a config change needs a new build and deploy. To change it without a
  build, mount a config from the DevKit over the copied path with
  `--mount type=bind,src=<devkit-path>,dst=<image-path>,readonly`.

## C++

```dockerfile
FROM scratch
# GStreamer keeps its plugin cache under HOME. /tmp is the container's writable tmpfs.
ENV PATH=/usr/bin:/bin HOME=/tmp
# The config's relative paths start here.
WORKDIR /app
COPY <binary> /app/<binary-name>
COPY <config> /app/config.yaml
COPY <labels-folder>/ /app/labels/
COPY <model-folder>/ /app/models/
ENTRYPOINT ["/app/<binary-name>", "--config", "/app/config.yaml"]
```

Check that the binary is ARM64 before the build: `file <binary>` prints `aarch64`. The binary
comes from an SDK whose Core matches the DevKit's, as [setup](setup.md) says.

An Apps example keeps the layout of the installed bundle, so its config's relative paths resolve
as they do in a native run. The `docker/parallel-apps` example's
[Dockerfile](https://github.com/sima-neat/apps/blob/main/examples/docker/parallel-apps/src/common/Dockerfile)
and [`parallel-apps.sh`](https://github.com/sima-neat/apps/blob/main/examples/docker/parallel-apps/src/common/parallel-apps.sh)
show it: `WORKDIR /apps` mirrors the bundle root, the binary goes to `/app`,
`examples/<example>/src/common/`, `support/labels/`, and the model folder keep their bundle
paths, and the config is copied to a fixed path at an example config's depth, so its
`model.path` reaches `/apps/models`.

## Python

A Python application runs with the DevKit's Python and the DevKit's pyneat virtual
environment, both mounted at run time. The image holds the Python files, the shared modules
they import, the config, the labels, and the model. On the DevKit, `readlink -f ~/pyneat`
prints the virtual environment's real path, written `<venv>` below.

```dockerfile
FROM scratch
ENV PATH=/usr/bin:/bin HOME=/tmp
WORKDIR /app
COPY src/ /app/src/
COPY <shared-modules>/ /app/<shared-modules>/
COPY <config> /app/config.yaml
COPY <labels-folder>/ /app/labels/
COPY <model-folder>/ /app/models/
ENTRYPOINT ["<venv>/bin/python3", "/app/src/main.py", "--config", "/app/config.yaml"]
```

- The entry point names the virtual environment's interpreter, so the run mounts `<venv>` at the
  same path, as [run](run.md) says. Its `python3` is a link to `/usr/bin/python3`, which the
  `/usr` mount provides, and the environment sees the DevKit's system packages, such as `numpy`.
- Packages the application needs beyond `pyneat`, such as `opencv-python` or `pyyaml`, are
  installed into the virtual environment on the DevKit before the first run, with
  `source ~/pyneat/bin/activate` and `pip install -r requirements.txt` there. The image
  installs nothing.
- An Apps example finds `support/python` in a folder above its entry point, so the image copies
  `support/python/` and keeps the example's path under the bundle root, as in the C++ layout
  above.

## The model

The model archive, `*_mpk.tar.gz`, is copied to the path the config names. Each container
unpacks it at startup into `SIMA_MPK_EXTRACT_ROOT` when that variable is set, and the load
fails when that folder is not writable. Otherwise it unpacks into the first writable of a
mounted NVMe filesystem, `/data`, `TMPDIR` (`/tmp` when unset), and the working directory, as
Core's [environment variables](https://github.com/sima-neat/core/blob/main/docs/reference/environment-variables/index.md)
page says. A scratch container has only the `/tmp` tmpfs, so the unpacked model takes RAM in
every container, and more than the archive's size. To keep the image small, or to share one copy
between containers, mount the model folder from the DevKit read-only at the path the config
names instead of copying it.

## Build and push

```bash
docker buildx build --platform linux/arm64 \
  --tag "$SIMA_CONTAINER_REGISTRY/<image>:<tag>" --push .
```

Run it in the SDK shell from the folder that holds the files, because `COPY` paths are
relative to that folder. `--push` sends the image to the SDK's registry, and the DevKit pulls it
from there. `curl -s "http://$SIMA_CONTAINER_REGISTRY/v2/<image>/tags/list"` lists the pushed
tags. An image name holds lowercase letters, digits, and separators only.
