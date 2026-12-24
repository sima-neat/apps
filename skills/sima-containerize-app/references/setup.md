# Setup

## The SDK's container registry

`sima-cli sdk setup --devkit <devkit-ip>` pairs the Palette SDK with the DevKit. On an SDK 3.0 or
newer it also offers to create the `sima-sdk-registry` container on the host: a small registry
that keeps its images when the SDK container is replaced. A declined or skipped registry is why
`dk container` later reports `The local container registry is not configured for this SDK shell`.
The registry starts on port 5050. If that port is in use, setup takes the next free port and
prints the address it chose. Setup exports two addresses in every SDK shell:

| Variable | Holds | Used by |
|---|---|---|
| `SIMA_CONTAINER_REGISTRY` | The address the SDK pushes to, such as `localhost:5050` | `docker buildx build --push` in the SDK shell |
| `SIMA_DEVKIT_CONTAINER_REGISTRY` | The address the DevKit pulls from: the host's address on the network path to the DevKit, with the same port | `dk container deploy` and `dk container pull`, which replace the SDK address in an image name with this one |

- `--container-registry-port <port>` chooses the port. The registry keeps its stored images
  when the port changes.
- `--no-container-registry` skips the registry. It does not stop or remove an existing one.
- The registry uses plain HTTP and is reachable only on the host's loopback and on the
  DevKit-facing network path. The first `dk container deploy` or `dk container pull` puts the
  DevKit address into `insecure-registries` in the DevKit's `/etc/docker/daemon.json` with
  `sudo -n`, so the DevKit user needs passwordless sudo. It replaces the address an earlier
  deploy wrote and keeps other entries, and it restarts Docker there when the setting changed,
  which stops every container that runs. Deploy once before other containers start. Every
  deploy prints `The DevKit can now download images from <host>:<port>.`, and one that finds
  the entry in place restarts nothing.
- If `dk container` reports that the registry is not configured, or the host's address changed
  since setup, rerun `sima-cli sdk setup --devkit <devkit-ip>` and open a new SDK shell. When
  the registry already answers on the host's new address, move the SDK shell for one session
  instead: `export DEVKIT_SYNC_DEVKIT_IP=<devkit-ip> SIMA_DEVKIT_CONTAINER_REGISTRY=<host-ip>:<port>`,
  and `ssh-keyscan -H <devkit-ip> >> ~/.ssh/known_hosts` so that `dk` accepts the DevKit's key
  at the new address.
  Each new shell needs the exports again, and so does each command an agent runs in a shell of
  its own. There, export after `source ~/.devkit-sync.rc`, because that file sets both
  variables back to the addresses of the last pairing.
- Ask the user before you rerun setup, because it changes their SDK and their DevKit: it removes
  and recreates the SDK container, and it installs the SDK's own Core on the DevKit. A DevKit
  that ran a newer or pinned Core loses it, and a binary built against that Core then fails with
  `libsima_neat.so.<N>: cannot open shared object file`. The pairing script skips that install
  when `DEVKIT_NEAT_SYNC=OFF` is set, which the DevKit workspace guide below documents, but
  `sima-cli sdk setup` passes only the DevKit password into the SDK container, so a setup rerun
  installs the SDK's Core regardless. After setup, read `neat --json` on the DevKit, and install
  the Core the application needs before you deploy.

The sima-cli [SDK setup guide](https://github.com/sima-neat/sima-cli/blob/main/docs/sima-cli/guides/sdk-setup.md)
describes the registry and its network rules on macOS.

## Docker on the DevKit

`sima-cli sdk setup` does not touch Docker on the DevKit. On a DevKit without Docker, the first
`dk container` command, `dk container list` included, asks
`Set up Docker on the DevKit now? [y/N]`. Without a terminal it prints
`Docker is not ready on the DevKit.` and `Run 'dk container setup --yes' to approve Modalix Docker setup.`
and exits. Answer `N` and ask the user first. `dk container setup --yes` runs the install for a
user who agreed. The install puts Docker CE from Docker's Debian repository on the board, stores
Docker and containerd data under `/data`, enables the services, adds the DevKit user to group
`docker`, and configures the registry above. It needs internet access on the DevKit and
passwordless `sudo` for the DevKit user, which `sima-cli sdk setup` configures. After the
install, a user who wants plain `docker` on the DevKit logs out and in once, so the new group
applies.

Without the SDK, the same installer runs on the DevKit:

```bash
curl --fail --location --output install-devkit-docker.sh \
  https://raw.githubusercontent.com/sima-neat/sdk/main/scripts/install-devkit-docker.sh
bash install-devkit-docker.sh install
```

It prompts for the sudo password when it needs it, and a second run resumes an interrupted
install. The SDK [DevKit workspace guide](https://github.com/sima-neat/sdk/blob/main/docs/devkit-workspace.md)
describes both paths.

## The Core

The container runs the DevKit's Core through the read-only mounts in [run](run.md), so three
things have to agree:

- The DevKit's Core is 0.6.0 or newer. An older Core identifies the board from
  `/proc/device-tree`, which Docker hides, and every application exits with
  `closed owned platform capability unavailable`.
- A C++ binary is built against that same Core build. On the DevKit, `neat --json` names the
  installed Core under `components.core`, and `tag` names its build. In the SDK shell,
  `/etc/sdk-release` names the Core the sysroot holds, which is the Core of a binary built in
  this SDK. An installed Apps bundle names the Core its pre-built binaries were built against in
  `deps/neat-core.json`, under `spec`. Compare the Core build, not just the library SONAME from
  `readelf -d <binary> | grep NEEDED`. A binary built against a different build of the same
  `libsima_neat.so.<N>` loads and runs, then can abort at stop with `double free or corruption`
  and no shutdown line, both natively and in a container. A binary that needs a
  `libsima_neat.so.<N>` missing from the DevKit's `/usr/lib` fails to load.
  When the builds differ, build the binary against the DevKit's Core or install that Core on
  the DevKit before you containerize. Running the application natively once and stopping it
  shows a mismatch before any image is built.
- A Python application needs no build. Its `pyneat` lives in the DevKit's virtual environment,
  which the Neat install on the DevKit keeps at the DevKit's Core, and the container mounts
  that environment.

Run `neat --json` on the DevKit through `dk shell` or SSH. In the SDK shell it reports the SDK's
own Core.
