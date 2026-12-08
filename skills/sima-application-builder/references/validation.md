# Validation

Choose the checks that establish the changed behavior in the available environment. A source
read, a build, an import, and a run on the DevKit each establish a different fact, so state
which ones you obtained.

## C++ build

A standalone C++ application links the installed package with CMake. The `SYSROOT` block lets
the same file build in the Palette SDK and natively on the DevKit:

```cmake
cmake_minimum_required(VERSION 3.16)
project(neat_app LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(DEFINED ENV{SYSROOT} AND NOT "$ENV{SYSROOT}" STREQUAL "")
  list(APPEND CMAKE_PREFIX_PATH
    "$ENV{SYSROOT}/usr"
    "$ENV{SYSROOT}/usr/lib"
    "$ENV{SYSROOT}/usr/lib/aarch64-linux-gnu"
  )
endif()

find_package(SimaNeat REQUIRED CONFIG)

add_executable(neat_app main.cpp)
target_link_libraries(neat_app PRIVATE SimaNeat::sima_neat)
```

Configure and build with no toolchain file:

```bash
printenv SYSROOT CXX   # Palette SDK: /opt/toolchain/aarch64/modalix, aarch64-linux-gnu-g++
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

In the Palette SDK, a login shell exports `SYSROOT`, `CC`, `CXX`, `CXXFLAGS`, `LDFLAGS`, and the
pkg-config sysroot settings, which select the ARM64 cross compiler and the Modalix sysroot.
CMake reads them only on the first configure of a `build` directory. When `printenv` prints
nothing, the shell is not a login shell: run `rm -rf build`, then run the commands through `bash
-lc '...'`. A `build` directory first configured without them keeps the host compiler and fails
to build. Do not pass a toolchain file from another project's source tree: the login shell
already sets up the cross-build. The build is correct when `file build/neat_app` reports ARM
aarch64, `SimaNeat_DIR` in `build/CMakeCache.txt` points under `$SYSROOT`, and the
`libsima_neat.so.<abi>` that `readelf -d build/neat_app | grep NEEDED` shows matches the
DevKit's installed library. Any architecture other than ARM aarch64 means the cross compiler was
not used: run `rm -rf build` and configure again from a login shell.

## Python import

A Python application imports the installed binding. On a DevKit, activate its virtual
environment first with `source ~/pyneat/bin/activate`. `pyneat.build_info()` reports the Core,
platform, and ABI versions.

An import alone does not check attribute names. A Python application is checked when every
options object it uses has been constructed and every field set on the DevKit without an
error. Check them with a short script that builds the options and graph objects, or with
`dir()` and `help()` on each object.

## Prerequisites

- Classic `Model` paths point at a compiled model archive, and GenAI paths at a deployed LLiMa
  model directory.
- The versions `neat` reports come from one installation, and the platform version matches
  the DevKit software. Reinstall Neat as a set rather than mixing packages.
- Image, video, audio, configuration, and output paths exist, or the application creates them.

## From the Palette SDK to the DevKit

An agent in the Palette SDK builds the application there and runs it on the DevKit over SSH.
These are the goals and the rules, in no fixed order.

- **Find the DevKit.** With DevKit Sync, follow Core's
  `docs/getting-started/dev-environment/devkit-sync.md`. `dk status` names the DevKit and the
  shared folder, which is `/workspace` by default. `dk` and the `DEVKIT_SYNC_DEVKIT_*`
  variables come from `~/.devkit-sync.rc`, which `.bashrc` loads only in an interactive shell.
  In a non-interactive shell, run `. ~/.devkit-sync.rc` first. The DevKit's SSH port can
  differ from 22, so the commands below pass `DEVKIT_SYNC_DEVKIT_PORT`. Without DevKit Sync,
  ask the customer once for the DevKit's user and address. Check the connection and the
  DevKit's versions:

  ```bash
  ssh -p "${DEVKIT_SYNC_DEVKIT_PORT:-22}" -o BatchMode=yes -o ConnectTimeout=8 <user>@<devkit> 'neat --json'
  ```

- **Agree on the folder.** The plan's Design names the folder on the DevKit that the
  application runs from. The customer confirms it with the plan. With DevKit Sync, Core's
  page says how files reach the DevKit, including its rsync fallback. Otherwise, create the
  folder first, because `scp` fails on a missing one. Then copy the application's files, its
  configuration, and its model, without `.neat-apps`. For C++, copy the binary built in the
  Palette SDK instead of the source. The DevKit has no `rsync`, so use `scp`:

  ```bash
  ssh -p "${DEVKIT_SYNC_DEVKIT_PORT:-22}" <user>@<devkit> 'mkdir -p <folder>/models'
  scp -P "${DEVKIT_SYNC_DEVKIT_PORT:-22}" -r <application files> <config> <user>@<devkit>:<folder>/
  scp -P "${DEVKIT_SYNC_DEVKIT_PORT:-22}" -r models/<model-id> <user>@<devkit>:<folder>/models/
  ```

- **Install nothing on the DevKit** unless the customer agrees, and record each install in the
  plan. A Python application runs with the DevKit's `~/pyneat`, which holds PyNeat, NumPy,
  and Python's standard library. The DevKit's `~/pyneat` has no PyYAML. Ask the customer to
  install the example's `requirements.txt` into it and record that in the plan, or write the
  configuration in JSON. Check any other module with
  `~/pyneat/bin/python -c 'import <module>'`.
- **Run it so that its process ID (PID) is known.** `<command>` is `python3 <entrypoint>`
  for Python, with `<entrypoint>` such as `src/python/main.py`. For C++, it is
  `./<entrypoint>`, the binary, and the command leaves out `. ~/pyneat/bin/activate &&`. For
  Insight output, the application sends to the host, as
  [Application output](application-output.md#insight) says. Bound a run that should end with
  `timeout`. Exit status 124 means that the time ran out.

  ```bash
  ssh -p "${DEVKIT_SYNC_DEVKIT_PORT:-22}" <user>@<devkit> 'cd <folder> && . ~/pyneat/bin/activate && timeout -k 10 -s TERM <seconds> <command>'
  ```

  To leave it running, start it in the background and keep its PID. The braces make `$!` the
  application's PID. Without them, `$!` names a subshell.

  ```bash
  ssh -p "${DEVKIT_SYNC_DEVKIT_PORT:-22}" <user>@<devkit> 'cd <folder> && . ~/pyneat/bin/activate && { nohup <command> > run.log 2>&1 & echo $! > run.pid; }'
  ```

- **Stop what you started by its PID,** never by name with `pkill -f`, which can stop another
  application. First check that the PID still belongs to the application. `SIGINT` stops only
  an application that installs its own handler, so send `SIGTERM`, which the application
  handles as [Choose the API shape](api-surface-map.md#choose-the-api-shape) says. Then wait
  about 10 s for it to exit:

  ```bash
  ssh -p "${DEVKIT_SYNC_DEVKIT_PORT:-22}" <user>@<devkit> 'cd <folder> && pid=$(cat run.pid) || exit 1
    ps -p "$pid" -o args= | grep -q <entrypoint> || { echo "not running as <entrypoint>: $pid"; exit 1; }
    kill -TERM "$pid"
    for i in 1 2 3 4 5 6 7 8 9 10; do kill -0 "$pid" 2>/dev/null || exit 0; sleep 1; done
    echo "still running: $pid"; exit 1'
  ```

  If it is still running, read `run.log` for the reason before you send `SIGKILL` to that PID.
  A stop command you hand to the customer carries the same PID check, never a bare
  `kill "$(cat run.pid)"`.

- **Clean up when the work ends.** Stop every process you started on the DevKit, and remove
  files you copied there only for a test. Tell the customer the application's folder, how to
  start it, and the stop command above.

## Run on the DevKit

Run the application on the Modalix DevKit and inspect useful output against its contract:
saved detections, metadata received in Insight, or a generated answer. A process that starts or
a request that returns is not evidence of correct output.
For Insight output, correct output means that `MetadataSender.stats()` shows `datagrams_sent`
rising on every channel and the Insight page shows video and boxes on every stream. Return the
commands, the observed results, and each check that could not run, with its missing
prerequisite.

Choose failure cases from the changed behavior and the inputs the application exposes: missing
model or input paths, timeouts and empty output, and user-supplied GenAI requests. When
lifecycle behavior changes, exercise stop, cleanup, and restart. When a local window changes,
check viewing and closing it on the DevKit.

For a graph failure, read the structured diagnostics in this order: `error_code`, `repro_note`,
the first terminal entry in `bus`, then `repro_gst_launch` to replay the pipeline. In C++ they
are fields of `NeatError::report()`. A Python `pyneat.NeatError` carries only `error_code`,
`repro_note`, `pipeline_string`, and `report_json`, so read `bus` and `repro_gst_launch` from
`json.loads(error.report_json)`.
