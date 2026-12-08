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

## From the Palette SDK to the DevKit

An agent in the Palette SDK builds the application there and runs it on the DevKit over SSH.

1. **Find the DevKit.** In a Palette SDK paired with DevKit Sync, `~/.devkit-sync.rc` sets
   `DEVKIT_SYNC_DEVKIT_USER` and `DEVKIT_SYNC_DEVKIT_IP`, and `dk status` shows the pairing.
   Otherwise, ask the customer once for the DevKit's user and address. Check the connection
   and the DevKit's versions:

   ```bash
   ssh -o BatchMode=yes -o ConnectTimeout=8 <user>@<devkit> 'neat --json'
   ```

2. **Agree on a folder.** The plan's Found names the folder on the DevKit that the
   application runs from, so the customer confirms it with the plan. With DevKit Sync over
   NFS, `/workspace` is the same folder on both sides and nothing needs copying. Otherwise,
   copy the application's own files, without `.neat-apps`. The DevKit has no `rsync`, so use
   `scp`:

   ```bash
   scp -r src config.json <user>@<devkit>:<folder>/
   ```

3. **Install nothing on the DevKit** unless the customer agrees, and record each install in the
   plan. A Python application runs with the DevKit's `~/pyneat`, which holds PyNeat, NumPy,
   and Python's standard library. On Neat Core 0.6.2 it has no PyYAML, so write the
   configuration in JSON. Check any other module with
   `~/pyneat/bin/python -c 'import <module>'`.
4. **Run it.** A C++ application runs the binary built in the Palette SDK. A Python
   application runs in `~/pyneat`. For Insight output, the application sends to the host, as
   [Application output](application-output.md#insight) says.

   ```bash
   ssh <user>@<devkit> 'cd <folder> && . ~/pyneat/bin/activate && python3 src/main.py'
   ```

   To leave it running, start it in the background and keep its process ID (PID). The braces
   make `$!` the application's PID. Without them, `$!` names a subshell.

   ```bash
   ssh <user>@<devkit> 'cd <folder> && . ~/pyneat/bin/activate && { nohup python3 src/main.py > run.log 2>&1 & echo $! > run.pid; }'
   ```

5. **Stop what you started by its PID,** never by name with `pkill -f`, which can stop another
   application. A process started in the background from a noninteractive shell, as over SSH,
   starts with `SIGINT` ignored. Send `SIGTERM`, which the application handles as
   [Choose the API shape](api-surface-map.md#choose-the-api-shape) says. Then check that
   `ps -p <pid>` no longer lists it.

   ```bash
   ssh <user>@<devkit> 'kill -TERM "$(cat <folder>/run.pid)"'
   ```

6. **Clean up when the work ends.** Stop every process you started on the DevKit, and remove
   files you copied there only for a test. Tell the customer the application's folder and how
   to start and stop it.

## Prerequisites

- Classic `Model` paths point at a compiled model archive, and GenAI paths at a deployed LLiMa
  model directory.
- The versions `neat` reports come from one installation, and the platform version matches
  the DevKit software. Reinstall Neat as a set rather than mixing packages.
- Image, video, audio, configuration, and output paths exist, or the application creates them.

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
