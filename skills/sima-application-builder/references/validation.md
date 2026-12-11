# Validation

Choose the checks that establish the changed behavior in the available environment. A source
read, a build, an import, and a run on the DevKit each establish a different fact, so state
which ones you obtained.

## C++ build

A standalone C++ application links the installed package with CMake. It builds natively on the
DevKit with the CMake file below, so it does not need the Palette SDK. To check that the DevKit
can build it, run these on the DevKit:

```bash
dpkg-query -W -f='${Status} ${Version}\n' sima-neat-dev   # install ok installed
cmake --version                                           # 3.16 or newer
g++ --version
```

The `sima-neat-dev` package installs the `SimaNeat` CMake package. If one is missing, ask the
customer before you install it, otherwise build in the Palette SDK.

The `SYSROOT` block lets the same file build in the Palette SDK and natively on the DevKit:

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
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

On the DevKit, the same commands use the native `g++` and `/usr`: `SYSROOT` is empty, and
`SimaNeat_DIR` is under `/usr/lib`.

For the cross-build in the Palette SDK, run `printenv SYSROOT CXX` first. It prints
`/opt/toolchain/aarch64/modalix` and `aarch64-linux-gnu-g++`. A login shell exports `SYSROOT`, `CC`,
`CXX`, `CXXFLAGS`, `LDFLAGS`, and the pkg-config sysroot settings, which select the ARM64 cross
compiler and the Modalix sysroot. CMake reads them only on the first configure of a `build`
directory. When `printenv` prints nothing, the shell is not a login shell: run `rm -rf build`, then
run the commands through `bash -lc '...'`. A `build` directory first configured without them keeps
the host compiler and fails to build. Do not pass a toolchain file from another project's source
tree: the login shell already sets up the cross-build. The build is correct when `file
build/neat_app` reports ARM aarch64, `SimaNeat_DIR` in `build/CMakeCache.txt` points under
`$SYSROOT`, and the `libsima_neat.so.<abi>` that `readelf -d build/neat_app | grep NEEDED` shows
matches the DevKit's installed library. Any architecture other than ARM aarch64 means the cross
compiler was not used: run `rm -rf build` and configure again from a login shell.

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

## Application config

Some application configs ship placeholder values, such as `model.path: <model-path>`. Have the
config reader stop when the application reads a value that is still a placeholder, because Core
otherwise reports an unset `model.path` as a bad model archive, and its hint points at the
export. One error lists every placeholder and the file. A placeholder is lowercase letters,
digits, or hyphens in angle brackets, also inside a longer value. Check values, not comments. A
key the application never reads does not stop it.

## From the Palette SDK to the DevKit

An agent in the Palette SDK builds the application there or on the DevKit, and runs it on the
DevKit over SSH.
Core's `docs/getting-started/dev-environment/devkit-sync.md` describes DevKit Sync, which
pairs the two and shares a folder between them.

- **Find the DevKit** through DevKit Sync first. `dk status` names the DevKit and the shared
  folder. `dk` and the `DEVKIT_SYNC_DEVKIT_*` variables, its SSH port included, come from
  `~/.devkit-sync.rc`. In a non-interactive shell, run `. ~/.devkit-sync.rc` first. Ask the
  customer for the DevKit's user and address only when that fails.
- **Agree on the folder** on the DevKit with the customer, in the plan. Copy the application,
  its configuration, and its model there, without `.neat-apps/`. For C++ built in the Palette
  SDK, copy the binary. To build on the DevKit instead, copy the source and the CMake file,
  and build there as [C++ build](#c-build) says.
- **Python packages:** a Python application runs with the DevKit's `~/pyneat`, which holds
  PyNeat, NumPy, and Python's standard library, and no PyYAML. Write the configuration in JSON,
  or ask the customer to install the example's `requirements.txt`, as the
  [skill's install rule](../SKILL.md) says.
- **Run it in the background, and keep its process ID (PID)** in a file such as `run.pid`. For
  Insight output, the application sends to the host, as
  [Application output](application-output.md#insight) says. Over SSH, end the `cd` with `||`
  and `;`, not `&&`. After an `&&` list, `&` keeps the SSH session open, and the command does
  not return:

  ```bash
  ssh <user>@<devkit> 'cd <folder> || exit 1; setsid nohup stdbuf -oL -eL <command> > run.log 2>&1 < /dev/null & echo $! > run.pid'
  ```

  `stdbuf -oL -eL` writes each line of a C++ application to the log as it prints it. For
  Python, run `python3 -u` instead, because `stdbuf` does not change Python's own buffering.
- **Bound a timed run with `timeout`,** such as `timeout -k 10 -s TERM <seconds> <command>`.
  Exit status 124 means that the time ran out.
- **Stop only that process,** never by name with `pkill -f`, which can stop another
  application. Check that the PID still runs the application, then send `SIGTERM`, which the
  application handles as [Choose the API shape](api-surface-map.md#choose-the-api-shape) says.
  A stop command you hand to the customer carries the same check:

  ```bash
  pid=$(cat run.pid) && ps -p "$pid" -o args= | grep -q <entrypoint> && kill -TERM "$pid"
  ```

  If it still runs after about 10 s, read its log before you send `SIGKILL` to that PID.
- **Clean up when the work ends.** Stop every process you started on the DevKit, and remove
  files you copied there only for a test. Tell the customer the application's folder, how to
  start it, and the stop command.

## Run on the DevKit

Run the application on the Modalix DevKit and inspect useful output against its contract:
saved detections, metadata received in Insight, or a generated answer. A process that starts or
a request that returns is not evidence of correct output.
For Insight output, correct output means that `MetadataSender.stats()` shows `datagrams_sent`
rising on every channel and the Insight page shows video and boxes on every stream. Return the
commands, the observed results, and each check that could not run, with its missing
prerequisite.

When an RTSP source loops a file, as an Insight media source does, a count of unique objects
grows with every pass. Count unique objects over one pass, or tell the customer how many passes
the count covers. When you know the clip's length, from `ffprobe` on the file or the source's
details, stop counting after one pass.

Choose failure cases from the changed behavior and the inputs the application exposes: missing
model or input paths, timeouts and empty output, and user-supplied GenAI requests. When
lifecycle behavior changes, exercise stop, cleanup, and restart. When a local window changes,
check viewing and closing it on the DevKit.

For a graph failure, read the structured diagnostics in this order: `error_code`, `repro_note`,
the first terminal entry in `bus`, then `repro_gst_launch` to replay the pipeline. In C++ they
are fields of `NeatError::report()`. A Python `pyneat.NeatError` carries only `error_code`,
`repro_note`, `pipeline_string`, and `report_json`, so read `bus` and `repro_gst_launch` from
`json.loads(error.report_json)`.
