# Validation

Choose checks that establish the changed behavior in the available environment. Report which
checks you ran, including any source inspection, build, import or DevKit run.

**Contents**

- [C++ build](#c-build)
- [Python import](#python-import)
- [Application config](#application-config)
- [From the Palette SDK to the DevKit](#from-the-palette-sdk-to-the-devkit)
- [Run on the DevKit](#run-on-the-devkit)

## C++ build

A standalone C++ application links the installed package with CMake. To build directly on the
DevKit without the Palette SDK, check these prerequisites there first.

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

For the cross-build in the Palette SDK, run `printenv SYSROOT CXX` first. It prints
`/opt/toolchain/aarch64/modalix` and `aarch64-linux-gnu-g++`. A login shell exports `SYSROOT`,
`CC`, `CXX`, `CXXFLAGS`, `LDFLAGS`, and the pkg-config sysroot settings, which select the ARM64
cross compiler and the Modalix sysroot. CMake reads them only on the first configure of a
`build` directory. When `printenv` prints nothing, the shell is not a login shell: run
`rm -rf build`, then run the commands through `bash -lc '...'`. Do not pass a toolchain file
from another project's source tree.

Configure and build with no toolchain file:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

On the DevKit, the same commands use the native `g++` and `/usr`: `SYSROOT` is empty, and
`SimaNeat_DIR` is under `/usr/lib`.

The build is correct when `file build/neat_app` reports
ARM aarch64, `SimaNeat_DIR` in `build/CMakeCache.txt` points under `$SYSROOT`, and the
`libsima_neat.so.<abi>` that `readelf -d build/neat_app | grep NEEDED` shows matches the
DevKit's installed library. Any other architecture means that the host compiler was used.

## Python import

A Python application imports the installed binding. On a DevKit, activate its virtual
environment first with `source ~/pyneat/bin/activate`. `pyneat.build_info()` reports the Core,
platform, and ABI versions.

An import alone does not check attribute names. A Python application is checked when every
options object it uses has been constructed and every field set on the DevKit without an
error. Check them with a short script that builds the options and graph objects, or with
`dir()` and `help()` on each object. The Palette SDK may not import PyNeat. Try the import
there before you promise a check in the SDK, and otherwise leave the check to the DevKit.

## Application config

Some application configs ship placeholder values, such as `model.path: <model-path>`. Have the
config reader stop when the application reads a value that is still a placeholder, with one
error that lists every placeholder and the file. Core otherwise reports an unset `model.path`
as a bad model archive, and its hint points at the export. A placeholder is lowercase letters,
digits, or hyphens in angle brackets, also inside a longer value. Check values, not comments,
and only the keys the application reads.

## From the Palette SDK to the DevKit

From the Palette SDK, build in the SDK or on the DevKit. Run on the DevKit over SSH. Core's
`docs/getting-started/dev-environment/devkit-sync.md` covers DevKit Sync pairing and the shared
folder.

- **Find the DevKit** through DevKit Sync first. `dk status` names the DevKit and the shared
  folder. `dk` and the `DEVKIT_SYNC_DEVKIT_*` variables, its SSH port included, come from
  `~/.devkit-sync.rc`. In a non-interactive shell, run `. ~/.devkit-sync.rc` first. Ask the
  customer for the DevKit's user and address only when that fails.
- **Name the folder** on the DevKit in the plan. Copy the application,
  its configuration, and its model there, without `.neat-apps/`. For C++ built in the Palette
  SDK, copy the binary. To build on the DevKit instead, copy the source and the CMake file,
  and build there as [C++ build](#c-build) says.
- **Python packages:** a Python application runs with the DevKit's `~/pyneat`, which holds
  PyNeat, NumPy, and Python's standard library, and no PyYAML. The DevKit's system Python also
  has OpenCV, and `~/pyneat` sees it when that environment includes system packages: check
  with `~/pyneat/bin/python -c 'import cv2'`. Write the configuration in JSON, or ask the
  customer to install the example's `requirements.txt`, as the
  [skill's consent rule](../SKILL.md) says.
- **Before the first start with Insight,** check that both port ranges cover every channel, as
  [Application output](application-output.md#insight) says.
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

Run the application on the Modalix DevKit and inspect its output against its contract: saved
detections, metadata received in Insight, or a generated answer. A process that starts or a
request that returns is not evidence of correct output. Return the commands and the observed
results.

- **One input, then all.** Start one feed and check its output before you start all feeds
  together. When the application supports one or many inputs, run it with one and with many.
  A single source needs the routing that
  [Many streams, one model](graph-topologies.md#many-streams-one-model) describes.
- **Insight:** check that video and the expected overlays appear on every stream.
- **Rates, delivery, and delay** are KPIs. Measure them as the `sima-application-optimizer`
  skill's measurement reference says ("Where each KPI is counted").
- **Recovery,** when the plan promises it: interrupt one test feed and restore it. Check the
  other feeds during the outage, and that the returning feed resumes on its own channel.
- **A looped source:** when an RTSP source loops a file, as an Insight media source does, a
  count of unique objects grows with every pass. Count unique objects over one pass, or tell
  the customer how many passes the count covers. When you know the clip's length, from
  `ffprobe` on the file or the source's details, stop counting after one pass.
- **Failure cases:** choose them from the changed behavior: missing model or input paths,
  timeouts and empty output, and user-supplied GenAI requests. For a new application
  and when lifecycle behavior changes, stop it three times while it runs under load, and
  exercise cleanup and restart. A stop that hangs once is a failure. When a local window changes, check viewing
  and closing it.

For a graph failure, read the structured diagnostics in this order: `error_code`, `repro_note`,
the first terminal entry in `bus`, then `repro_gst_launch` to replay the pipeline. In C++ they
are fields of `NeatError::report()`. A Python `pyneat.NeatError` carries only `error_code`,
`repro_note`, `pipeline_string`, and `report_json`, so read `bus` and `repro_gst_launch` from
`json.loads(error.report_json)`.
