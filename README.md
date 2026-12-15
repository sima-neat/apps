<p align="center">
  <a href="https://developer.sima.ai/examples"><img src="portal/assets/readme/hero.png" width="100%" alt="Outputs of Neat Apps examples: object detection, depth estimation, promptable segmentation, 3D pose estimation, instance segmentation, PCB defect detection, and drone tracking"></a>
</p>

<h1 align="center">SiMa.ai Neat Apps</h1>

<p align="center">
  Ready-to-run computer vision and GenAI applications for SiMa.ai Modalix,<br>
  written in C++ and Python on the Neat Library.
</p>

<p align="center">
  <a href="https://github.com/sima-neat/apps/actions/workflows/vulcan-ci.yml"><img src="https://github.com/sima-neat/apps/actions/workflows/vulcan-ci.yml/badge.svg" alt="Vulcan CI"></a>
  <img src="https://img.shields.io/badge/Neat%20Development%20Environment-3.1.0-green" alt="Neat Development Environment 3.1.0">
  <img src="https://img.shields.io/badge/C%2B%2B-20-informational" alt="C++ 20">
  <img src="https://img.shields.io/badge/Python-3-informational" alt="Python 3">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-blue" alt="License Apache 2.0"></a>
</p>

<p align="center">
  <a href="https://developer.sima.ai/examples">Apps Portal</a> ·
  <a href="https://developer.sima.ai/software/getting-started/">Neat Documentation</a> ·
  <a href="https://developer.sima.ai/software/tools/sima-cli/">sima-cli</a> ·
  <a href="https://developer.sima.ai/software/tools/insight/">Insight</a> ·
  <a href="https://github.com/sima-neat/apps/issues">Issues</a>
</p>

One installed bundle contains every application. Most have a pre-built C++
executable and a Python entrypoint, with all settings in one `config.yaml`.
Each has a README with the model, the run commands, and the expected result.
Install the bundle to run the examples. Clone this repository only to change
or build the source.

## Quick Start

Run the first example on a Modalix DevKit with internet access. For a DevKit
without internet access, see [Install Apps](#install-apps).

1. Install Apps and enter the bundle. The installer also installs the matching
   Core and Insight.

   ```bash
   sima-cli neat install apps
   cd prebuilt-apps
   APP_DIR=examples/object-detection/yolo26-object-detector
   ```

2. Download the YOLO26 model and unpack it. The download is a ZIP file with
   the model package and its license; the example reads the `.tar.gz`
   package inside it. The
   [model browser](https://developer.sima.ai/models/) lists the model. The
   download needs `sima-cli` 2.1.20 or newer.

   ```bash
   sima-cli models download --id yolo26m --variant w16a16
   unzip -o models/yolo26m/w16a16/yolo26m_w16a16_default.zip -d models/yolo26m/w16a16
   ```

3. Point the configuration at the model package. The input images and the
   output folder are already set.

   ```bash
   sed -i 's#<model-path>#models/yolo26m/w16a16/yolo26m_w16a16_mpk.tar.gz#' ${APP_DIR}/src/common/config.yaml
   ```

4. Run the detector.

   ```bash
   ./${APP_DIR}/src/cpp/pre-built/yolo26-object-detector \
     --config ${APP_DIR}/src/common/config.yaml
   ```

   It writes 21 annotated images to `sandbox/yolo26-object-detector/`. The
   [example README](examples/object-detection/yolo26-object-detector/README.md)
   covers the Python entrypoint, the other supported models, and
   troubleshooting.

## Examples

Browse all applications in the [Apps Portal](https://developer.sima.ai/examples),
with previews, search, and filters by category and model. The sources are in
the [examples directory](./examples), one folder per application.

## Inside an Application

Examples follow one layout:

```text
examples/<category>/<example>/
├── README.md                model, settings, run commands, expected result
├── src/common/config.yaml   all settings: model, paths, hosts, ports, thresholds
├── src/common/              labels and data shared by C++ and Python
├── src/cpp/                 C++ source, plus pre-built/<binary> in the bundle
└── src/python/              Python source and requirements.txt
```

Each entrypoint, `src/cpp/main.cpp` or `src/python/main.py`, shows graph
construction, model loading, execution, and teardown with the public Neat API
and no wrappers. The C++ and Python implementations use the same models,
thresholds, and outputs. Applications with live output send video and metadata
to [Insight](https://developer.sima.ai/software/tools/insight/), the Neat
visualization UI.

## Install Apps

Install on the Modalix DevKit. If the DevKit has no internet access, install
under `/workspace` in a Neat SDK container paired with it. Pairing shares
`/workspace` over NFS, so the bundle appears at the same path on the DevKit.
The examples always run on the DevKit.

```bash
sima-cli neat install apps
cd prebuilt-apps
```

Add `-d <install-root>` to install `prebuilt-apps/` under another directory.
Run all further commands from `prebuilt-apps/`.

The installer also installs the Core version this Apps package needs and the
latest Insight. When run from a paired SDK container, it installs Core on the
DevKit too.

A paired DevKit already has the SDK's Core, and Insight runs in the SDK
container. If that Core is the version this package needs, skip both installs:

```bash
NEAT_APPS_SKIP_DEPENDENCIES=1 sima-cli neat install apps
```

The installer does not check that the versions match. A mismatch causes errors
when an example runs. See
[Dependency Selection](CONTRIBUTING.md#dependency-selection).

To upgrade, run the same command with the same install root. The installer
asks before replacing an installation, keeps `models/`, and moves the other
old files to `.prebuilt-apps-backup/`. If that backup already exists, it warns
before replacing it.

If you edited a `config.yaml` from `v1.0.0_B3393`, start with the new example's
`src/common/config.yaml`. Copy your settings from the backup one at a time.
Restoring the old file can cause a startup error such as `is missing input.type`.
A relative `model.path` starts at the config file. Keep the new `model.labels`
path if you use the supplied COCO labels.

| Example | Previous key | New key |
| --- | --- | --- |
| `single-stream-object-detector` | `source.type` | `input.type` |
| | `source.rtsp.url` | `input.source` |
| | `source.rtsp.codec`, `source.rtsp.fps` | `input.codec`, `input.fps` |
| | `source.rtsp.tcp`, `source.rtsp.latency_ms` | `input.rtsp.tcp`, `input.rtsp.latency_ms` |
| | `output.insight.video_port` | `output.insight.video_port_base` |
| | `output.insight.metadata_port` | `output.insight.metadata_port_base` |
| `yolo26-object-detector` | `io.input_dir`, `io.output_dir` | `input.source`, `output.dir` |
| | `decode.score_threshold` | `inference.min_score` |
| | `decode.nms_iou`, `decode.max_detections` | `inference.nms_iou`, `inference.max_detections` |

For these two examples, leave out the old `runtime` and `testing` sections.
The single-stream detector also dropped `output.save_dir` and `output.save_every`.

To fetch one example of the bundle without installing all of Apps:

```bash
curl -fsSL https://raw.githubusercontent.com/sima-neat/apps/main/scripts/get-example.sh | bash -s -- <example>
cd <example>
APP_DIR=examples/<category>/<example>
```

The script installs neither the Neat Library nor Insight. `deps/neat-core.json`
in the folder names the Core version the example needs. The script checks the
SHA-256 that the published index lists before it extracts anything. A bundle that
`NEAT_APPS_ARCHIVE_URL` names skips the index, so it gets no check. The folder has the
`prebuilt-apps/` layout, so the commands after Install Apps in the example's
README run from it. It holds the example and the `assets/datasets/` folders the
example names. It also holds `support/`, `deps/`, which names the Apps ref and
commit, and `scripts/get-example.sh` of the same version, when the bundle has
them. Bundles published before this change have no `scripts/get-example.sh`, and
`develop` and `main` have no `support/`. An example that
runs other examples, such as `docker/parallel-apps`, needs the whole bundle.

`--ref <branch|tag>` picks the bundle, and the default is `main`. `--dest <dir>`
picks the folder. `--force` replaces the folder of one fetched example, which
holds `deps/neat-apps.json`. It keeps the folder's `models/` and deletes
everything else in it. It also replaces an empty folder. It refuses
any other folder, such as a `sima-cli` install with many examples. Options go
after `bash -s --`:

```bash
curl -fsSL https://raw.githubusercontent.com/sima-neat/apps/main/scripts/get-example.sh | bash -s -- --ref v0.6.2 <example>
```

## Models and Datasets

Models are not included in the Apps package. Store them under `models/`, or
set `model.path` in the example's `config.yaml` to another location. Each
example README lists its default and supported models with the download
command.

Check the platform version installed on the DevKit:

```bash
cat /etc/buildinfo
```

Most examples take their model from the
[model browser](https://developer.sima.ai/models/), as the YOLO26 object
detector in the quick start does. They download it with
`sima-cli models download`, which needs `sima-cli` 2.1.20 or newer.

Examples whose model is not in the model browser download the package from
the Model Zoo release, whose version can differ from the platform version.
These downloads need your SiMa Developer Portal login: run `sima-cli login`
once, or follow the prompt the first download prints. Set the Model Zoo
version before downloading:

```bash
export MODELZOO_VERSION="3.0.0"
```

Sample data ships under `assets/datasets/`.

## Streaming Sources

[Insight](https://developer.sima.ai/software/tools/insight/) hosts videos as
streaming sources. Install videos from the Insight catalog or through its
YouTube support, start the streams in the Insight Web UI, and copy their source
URLs into the example configuration. Each example README names the transport
it needs, such as HTTP MJPEG. The DevKit must be able to reach each URL.

## Build From Source

Build inside the Palette SDK:

```bash
git clone https://github.com/sima-neat/apps.git
cd apps
./build.sh --clean
```

In each new build directory, including every `./build.sh --clean`, the
configure step downloads the yaml-cpp 0.8.0 source from github.com. Without
network access, download
`https://github.com/jbeder/yaml-cpp/archive/refs/tags/0.8.0.tar.gz` and copy it
to the build machine. Only this file passes the SHA-256 check. Pass its
absolute path:

```bash
YAML_CPP_SOURCE_URL=<path>/0.8.0.tar.gz ./build.sh --clean
```

`FETCHCONTENT_SOURCE_DIR_YAML_CPP` instead takes the unpacked `yaml-cpp-0.8.0`
folder (absolute path). Set either one as an environment variable, because
`build.sh` rejects `-D` options. The build directory keeps the last value of
each variable, so run `./build.sh --clean` after you unset one.

`build.sh` does not run tests.

Layouts, dependency selection, the example scaffold, tests, and the review
checklist are in [CONTRIBUTING.md](./CONTRIBUTING.md).

## Support

Report bugs and request features in GitHub issues. Include the example,
command, inputs, environment, and logs needed to reproduce the problem. For
direct help, contact `support@sima.ai`.

## License

Neat Apps is released under the [Apache License 2.0](./LICENSE).
