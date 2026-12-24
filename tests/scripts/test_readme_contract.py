import importlib.util
from pathlib import Path

import pytest


APPS_ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "validate_readmes_for_test",
    APPS_ROOT / "scripts" / "validate_readmes.py",
)
VALIDATOR = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(VALIDATOR)
validate_readme = VALIDATOR.validate_readme


def write_readme(
    tmp_path: Path,
    *,
    install: str,
    run: str,
    concept: str | None = None,
    configure: str | None = (
        "Open `${APP_DIR}/src/common/config.yaml` and set `model.path`."
    ),
    preview: str = "![Sample preview](../../../portal/assets/examples/classification/sample/image.png)",
    status: str = "stable",
    category: str = "classification",
    install_section: str = "Install Apps",
    topology_svg: bool = True,
    topology_spec: bool = True,
    expected_result: str | None = "Insight channel 0 shows the image with its class label.",
    prepare_sections: str = "",
    trailing_sections: str = "",
) -> Path:
    if concept is None:
        concept = (
            "Classifies one image with a compiled model and prints the result.\n\n"
            f"![sample graph topology](../../../portal/assets/examples/{category}/sample/topology.svg)"
        )
    readme = tmp_path / "examples" / category / "sample" / "README.md"
    readme.parent.mkdir(parents=True)
    configure_section = (
        f"## Configure\n{configure}\n\n" if configure is not None else ""
    )
    expected_section = (
        f"## Expected Result\n{expected_result}\n\n" if expected_result is not None else ""
    )
    readme.write_text(
        f"""# Sample

## Metadata
| Field | Value |
| --- | --- |
| Category | {category} |
| Difficulty | Beginner |
| Tags | sample |
| Languages | C++, Python |
| Status | {status} |
| Binary Name | sample |
| Model | sample-model |

## Concept
{concept}

## Preview
{preview}

## Prerequisites
- A supported target.

## {install_section}
{install}

## Prepare the Model
Download the sample model.

{prepare_sections}{configure_section}## Run
{run}

{expected_section}{trailing_sections}""",
        encoding="utf-8",
    )
    preview = (
        tmp_path
        / "portal"
        / "assets"
        / "examples"
        / category
        / "sample"
        / "image.png"
    )
    preview.parent.mkdir(parents=True)
    preview.write_bytes(b"png")
    if topology_svg:
        (preview.parent / "topology.svg").write_text("<svg/>", encoding="utf-8")
    if topology_spec:
        (preview.parent / "topology.json").write_text("{}", encoding="utf-8")
    return readme


VALID_INSTALL = """Install the latest Neat Apps runtime.

```bash
sima-cli neat install apps
cd prebuilt-apps
APP_DIR=examples/classification/sample
```"""

VALID_STANDALONE_INSTALL = """Fetch only this example.

```bash
curl -fsSL https://raw.githubusercontent.com/sima-neat/apps/main/scripts/get-example.sh | bash -s -- sample
cd sample
APP_DIR=examples/classification/sample
```"""

VALID_RUN = """```bash
./${APP_DIR}/src/cpp/pre-built/sample
python3 ${APP_DIR}/src/python/main.py
```"""

PREPARE_THE_INPUT = "## Prepare the Input\nStart the catalog video in Insight.\n\n"


def test_installed_readme_contract_accepts_packaged_commands(tmp_path: Path) -> None:
    readme = write_readme(tmp_path, install=VALID_INSTALL, run=VALID_RUN)

    assert validate_readme(readme) == []


def test_readme_contract_accepts_single_example_install(tmp_path: Path) -> None:
    readme = write_readme(tmp_path, install=VALID_STANDALONE_INSTALL, run=VALID_RUN)

    assert validate_readme(readme) == []


def test_readme_contract_requires_app_dir_after_single_example_install(
    tmp_path: Path,
) -> None:
    readme = write_readme(
        tmp_path,
        install=VALID_STANDALONE_INSTALL.replace(
            "APP_DIR=examples/classification/sample\n", ""
        ),
        run=VALID_RUN,
    )

    assert (
        "Standalone installation must define 'APP_DIR=examples/classification/sample'"
        in validate_readme(readme)
    )


def test_readme_contract_accepts_experimental_status(tmp_path: Path) -> None:
    readme = write_readme(
        tmp_path,
        install=VALID_INSTALL,
        run=VALID_RUN,
        status="experimental",
    )

    assert validate_readme(readme) == []


def test_readme_contract_rejects_unknown_status(tmp_path: Path) -> None:
    readme = write_readme(
        tmp_path,
        install=VALID_INSTALL,
        run=VALID_RUN,
        status="beta",
    )

    assert "Invalid Status 'beta'. Must be one of: experimental, stable" in validate_readme(
        readme
    )


def test_readme_contract_requires_configure(tmp_path: Path) -> None:
    readme = write_readme(
        tmp_path,
        install=VALID_INSTALL,
        run=VALID_RUN,
        configure=None,
    )

    assert "Missing required section: ## Configure" in validate_readme(readme)


def test_readme_contract_requires_expected_result(tmp_path: Path) -> None:
    readme = write_readme(
        tmp_path,
        install=VALID_INSTALL,
        run=VALID_RUN,
        expected_result=None,
    )

    assert "Missing required section: ## Expected Result" in validate_readme(readme)


def test_readme_contract_accepts_sections_an_existing_readme_keeps(tmp_path: Path) -> None:
    trailing = "".join(
        f"## {name}\nKept until the README is rewritten.\n\n"
        for name in (
            "Troubleshooting",
            "Output Metadata",
            "API",
            "Container Settings",
            "Use Your Own Model",
            "Source Files",
            "Development From Source",
        )
    )
    readme = write_readme(
        tmp_path,
        install=VALID_INSTALL,
        run=VALID_RUN,
        prepare_sections="## Prepare Insight\nStart the catalog video.\n\n",
        trailing_sections=trailing,
    )

    assert validate_readme(readme) == []


def test_readme_contract_accepts_prepare_the_input_before_configure(tmp_path: Path) -> None:
    readme = write_readme(
        tmp_path,
        install=VALID_INSTALL,
        run=VALID_RUN,
        prepare_sections=PREPARE_THE_INPUT,
    )

    assert validate_readme(readme) == []


def test_readme_contract_rejects_prepare_the_input_after_configure(tmp_path: Path) -> None:
    readme = write_readme(
        tmp_path,
        install=VALID_INSTALL,
        run=VALID_RUN,
        trailing_sections=PREPARE_THE_INPUT,
    )

    assert any("out of order" in error for error in validate_readme(readme))


PERFORMANCE = "## Performance\nThroughput measured on a Modalix DevKit.\n\n"


@pytest.mark.parametrize("trailing", ["", PERFORMANCE], ids=["without", "with"])
def test_readme_contract_accepts_an_optional_performance_section(
    tmp_path: Path, trailing: str
) -> None:
    readme = write_readme(
        tmp_path,
        install=VALID_INSTALL,
        run=VALID_RUN,
        trailing_sections=trailing,
    )

    assert validate_readme(readme) == []


def test_readme_contract_rejects_performance_before_expected_result(tmp_path: Path) -> None:
    readme = write_readme(
        tmp_path,
        install=VALID_INSTALL,
        run=VALID_RUN,
        prepare_sections=PERFORMANCE,
    )

    assert any("out of order" in error for error in validate_readme(readme))


def test_installed_readme_contract_requires_latest_install(tmp_path: Path) -> None:
    readme = write_readme(
        tmp_path,
        install=VALID_INSTALL.replace("install apps", "install apps@v0.3.0"),
        run=VALID_RUN,
    )

    assert any(
        "sima-cli neat install apps" in error for error in validate_readme(readme)
    )


def test_installed_readme_contract_rejects_build_tree_binary(tmp_path: Path) -> None:
    readme = write_readme(
        tmp_path,
        install=VALID_INSTALL,
        run=VALID_RUN.replace(
            "./${APP_DIR}/src/cpp/pre-built/sample",
            "./build/examples/classification/sample/sample",
        ),
    )

    errors = validate_readme(readme)
    assert any("Source-only command './build/'" in error for error in errors)
    assert any("packaged C++ binary" in error for error in errors)


def test_installed_readme_contract_rejects_source_builds_in_install(
    tmp_path: Path,
) -> None:
    readme = write_readme(
        tmp_path,
        install=VALID_INSTALL + "\n\n./build.sh --clean",
        run=VALID_RUN,
    )

    assert any(
        "Source-only command 'build.sh'" in error for error in validate_readme(readme)
    )


def test_readme_contract_rejects_filler_summary(tmp_path: Path) -> None:
    readme = write_readme(
        tmp_path,
        install=VALID_INSTALL,
        run=VALID_RUN,
        concept="This example classifies one image with a sample model.",
    )

    assert any("must start with what" in error for error in validate_readme(readme))


def test_readme_contract_rejects_long_summary(tmp_path: Path) -> None:
    readme = write_readme(
        tmp_path,
        install=VALID_INSTALL,
        run=VALID_RUN,
        concept="Classifies images with a sample model and writes results. " * 5,
    )

    assert any("at most 200 characters" in error for error in validate_readme(readme))


def test_readme_contract_rejects_missing_preview_asset(tmp_path: Path) -> None:
    readme = write_readme(tmp_path, install=VALID_INSTALL, run=VALID_RUN)
    preview = (
        tmp_path
        / "portal"
        / "assets"
        / "examples"
        / "classification"
        / "sample"
        / "image.png"
    )
    preview.unlink()

    assert any("Preview image does not exist" in error for error in validate_readme(readme))


def test_readme_contract_rejects_fenced_preview(tmp_path: Path) -> None:
    readme = write_readme(
        tmp_path,
        install=VALID_INSTALL,
        run=VALID_RUN,
        preview="""```md
![Sample preview](../../../portal/assets/examples/classification/sample/image.png)
```""",
    )

    assert any("Preview must contain a Markdown image" in error for error in validate_readme(readme))


def test_readme_contract_rejects_commented_preview(tmp_path: Path) -> None:
    readme = write_readme(
        tmp_path,
        install=VALID_INSTALL,
        run=VALID_RUN,
        preview="""<!--
![Sample preview](../../../portal/assets/examples/classification/sample/image.png)
-->""",
    )

    assert any("Preview must contain a Markdown image" in error for error in validate_readme(readme))


def test_readme_contract_rejects_inline_code_preview(tmp_path: Path) -> None:
    readme = write_readme(
        tmp_path,
        install=VALID_INSTALL,
        run=VALID_RUN,
        preview="`![Sample preview](../../../portal/assets/examples/classification/sample/image.png)`",
    )

    assert any("Preview must contain a Markdown image" in error for error in validate_readme(readme))


def test_readme_contract_rejects_raw_html_preview(tmp_path: Path) -> None:
    readme = write_readme(
        tmp_path,
        install=VALID_INSTALL,
        run=VALID_RUN,
        preview="""<pre>
![Sample preview](../../../portal/assets/examples/classification/sample/image.png)
</pre>""",
    )

    assert "Preview must not contain raw HTML" in validate_readme(readme)


def test_readme_contract_rejects_repeated_bundle_path(tmp_path: Path) -> None:
    readme = write_readme(
        tmp_path,
        install=VALID_INSTALL,
        run=VALID_RUN
        + "\npython3 examples/classification/sample/src/python/main.py",
    )

    assert any("reuse APP_DIR" in error for error in validate_readme(readme))


def test_readme_contract_allows_focused_config_override(tmp_path: Path) -> None:
    readme = write_readme(
        tmp_path,
        install=VALID_INSTALL,
        run=VALID_RUN,
        configure="""Create a short-run override:

```yaml
runtime:
  frames: 30
```""",
    )

    assert validate_readme(readme) == []



VALID_DOCKER_INSTALL = """Install the Apps bundle in the Neat SDK shell.

```bash
sima-cli neat install apps
cd prebuilt-apps
APP_DIR=examples/docker/sample
```"""

VALID_DOCKER_RUN = """```bash
${APP_DIR}/src/common/parallel-apps.sh build
${APP_DIR}/src/common/parallel-apps.sh deploy
```"""


def write_docker_readme(
    tmp_path: Path,
    *,
    install: str = VALID_DOCKER_INSTALL,
    run: str = VALID_DOCKER_RUN,
    install_section: str = "Install Apps",
) -> Path:
    return write_readme(
        tmp_path,
        category="docker",
        install_section=install_section,
        install=install,
        run=run,
        preview="![Sample preview](../../../portal/assets/examples/docker/sample/image.png)",
    )


def test_docker_readme_contract_accepts_bundle_install(tmp_path: Path) -> None:
    assert validate_readme(write_docker_readme(tmp_path)) == []


def test_docker_readme_contract_requires_install_apps_section(tmp_path: Path) -> None:
    readme = write_docker_readme(tmp_path, install_section="Build Apps")

    assert "Missing required section: ## Install Apps" in validate_readme(readme)


def test_docker_readme_contract_requires_bundle_install(tmp_path: Path) -> None:
    readme = write_docker_readme(
        tmp_path,
        install="""Build Apps from source.

```bash
./build.sh
```""",
    )

    assert validate_readme(readme) == [
        "Install Apps must use 'sima-cli neat install apps'",
        "Bundle installation must enter the prebuilt-apps directory",
        "Bundle installation must define 'APP_DIR=examples/docker/sample'",
        "Source-only command 'build.sh' must not appear in Install Apps or Run",
    ]


def test_docker_readme_contract_requires_run_script(tmp_path: Path) -> None:
    readme = write_docker_readme(tmp_path, run=VALID_RUN)

    assert validate_readme(readme) == [
        "Run must use '${APP_DIR}/src/common/parallel-apps.sh'"
    ]


TOPOLOGY_IMAGE = "![sample graph topology](../../../portal/assets/examples/classification/sample/topology.svg)"
IMAGE_CONCEPT = f"""Classifies one image with a compiled model and prints the result.

{TOPOLOGY_IMAGE}"""
FLOWGRAPH = """```text
How does a frame move through sample?
```"""


PLAIN_CONCEPT = "Classifies one image with a compiled model and prints the result."


def test_readme_contract_accepts_topology_image(tmp_path: Path) -> None:
    readme = write_readme(tmp_path, install=VALID_INSTALL, run=VALID_RUN, concept=IMAGE_CONCEPT)

    assert validate_readme(readme) == []


def test_readme_contract_requires_topology_for_every_example(tmp_path: Path) -> None:
    readme = write_readme(
        tmp_path,
        install=VALID_INSTALL,
        run=VALID_RUN,
        concept=PLAIN_CONCEPT,
        topology_svg=False,
        topology_spec=False,
    )

    errors = validate_readme(readme)
    assert any("Concept must show the graph topology image" in e for e in errors)
    assert any("Topology image does not exist" in e for e in errors)
    assert any("Topology spec does not exist" in e for e in errors)


def test_readme_contract_requires_topology_image_for_a_spec(tmp_path: Path) -> None:
    readme = write_readme(tmp_path, install=VALID_INSTALL, run=VALID_RUN, concept=PLAIN_CONCEPT)

    assert any("Concept must show the graph topology image" in e for e in validate_readme(readme))


def test_readme_contract_rejects_topology_image_without_spec(tmp_path: Path) -> None:
    readme = write_readme(
        tmp_path,
        install=VALID_INSTALL,
        run=VALID_RUN,
        concept=IMAGE_CONCEPT,
        topology_spec=False,
    )

    assert any("Topology spec does not exist" in e for e in validate_readme(readme))


def test_readme_contract_rejects_an_orphan_topology_image(tmp_path: Path) -> None:
    readme = write_readme(
        tmp_path,
        install=VALID_INSTALL,
        run=VALID_RUN,
        concept=PLAIN_CONCEPT,
        topology_spec=False,
    )

    errors = validate_readme(readme)
    assert any("Topology spec does not exist" in e for e in errors)
    assert any("Concept must show the graph topology image" in e for e in errors)


def test_readme_contract_rejects_missing_topology_image(tmp_path: Path) -> None:
    readme = write_readme(
        tmp_path,
        install=VALID_INSTALL,
        run=VALID_RUN,
        concept=IMAGE_CONCEPT,
        topology_svg=False,
    )

    assert any("Topology image does not exist" in e for e in validate_readme(readme))


@pytest.mark.parametrize("fence", ["```text", "````text", "~~~text", "~~~ text"])
def test_readme_contract_rejects_a_text_flowgraph(tmp_path: Path, fence: str) -> None:
    closing = fence.split("text")[0].strip()
    flowgraph = FLOWGRAPH.replace("```text", fence).replace("```", closing)
    concept = f"{IMAGE_CONCEPT}\n\n{flowgraph}"
    readme = write_readme(tmp_path, install=VALID_INSTALL, run=VALID_RUN, concept=concept)

    assert any("not as a text flowgraph" in e for e in validate_readme(readme))


def test_readme_contract_rejects_a_text_flowgraph_without_a_title(tmp_path: Path) -> None:
    flowgraph = "```text\nRTSP\n  ├─ encoded ─> VideoSender ─> Insight\n  └─ decode ─> model\n```"
    concept = f"{IMAGE_CONCEPT}\n\n{flowgraph}"
    readme = write_readme(tmp_path, install=VALID_INSTALL, run=VALID_RUN, concept=concept)

    assert any("not as a text flowgraph" in e for e in validate_readme(readme))


def test_readme_contract_keeps_other_text_blocks_in_concept(tmp_path: Path) -> None:
    concept = f"{IMAGE_CONCEPT}\n\n```text\nmissing_hole, mouse_bite, short\n```"
    readme = write_readme(tmp_path, install=VALID_INSTALL, run=VALID_RUN, concept=concept)

    assert validate_readme(readme) == []


def test_readme_contract_keeps_a_code_block_with_arrows_in_concept(tmp_path: Path) -> None:
    concept = f"{IMAGE_CONCEPT}\n\n```python\ndef parse(line: str) -> str:\n    return line\n```"
    readme = write_readme(tmp_path, install=VALID_INSTALL, run=VALID_RUN, concept=concept)

    assert validate_readme(readme) == []


def test_readme_contract_rejects_an_indented_text_flowgraph(tmp_path: Path) -> None:
    concept = f"{IMAGE_CONCEPT}\n\n    RTSP -> SimaDecode -> Model\n    Model -> Insight"
    readme = write_readme(tmp_path, install=VALID_INSTALL, run=VALID_RUN, concept=concept)

    assert any("not as a text flowgraph" in e for e in validate_readme(readme))


def test_readme_contract_keeps_an_indented_list_paragraph_in_concept(tmp_path: Path) -> None:
    concept = f"{IMAGE_CONCEPT}\n\n- The decoder feeds the model.\n\n    Each frame goes decoder -> model."
    readme = write_readme(tmp_path, install=VALID_INSTALL, run=VALID_RUN, concept=concept)

    assert validate_readme(readme) == []


def test_readme_contract_requires_every_mode_topology_in_concept(tmp_path: Path) -> None:
    readme = write_readme(tmp_path, install=VALID_INSTALL, run=VALID_RUN)
    asset_dir = tmp_path / "portal" / "assets" / "examples" / "classification" / "sample"
    (asset_dir / "topology-usb.json").write_text("{}", encoding="utf-8")
    (asset_dir / "topology-usb.svg").write_text("<svg/>", encoding="utf-8")

    errors = validate_readme(readme)
    assert any("topology-usb.svg" in e for e in errors)


def test_readme_contract_accepts_multiple_mode_topologies(tmp_path: Path) -> None:
    concept = (
        f"{IMAGE_CONCEPT}\n\n"
        "![sample usb topology](../../../portal/assets/examples/classification/sample/topology-usb.svg)"
    )
    readme = write_readme(tmp_path, install=VALID_INSTALL, run=VALID_RUN, concept=concept)
    asset_dir = tmp_path / "portal" / "assets" / "examples" / "classification" / "sample"
    (asset_dir / "topology-usb.json").write_text("{}", encoding="utf-8")
    (asset_dir / "topology-usb.svg").write_text("<svg/>", encoding="utf-8")

    assert validate_readme(readme) == []


def write_input_example(tmp_path: Path, *, source: str, prepare: str | None) -> Path:
    """A README whose config reads `source`, with a Prepare the Input section when given."""
    readme = write_readme(tmp_path, install=VALID_INSTALL, run=VALID_RUN)
    config = readme.parent / "src" / "common" / "config.yaml"
    config.parent.mkdir(parents=True)
    config.write_text(f"input:\n  source: {source}\n")
    if prepare is not None:
        content = readme.read_text()
        readme.write_text(
            content.replace("## Configure\n", f"## Prepare the Input\n\n{prepare}\n\n## Configure\n", 1)
        )
    return readme


def input_errors(readme: Path) -> list[str]:
    return [error for error in validate_readme(readme) if "Prepare the Input" in error or "folder" in error]


@pytest.mark.parametrize(
    "prepare",
    [
        "This example was made for `catalog/sj_highway/sj_highway_1080p30_30fps_h264.mp4`, streamed at 30 FPS.",
        "No catalog video fits, because the model finds drones. Use a drone video.",
        "The Insight catalog has no video that shows drones. Use a drone video.",
        "No catalog video is confirmed. Use an H.264 video at 1920x1080 and 30 FPS.",
    ],
)
def test_readme_contract_accepts_named_rtsp_input(tmp_path: Path, prepare: str) -> None:
    readme = write_input_example(
        tmp_path, source="rtsp://<rtsp-source-ip>:<port>/<stream-name>", prepare=prepare
    )

    assert input_errors(readme) == []


@pytest.mark.parametrize(
    "prepare",
    [
        None,
        "In the Insight Web UI, start a stream and copy its URL.",
        "This example was made for `catalog/sj_highway/sj_highway_1080p30_30fps_h264.mp4`.",
        "This example was made for `sj_highway/1080p30/1080p30_h264.mp4`, streamed at 30 FPS.",
    ],
)
def test_readme_contract_requires_catalog_video_and_fps_for_rtsp(
    tmp_path: Path, prepare: str | None
) -> None:
    readme = write_input_example(tmp_path, source="'<rtsp-url-1>'", prepare=prepare)

    assert len(input_errors(readme)) == 1


def test_readme_contract_requires_the_image_folder_its_config_reads(tmp_path: Path) -> None:
    readme = write_input_example(tmp_path, source="assets/datasets/scenes", prepare=None)

    assert input_errors(readme) == [
        "README must name the image folder its config reads: assets/datasets/scenes"
    ]
    readme.write_text(readme.read_text() + "\nThe packaged `assets/datasets/scenes` folder.\n")
    assert input_errors(readme) == []
