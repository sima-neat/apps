"""Contract for scripts/ci/package-apps.sh, cmake/Packaging.cmake, and the files they use.

A fake repository with one demo example builds with CMake and packages through the real
cmake/Packaging.cmake. Its binary install rules mirror examples/CMakeLists.txt and
cmake/ExampleModule.cmake, which need Neat Core to configure.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import subprocess
import tarfile
from pathlib import Path

import pytest

APPS_ROOT = Path(__file__).resolve().parents[2]
VALIDATE_RUNTIME = APPS_ROOT / "scripts/ci/validate_apps_runtime_archive.sh"
APPS_SHA = "0123456789abcdef0123456789abcdef01234567"
CORE_METADATA = json.dumps({"neat-core": {"ref": "r", "spec": "s"}})
RUNTIME_ARCHIVE = "neat-apps-contract-0123456.tar.gz"
TESTS_ARCHIVE = "neat-apps-tests.tar.gz"
DEMO = "examples/demo-category/demo"
ROOT_CMAKE = f"""cmake_minimum_required(VERSION 3.16)
project(package_contract CXX)
include(CTest)
include(cmake/Packaging.cmake)
add_subdirectory({DEMO}/src/cpp {DEMO})
"""
DEMO_CMAKE = f"""add_executable(demo main.cpp)
install(TARGETS demo DESTINATION {DEMO}/src/cpp/pre-built COMPONENT runtime)
file(RELATIVE_PATH build_dir "${{CMAKE_BINARY_DIR}}" "${{CMAKE_CURRENT_BINARY_DIR}}")
foreach(kind unit e2e)
  add_executable(demo_${{kind}}_test ../../tests/cpp/test_demo.cpp)
  add_test(NAME demo.${{kind}} COMMAND demo_${{kind}}_test)
  install(TARGETS demo_${{kind}}_test DESTINATION "${{build_dir}}/tests/cpp" COMPONENT tests)
endforeach()
"""
MAIN = "int main() { return 0; }\n"


def _write(path: Path, text: str = "fixture\n", executable: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    if executable:
        path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _fake_repo(root: Path, extra_cmake: str = "") -> None:
    for script in (
        "scripts/ci/package-apps.sh",
        "scripts/artifact-refs.sh",
        "cmake/Packaging.cmake",
    ):
        (root / script).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(APPS_ROOT / script, root / script)
    _write(root / "CMakeLists.txt", ROOT_CMAKE)
    _write(root / "deps/manifest.json", json.dumps({"neat-core": ""}) + "\n")
    _write(root / "deps/neat-core.json", CORE_METADATA)
    _write(root / "scripts/download_models.sh", executable=True)
    _write(root / "scripts/get-example.sh", executable=True)
    _write(root / "tests/conftest.py")
    _write(root / "tests/test.sh", executable=True)
    _write(root / "support/README.md")
    _write(root / "support/labels/coco80.txt")
    _write(root / "support/python/sima_examples/helpers.py")
    _write(root / "support/cpp/sima_examples/include/helpers.h")
    _write(root / "support/cpp/sima_examples/testing/fixture.h")
    _write(root / "support/cpp/CMakeLists.txt")
    demo = root / DEMO
    _write(demo / "README.md", "![Graph](../../../portal/assets/examples/demo.svg)")
    _write(demo / "run.sh", executable=True)
    _write(demo / "src/python/main.py")
    _write(demo / "src/python/model.onnx")
    _write(demo / "src/python/run.log")
    _write(demo / "src/common/labels.txt")
    _write(demo / "src/cpp/main.cpp", MAIN)
    _write(demo / "src/cpp/CMakeLists.txt", DEMO_CMAKE + extra_cmake)
    _write(demo / "tests/python/test_demo.py")
    _write(demo / "tests/python/.env.local")
    _write(demo / "tests/cpp/test_demo.cpp", MAIN)
    _write(root / "assets/datasets/coco/sample.jpg")
    _write(root / "assets/datasets-test/coco/test.jpg")
    _write(
        root / "assets/datasets.txt",
        "assets/datasets/coco/sample.jpg\nassets/datasets-test/coco/test.jpg\n",
    )
    _write(root / "assets/datasets/coco/private.jpg")
    _write(root / "assets/datasets-test/coco/private.jpg")


def _build(root: Path) -> None:
    for command in (
        ["cmake", "-S", str(root), "-B", str(root / "build")],
        ["cmake", "--build", str(root / "build")],
    ):
        proc = subprocess.run(command, capture_output=True, text=True, check=False)
        assert proc.returncode == 0, proc.stdout + proc.stderr


def _run_package_apps(
    root: Path, extra_env: dict[str, str] | None = None, args: tuple[str, ...] = ()
) -> subprocess.CompletedProcess:
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("GITHUB_", "GIT_", "NEAT_APPS_")) and key != "BUILD_DIR"
    }
    env.update(
        {
            "NEAT_APPS_ARTIFACT_BRANCH_KEY": "contract",
            "GITHUB_SHA": APPS_SHA,
            **(extra_env or {}),
        }
    )
    return subprocess.run(
        ["bash", str(root / "scripts/ci/package-apps.sh"), *args],
        cwd=root,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )


def _package(
    root: Path,
    extra_env: dict[str, str] | None = None,
    runtime_archive: str = RUNTIME_ARCHIVE,
    args: tuple[str, ...] = (),
) -> dict[str, dict]:
    proc = _run_package_apps(root, extra_env, args)
    assert proc.returncode == 0, proc.stderr + proc.stdout
    archives = sorted(path.name for path in root.glob("neat-apps-*.tar.gz"))
    assert archives == sorted([runtime_archive, TESTS_ARCHIVE])
    validate = subprocess.run(
        ["bash", str(VALIDATE_RUNTIME), str(root / runtime_archive)],
        text=True,
        capture_output=True,
        check=False,
    )
    assert validate.returncode == 0, validate.stderr + validate.stdout
    contents = {}
    for name in archives:
        with tarfile.open(root / name, "r:gz") as tar:
            contents[name] = {
                member.name: (
                    member.type,
                    member.mode,
                    hashlib.sha256(tar.extractfile(member).read()).hexdigest()
                    if member.isfile()
                    else None,
                )
                for member in tar.getmembers()
            }
    with tarfile.open(root / runtime_archive, "r:gz") as tar:
        deps = {
            name: tar.extractfile(f"prebuilt-apps/deps/{name}").read().decode("utf-8")
            for name in ("neat-apps.json", "neat-core.json")
        }
    apps_metadata = {"neat-apps": {"ref": "contract", "spec": APPS_SHA}}
    assert json.loads(deps["neat-apps.json"]) == apps_metadata
    assert deps["neat-core.json"] == CORE_METADATA
    for name in archives:
        (root / name).unlink()
    return contents


@pytest.fixture(scope="module")
def built_repo(tmp_path_factory):
    root = tmp_path_factory.mktemp("built")
    _fake_repo(root)
    _build(root)
    return root


@pytest.fixture(scope="module")
def packaged(built_repo):
    return _package(built_repo)


def test_package_excludes_local_dataset_files(packaged):
    for archive in packaged.values():
        assert not any(name.endswith("/private.jpg") for name in archive)


def test_datasets_list_matches_tracked_samples():
    listed = (APPS_ROOT / "assets/datasets.txt").read_text(encoding="utf-8").splitlines()
    assert listed == sorted(set(listed))
    for rel in listed:
        assert (APPS_ROOT / rel).is_file(), f"missing listed sample: {rel}"
    tracked = subprocess.run(
        ["git", "-C", str(APPS_ROOT), "ls-files", "assets/datasets", "assets/datasets-test"],
        check=False,
        capture_output=True,
        text=True,
    )
    if tracked.returncode == 0 and tracked.stdout.strip():
        assert listed == sorted(tracked.stdout.splitlines())


def test_packaged_readme_links_to_the_graph_at_the_built_commit(packaged):
    graph = f"https://raw.githubusercontent.com/sima-neat/apps/{APPS_SHA}/portal/assets/examples/demo.svg"
    readme = packaged[RUNTIME_ARCHIVE][f"prebuilt-apps/{DEMO}/README.md"]
    assert readme[2] == hashlib.sha256(f"![Graph]({graph})".encode()).hexdigest()


def test_package_apps_ships_runtime_and_test_layout(packaged):
    runtime = packaged[RUNTIME_ARCHIVE]
    tests = packaged[TESTS_ARCHIVE]
    demo = f"prebuilt-apps/{DEMO}"
    for member in (
        f"{demo}/README.md",
        f"{demo}/run.sh",
        f"{demo}/src/python/main.py",
        f"{demo}/src/common/labels.txt",
        f"{demo}/src/cpp/main.cpp",
        f"{demo}/src/cpp/pre-built/demo",
        "prebuilt-apps/deps/neat-core.json",
        "prebuilt-apps/deps/neat-apps.json",
        "prebuilt-apps/scripts/get-example.sh",
        "prebuilt-apps/support/README.md",
        "prebuilt-apps/support/labels/coco80.txt",
        "prebuilt-apps/support/python/sima_examples/helpers.py",
        "prebuilt-apps/support/cpp/sima_examples/include/helpers.h",
        "prebuilt-apps/assets/datasets/coco/sample.jpg",
    ):
        assert member in runtime, member
    assert runtime[f"{demo}/src/cpp/pre-built/demo"][1] & stat.S_IXUSR
    for member in (
        f"{demo}/src/cpp/CMakeLists.txt",
        f"{demo}/src/python/model.onnx",
        f"{demo}/src/python/run.log",
        f"{demo}/tests/python/test_demo.py",
        "prebuilt-apps/support/cpp/CMakeLists.txt",
        "prebuilt-apps/support/cpp/sima_examples/testing/fixture.h",
        "prebuilt-apps/assets/datasets-test/coco/test.jpg",
    ):
        assert member not in runtime, member
    assert not [name for name in runtime if name.endswith(("_unit_test", "_e2e_test"))]
    test_demo = f"neat-apps-tests/{DEMO}/tests"
    for member in (
        f"{test_demo}/python/test_demo.py",
        f"{test_demo}/cpp/demo_unit_test",
        f"{test_demo}/cpp/demo_e2e_test",
        "neat-apps-tests/tests/test.sh",
        "neat-apps-tests/examples/conftest.py",
        "neat-apps-tests/deps/manifest.json",
        "neat-apps-tests/scripts/download_models.sh",
        "neat-apps-tests/assets/datasets-test/coco/test.jpg",
    ):
        assert member in tests, member
    assert not [name for name in tests if name.endswith("/.env.local")]


def test_package_apps_names_a_tag_build_after_the_tag(built_repo, packaged):
    tag_env = {"GITHUB_REF_TYPE": "tag", "GITHUB_REF_NAME": "v1.2.3"}

    tagged = _package(built_repo, tag_env, runtime_archive="neat-apps-contract-1.2.3.tar.gz")

    assert tagged["neat-apps-contract-1.2.3.tar.gz"] == packaged[RUNTIME_ARCHIVE]


@pytest.mark.parametrize(
    ("binary", "install_rule"),
    [
        # No install rule: the test bundle lacks the binary.
        ("demo_extra_test", ""),
        # Installed, but tests/test.sh runs only *_unit_test and *_e2e_test.
        (
            "demo_helper",
            'install(TARGETS demo_helper DESTINATION "${build_dir}/tests/cpp" COMPONENT tests)\n',
        ),
    ],
)
def test_package_apps_fails_on_a_test_binary_test_sh_cannot_run(tmp_path, binary, install_rule):
    _fake_repo(
        tmp_path,
        extra_cmake=(
            f"add_executable({binary} ../../tests/cpp/test_demo.cpp)\n"
            f"add_test(NAME demo.{binary} COMMAND {binary})\n" + install_rule
        ),
    )
    _build(tmp_path)

    proc = _run_package_apps(tmp_path)

    assert proc.returncode != 0
    assert binary in proc.stderr
    assert not list(tmp_path.glob("neat-apps-*.tar.gz"))


def test_package_apps_fails_without_a_build_dir(tmp_path):
    _fake_repo(tmp_path)

    proc = _run_package_apps(tmp_path, args=("--build-dir", "missing"))

    assert proc.returncode == 1
    assert not list(tmp_path.glob("neat-apps-*.tar.gz"))


def test_package_apps_rejects_a_build_dir_flag_without_a_value(tmp_path):
    _fake_repo(tmp_path)

    proc = _run_package_apps(tmp_path, args=("--build-dir",))

    assert proc.returncode == 1
    assert not list(tmp_path.glob("neat-apps-*.tar.gz"))
