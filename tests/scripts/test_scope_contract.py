"""Regression tests for the apps test-scope contract."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
import yaml

from tests.utils import test_scope
from tests.utils.test_scope import (
    load_scope,
    scoped_model_files,
    scoped_models,
    validate_scope,
)

APPS_ROOT = Path(__file__).resolve().parents[2]


def _write_example(root: Path) -> str:
    example_key = "classification/demo-example"
    readme = root / "examples" / example_key / "README.md"
    readme.parent.mkdir(parents=True, exist_ok=True)
    readme.write_text("# Demo Example\n", encoding="utf-8")
    return example_key


def _scope(example_key: str) -> dict:
    return {
        "examples": {
            example_key: {
                "models": {
                    "demo-model": {
                        "source": "modelzoo",
                        "name": "demo_model",
                        "file": "demo_model_mpk.tar.gz",
                    }
                },
                "unit": {"python": False, "cpp": True},
                "e2e": {
                    "python": {"enabled": False, "models": []},
                    "cpp": {"enabled": True, "models": ["demo-model"]},
                },
            }
        }
    }


def _scope_entry(example_key: str) -> dict:
    return _scope(example_key)["examples"][example_key]


def _write_cpp_tests(root: Path, example_key: str) -> None:
    tests_dir = root / "examples" / example_key / "tests" / "cpp"
    tests_dir.mkdir(parents=True)
    (tests_dir / "test_unit.cpp").write_text(
        "int main() { return 0; }\n", encoding="utf-8"
    )
    (tests_dir / "test_e2e.cpp").write_text(
        "int main() { return 0; }\n", encoding="utf-8"
    )


def _registry_scope(example_key: str) -> dict:
    scope = _scope(example_key)
    scope["examples"][example_key]["models"] = {
        "demo-model": {
            "source": "model-registry",
            "name": "demo-models",
            "ref": "main",
            "spec": "latest",
            "file": "demo-model.tar.gz",
        }
    }
    return scope


def _require_modern_bash() -> None:
    if (
        subprocess.run(
            ["bash", "-lc", "type mapfile"], capture_output=True, check=False
        ).returncode
        != 0
    ):
        pytest.skip("download_models.sh requires bash with mapfile support")


def _write_registry_scope_query(
    path: Path,
    rows: list[tuple[str, str]],
    ref: str = "main",
    variant: str = "",
    package: str = "",
    runtime_files: str = "",
) -> Path:
    query = path / "fake_scope_python"
    output = "".join(
        f"{model_id}\\tmodel-registry\\tdemo-models\\t\\t{file_name}\\t\\t\\t{ref}\\tlatest"
        f"\\t{variant}\\t{package}\\t{runtime_files}\\n"
        for model_id, file_name in rows
    )
    query.write_text(
        f"#!/usr/bin/env bash\nprintf '{output}'\n",
        encoding="utf-8",
    )
    query.chmod(0o755)
    return query


def _write_registry_cli(path: Path, installed_files: list[str]) -> tuple[Path, Path]:
    calls = path / "sima-cli-calls.txt"
    cli = path / "sima-cli"
    touch_commands = "".join(
        f'touch "$install_dir/{file_name}"\n' for file_name in installed_files
    )
    cli.write_text(
        "#!/usr/bin/env bash\n"
        'printf \'%s\\n\' "$*" >> "$NEAT_APPS_TEST_SIMA_CLI_CALLS"\n'
        'install_dir="${!#:?missing install directory}"\n'
        'mkdir -p "$install_dir"\n'
        f"{touch_commands}",
        encoding="utf-8",
    )
    cli.chmod(0o755)
    return cli, calls


def _write_registry_variant_cli(path: Path, downloaded_files: list[str]) -> tuple[Path, Path]:
    calls = path / "sima-cli-calls.txt"
    cli = path / "sima-cli"
    touch_commands = "".join(
        f'touch "$output/$model_id/$variant/{file_name}"\n' for file_name in downloaded_files
    )
    cli.write_text(
        "#!/usr/bin/env bash\n"
        'printf \'%s\\n\' "$*" >> "$NEAT_APPS_TEST_SIMA_CLI_CALLS"\n'
        "while [[ $# -gt 0 ]]; do\n"
        '  case "$1" in\n'
        '    --id) model_id="$2"; shift 2 ;;\n'
        '    --variant) variant="$2"; shift 2 ;;\n'
        '    --output) output="$2"; shift 2 ;;\n'
        "    *) shift ;;\n"
        "  esac\n"
        "done\n"
        'mkdir -p "$output/$model_id/$variant"\n'
        f"{touch_commands}",
        encoding="utf-8",
    )
    cli.chmod(0o755)
    return cli, calls


def _run_registry_download(
    models_dir: Path,
    query: Path,
    cli: Path,
    calls: Path,
    env_overrides: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            "bash",
            str(APPS_ROOT / "scripts" / "download_models.sh"),
            "--language",
            "python",
        ],
        cwd=APPS_ROOT,
        env={
            **os.environ,
            "MODELS_DIR": str(models_dir),
            "TEST_SCOPE_PYTHON_BIN": str(query),
            "SIMA_CLI_BIN": str(cli),
            "NEAT_APPS_TEST_SIMA_CLI_CALLS": str(calls),
            **(env_overrides or {}),
        },
        capture_output=True,
        text=True,
        check=False,
    )


def test_validate_scope_accepts_cpp_source_tests(tmp_path):
    example_key = _write_example(tmp_path)
    _write_cpp_tests(tmp_path, example_key)

    assert validate_scope(_scope(example_key), tmp_path) == []


def test_load_scope_discovers_per_example_scope_files(tmp_path):
    example_key = _write_example(tmp_path)
    _write_cpp_tests(tmp_path, example_key)
    scope_file = tmp_path / "examples" / example_key / "tests" / "test-scope.yaml"
    scope_file.write_text(yaml.safe_dump(_scope_entry(example_key)), encoding="utf-8")

    scope = load_scope(tmp_path / "examples", tmp_path)

    assert scope == _scope(example_key)
    assert validate_scope(scope, tmp_path) == []


def test_load_scope_accepts_single_per_example_scope_file(tmp_path):
    example_key = _write_example(tmp_path)
    _write_cpp_tests(tmp_path, example_key)
    scope_file = tmp_path / "examples" / example_key / "tests" / "test-scope.yaml"
    scope_file.write_text(yaml.safe_dump(_scope_entry(example_key)), encoding="utf-8")

    scope = load_scope(scope_file, tmp_path)

    assert scope == _scope(example_key)
    assert validate_scope(scope, tmp_path) == []


def test_validate_scope_accepts_cpp_packaged_test_binaries(tmp_path):
    example_key = _write_example(tmp_path)
    tests_dir = tmp_path / "examples" / example_key / "tests" / "cpp"
    tests_dir.mkdir(parents=True)
    (tests_dir / "demo-example_unit_test").write_text("", encoding="utf-8")
    (tests_dir / "demo-example_e2e_test").write_text("", encoding="utf-8")

    assert validate_scope(_scope(example_key), tmp_path) == []


def test_validate_scope_accepts_cpp_packaged_binary_dir_tests(tmp_path):
    example_key = _write_example(tmp_path)
    tests_dir = (
        tmp_path / "examples" / "classification" / "demo-example_cpp" / "tests" / "cpp"
    )
    tests_dir.mkdir(parents=True)
    (tests_dir / "demo-example_unit_test").write_text("", encoding="utf-8")
    (tests_dir / "demo-example_e2e_test").write_text("", encoding="utf-8")

    assert validate_scope(_scope(example_key), tmp_path) == []


def test_validate_scope_rejects_enabled_cpp_test_without_artifact(tmp_path):
    example_key = _write_example(tmp_path)

    errors = validate_scope(_scope(example_key), tmp_path)

    assert errors == [
        (
            "classification/demo-example: cpp e2e is enabled but no test artifact exists; "
            "expected one of: examples/classification/demo-example/tests/cpp/test_e2e.cpp, "
            "examples/classification/demo-example/tests/cpp/demo-example_e2e_test, "
            "examples/classification/demo-example_cpp/tests/cpp/demo-example_e2e_test"
        ),
        (
            "classification/demo-example: cpp unit is enabled but no test artifact exists; "
            "expected one of: examples/classification/demo-example/tests/cpp/test_unit.cpp, "
            "examples/classification/demo-example/tests/cpp/demo-example_unit_test, "
            "examples/classification/demo-example_cpp/tests/cpp/demo-example_unit_test"
        ),
    ]


def test_scoped_model_files_returns_selected_model_file():
    example_key = "classification/demo-example"

    assert scoped_model_files(_scope(example_key), "cpp", "e2e") == [
        (example_key, "demo_model_mpk.tar.gz")
    ]


def test_scoped_models_keeps_per_example_model_id_local():
    def entry(file_name: str) -> dict:
        return {
            "models": {
                "default": {
                    "source": "modelzoo",
                    "name": file_name.removesuffix("_mpk.tar.gz"),
                    "file": file_name,
                }
            },
            "unit": {"python": False, "cpp": False},
            "e2e": {
                "python": {"enabled": False, "models": []},
                "cpp": {"enabled": True, "models": ["default"]},
            },
        }

    scope = {
        "examples": {
            "classification/first-example": entry("first_model_mpk.tar.gz"),
            "classification/second-example": entry("second_model_mpk.tar.gz"),
        }
    }

    assert [model["file"] for _, model in scoped_models(scope, ["cpp"], "e2e")] == [
        "first_model_mpk.tar.gz",
        "second_model_mpk.tar.gz",
    ]


def test_validate_scope_accepts_model_registry_source(tmp_path):
    example_key = _write_example(tmp_path)
    _write_cpp_tests(tmp_path, example_key)

    assert validate_scope(_registry_scope(example_key), tmp_path) == []


@pytest.mark.parametrize("missing_field", ["name", "ref", "spec", "file"])
def test_validate_scope_requires_model_registry_fields(tmp_path, missing_field):
    example_key = _write_example(tmp_path)
    _write_cpp_tests(tmp_path, example_key)
    scope = _registry_scope(example_key)
    scope["examples"][example_key]["models"]["demo-model"][missing_field] = " "

    errors = validate_scope(scope, tmp_path)

    assert (
        f"{example_key}: model-registry model demo-model needs {missing_field}"
        in errors
    )


@pytest.mark.parametrize(
    "file_name",
    ["..", "../outside.tar.gz", "/tmp/outside.tar.gz", "nested/model.tar.gz"],
)
def test_validate_scope_rejects_model_registry_file_paths(tmp_path, file_name):
    example_key = _write_example(tmp_path)
    _write_cpp_tests(tmp_path, example_key)
    scope = _registry_scope(example_key)
    scope["examples"][example_key]["models"]["demo-model"]["file"] = file_name

    errors = validate_scope(scope, tmp_path)

    assert (
        f"{example_key}: model-registry model demo-model file must be a filename "
        "without directory components"
    ) in errors


def test_validate_scope_rejects_registry_destination_conflicts(tmp_path):
    example_key = _write_example(tmp_path)
    _write_cpp_tests(tmp_path, example_key)
    scope = _registry_scope(example_key)
    entry = scope["examples"][example_key]
    entry["models"]["other-model"] = {
        "source": "model-registry",
        "name": "other-models",
        "ref": "release",
        "spec": "latest",
        "file": "demo-model.tar.gz",
    }
    entry["e2e"]["cpp"]["models"].append("other-model")

    errors = validate_scope(scope, tmp_path)

    assert (
        f"{example_key}: model other-model conflicts with {example_key}: model "
        "demo-model: model-registry file 'demo-model.tar.gz' maps to different "
        "name/ref/spec"
    ) in errors


def test_validate_scope_requires_latest_spec_for_registry_variant(tmp_path):
    example_key = _write_example(tmp_path)
    _write_cpp_tests(tmp_path, example_key)
    scope = _registry_scope(example_key)
    model = scope["examples"][example_key]["models"]["demo-model"]
    model["variant"] = "modalix_bf16"

    assert validate_scope(scope, tmp_path) == []

    model["spec"] = "0123abcd"

    assert (
        f"{example_key}: model-registry model demo-model with a variant downloads the "
        "latest artifact; set spec: latest"
    ) in validate_scope(scope, tmp_path)


def test_validate_scope_allows_shared_destination_for_same_registry_resource(tmp_path):
    example_key = _write_example(tmp_path)
    _write_cpp_tests(tmp_path, example_key)
    scope = _registry_scope(example_key)
    entry = scope["examples"][example_key]
    entry["models"]["model-alias"] = dict(entry["models"]["demo-model"])
    entry["e2e"]["cpp"]["models"].append("model-alias")

    assert validate_scope(scope, tmp_path) == []


def test_models_command_exports_model_registry_ref_and_spec(monkeypatch, capsys):
    example_key = "classification/demo-example"
    scope = _registry_scope(example_key)
    monkeypatch.setattr(test_scope, "load_scope", lambda *_: scope)
    monkeypatch.setattr(test_scope, "validate_scope", lambda *_: [])
    monkeypatch.setattr(
        sys,
        "argv",
        ["test_scope.py", "models", "--kind", "e2e", "--language", "cpp"],
    )

    assert test_scope.main() == 0
    assert capsys.readouterr().out.rstrip("\n").split("\t") == [
        "demo-model",
        "model-registry",
        "demo-models",
        "",
        "demo-model.tar.gz",
        "",
        "",
        "main",
        "latest",
        "",
        "",
        "",
    ]


def test_download_models_fails_when_scope_resolution_fails(tmp_path):
    bad_scope = tmp_path / "bad-scope.yaml"
    bad_scope.write_text("examples: []\n", encoding="utf-8")

    result = subprocess.run(
        [
            "bash",
            str(APPS_ROOT / "scripts" / "download_models.sh"),
            "--scope-file",
            str(bad_scope),
            "--language",
            "python",
        ],
        cwd=APPS_ROOT,
        env={
            **os.environ,
            "MODELS_DIR": str(tmp_path / "models"),
            "TEST_SCOPE_PYTHON_BIN": sys.executable,
        },
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode != 0
    assert "failed to resolve scoped models" in result.stderr
    assert "No scoped models are required" not in result.stdout


def test_models_command_selects_the_named_model():
    example = "examples/object-detection/yolo26-object-detector/tests/test-scope.yaml"
    entry = yaml.safe_load((APPS_ROOT / example).read_text(encoding="utf-8"))
    key = next(iter(entry["models"]))
    command = [sys.executable, "tests/utils/test_scope.py", "--scope-file", example, "models"]
    command += ["--language", "python", "--model"]
    for model, code in ((key, 0), ("no-such-model", 1)):
        result = subprocess.run(
            [*command, model], cwd=APPS_ROOT, capture_output=True, text=True, check=False
        )
        assert result.returncode == code, result.stderr
        rows = [line.split("\t")[0] for line in result.stdout.splitlines()]
        assert rows == ([key] if code == 0 else [])
    assert "no-such-model" in result.stderr


def test_download_models_preserves_empty_url_model_name(tmp_path):
    _require_modern_bash()

    fake_scope_python = tmp_path / "fake_scope_python"
    fake_scope_python.write_text(
        "#!/usr/bin/env bash\n"
        "printf 'url-demo\\turl\\t\\thttps://example.test/demo-file.tar.gz\\tdemo-file.tar.gz\\t\\t\\n'\n",
        encoding="utf-8",
    )
    fake_scope_python.chmod(0o755)
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    (models_dir / "demo-file.tar.gz").write_text(
        "already downloaded\n", encoding="utf-8"
    )

    result = subprocess.run(
        [
            "bash",
            str(APPS_ROOT / "scripts" / "download_models.sh"),
            "--language",
            "python",
        ],
        cwd=APPS_ROOT,
        env={
            **os.environ,
            "MODELS_DIR": str(models_dir),
            "TEST_SCOPE_PYTHON_BIN": str(fake_scope_python),
        },
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "[skip] url-demo already exists" in result.stdout


def test_download_models_expands_modelzoo_version_placeholder(tmp_path):
    _require_modern_bash()

    fake_scope_python = tmp_path / "fake_scope_python"
    fake_scope_python.write_text(
        "#!/usr/bin/env bash\n"
        "printf 'url-demo\\turl\\t\\thttps://example.test/SDK{modelzoo_version}/demo-file.tar.gz\\tdemo-file.tar.gz\\t\\t\\n'\n",
        encoding="utf-8",
    )
    fake_scope_python.chmod(0o755)

    sima_cli_args = tmp_path / "sima-cli-args.txt"
    fake_sima_cli = tmp_path / "sima-cli"
    fake_sima_cli.write_text(
        "#!/usr/bin/env bash\n"
        'printf \'%s\\n\' "$*" > "$NEAT_APPS_TEST_SIMA_CLI_ARGS"\n'
        "touch demo-file.tar.gz\n",
        encoding="utf-8",
    )
    fake_sima_cli.chmod(0o755)

    result = subprocess.run(
        [
            "bash",
            str(APPS_ROOT / "scripts" / "download_models.sh"),
            "--language",
            "python",
        ],
        cwd=APPS_ROOT,
        env={
            **os.environ,
            "MODELS_DIR": str(tmp_path / "models"),
            "TEST_SCOPE_PYTHON_BIN": str(fake_scope_python),
            "SIMA_CLI_BIN": str(fake_sima_cli),
            "NEAT_APPS_MODELZOO_VERSION": "2.1.1",
            "NEAT_APPS_TEST_SIMA_CLI_ARGS": str(sima_cli_args),
        },
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "https://example.test/SDK2.1.1/demo-file.tar.gz" in sima_cli_args.read_text(
        encoding="utf-8"
    )


def test_download_models_rejects_unknown_url_placeholder(tmp_path):
    _require_modern_bash()

    fake_scope_python = tmp_path / "fake_scope_python"
    fake_scope_python.write_text(
        "#!/usr/bin/env bash\n"
        "printf 'url-demo\\turl\\t\\thttps://example.test/SDK{platform_version}/demo-file.tar.gz\\tdemo-file.tar.gz\\t\\t\\n'\n",
        encoding="utf-8",
    )
    fake_scope_python.chmod(0o755)

    fake_sima_cli = tmp_path / "sima-cli"
    fake_sima_cli.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    fake_sima_cli.chmod(0o755)

    result = subprocess.run(
        [
            "bash",
            str(APPS_ROOT / "scripts" / "download_models.sh"),
            "--language",
            "python",
        ],
        cwd=APPS_ROOT,
        env={
            **os.environ,
            "MODELS_DIR": str(tmp_path / "models"),
            "TEST_SCOPE_PYTHON_BIN": str(fake_scope_python),
            "SIMA_CLI_BIN": str(fake_sima_cli),
            "NEAT_APPS_MODELZOO_VERSION": "2.1.1",
        },
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode != 0
    assert "unsupported URL placeholder" in result.stderr


def test_download_models_installs_registry_resource_once_for_multiple_files(tmp_path):
    _require_modern_bash()
    query = _write_registry_scope_query(
        tmp_path,
        [("first", "first.tar.gz"), ("second", "second.tar.gz")],
    )
    cli, calls = _write_registry_cli(tmp_path, ["first.tar.gz", "second.tar.gz"])
    models_dir = tmp_path / "models"

    result = _run_registry_download(models_dir, query, cli, calls)

    assert result.returncode == 0, result.stderr
    call_lines = calls.read_text(encoding="utf-8").splitlines()
    assert len(call_lines) == 1
    assert call_lines[0].split()[:4] == [
        "neat",
        "install",
        "models/demo-models@main:latest",
        "--install-dir",
    ]
    assert len(call_lines[0].split()) == 5
    assert (models_dir / "first.tar.gz").is_file()
    assert (models_dir / "second.tar.gz").is_file()


def test_download_models_uses_staging_registry_for_non_main_ref(tmp_path):
    _require_modern_bash()
    query = _write_registry_scope_query(
        tmp_path,
        [("demo", "demo.tar.gz")],
        ref="codex/model-branch",
    )
    cli, calls = _write_registry_cli(tmp_path, ["demo.tar.gz"])

    result = _run_registry_download(tmp_path / "models", query, cli, calls)

    assert result.returncode == 0, result.stderr
    assert calls.read_text(encoding="utf-8").split()[:5] == [
        "neat",
        "install",
        "--stg",
        "models/demo-models@codex/model-branch:latest",
        "--install-dir",
    ]


def test_download_models_fetches_one_registry_variant(tmp_path):
    _require_modern_bash()
    query = _write_registry_scope_query(
        tmp_path,
        [("demo", "demo_modalix_bf16_mpk.tar.gz")],
        ref="feat/model-branch",
        variant="modalix_bf16",
    )
    cli, calls = _write_registry_variant_cli(tmp_path, ["demo_modalix_bf16_mpk.tar.gz"])
    models_dir = tmp_path / "models"

    result = _run_registry_download(models_dir, query, cli, calls)

    assert result.returncode == 0, result.stderr
    command = calls.read_text(encoding="utf-8").split()
    assert command[:10] == [
        "models",
        "download",
        "--stg",
        "--id",
        "demo-models",
        "--variant",
        "modalix_bf16",
        "--branch",
        "feat/model-branch",
        "--output",
    ]
    assert command[11:] == ["--json"]
    assert (models_dir / "demo_modalix_bf16_mpk.tar.gz").is_file()
    assert list(models_dir.glob("*.tmp.*")) == []

    repeated = _run_registry_download(models_dir, query, cli, calls)

    assert repeated.returncode == 0, repeated.stderr
    assert "[skip] demo already exists" in repeated.stdout
    assert len(calls.read_text(encoding="utf-8").splitlines()) == 1


def test_download_models_unwraps_a_registry_model_package(tmp_path):
    _require_modern_bash()
    query = _write_registry_scope_query(
        tmp_path,
        [("demo", "demo_modalix_bf16_mpk.tar.gz")],
        ref="feat/model-branch",
        variant="modalix_bf16",
    )
    package = tmp_path / "demo_modalix_bf16_default.zip"
    with zipfile.ZipFile(package, "w") as archive:
        archive.writestr("demo-models/manifest.json", "{}")
        archive.writestr("demo-models/components/model/demo_modalix_bf16_mpk.tar.gz", b"mpk")
    cli, calls = _write_registry_variant_cli(tmp_path, [])
    cli.write_text(
        cli.read_text(encoding="utf-8")
        + f'cp "{package}" "$output/$model_id/$variant/"\n',
        encoding="utf-8",
    )
    models_dir = tmp_path / "models"

    result = _run_registry_download(models_dir, query, cli, calls)

    assert result.returncode == 0, result.stderr
    assert (models_dir / "demo_modalix_bf16_mpk.tar.gz").read_bytes() == b"mpk"
    assert list(models_dir.glob("*.tmp.*")) == []


def test_download_models_rejects_a_corrupt_registry_model_package(tmp_path):
    _require_modern_bash()
    query = _write_registry_scope_query(
        tmp_path,
        [("demo", "demo_modalix_bf16_mpk.tar.gz")],
        ref="feat/model-branch",
        variant="modalix_bf16",
    )
    package = tmp_path / "demo_modalix_bf16_default.zip"
    payload = b"unique model payload"
    with zipfile.ZipFile(package, "w") as archive:
        archive.writestr("demo-models/components/model/demo_modalix_bf16_mpk.tar.gz", payload)
    damaged = bytearray(package.read_bytes())
    payload_offset = damaged.index(payload)
    damaged[payload_offset] ^= 0xFF
    package.write_bytes(damaged)
    cli, calls = _write_registry_variant_cli(tmp_path, [])
    cli.write_text(
        cli.read_text(encoding="utf-8")
        + f'cp "{package}" "$output/$model_id/$variant/"\n',
        encoding="utf-8",
    )
    models_dir = tmp_path / "models"

    result = _run_registry_download(models_dir, query, cli, calls)

    assert result.returncode != 0
    assert "requested file demo_modalix_bf16_mpk.tar.gz was not downloaded" in result.stderr
    assert not (models_dir / "demo_modalix_bf16_mpk.tar.gz").exists()
    assert list(models_dir.glob("*.tmp.*")) == []


@pytest.mark.parametrize("matching_members", [0, 2], ids=["missing", "ambiguous"])
def test_download_models_rejects_an_invalid_registry_model_package_layout(
    tmp_path, matching_members
):
    _require_modern_bash()
    expected = "demo_modalix_bf16_mpk.tar.gz"
    query = _write_registry_scope_query(
        tmp_path,
        [("demo", expected)],
        ref="feat/model-branch",
        variant="modalix_bf16",
    )
    package = tmp_path / "demo_modalix_bf16_default.zip"
    with zipfile.ZipFile(package, "w") as archive:
        archive.writestr("manifest.json", "{}")
        for index in range(matching_members):
            archive.writestr(f"component-{index}/{expected}", b"mpk")
    cli, calls = _write_registry_variant_cli(tmp_path, [])
    cli.write_text(
        cli.read_text(encoding="utf-8")
        + f'cp "{package}" "$output/$model_id/$variant/"\n',
        encoding="utf-8",
    )
    models_dir = tmp_path / "models"

    result = _run_registry_download(models_dir, query, cli, calls)

    assert result.returncode != 0
    assert f"expected one {expected}" in result.stderr
    assert not (models_dir / expected).exists()
    assert list(models_dir.glob("*.tmp.*")) == []


def test_download_models_reports_missing_registry_variant_file(tmp_path):
    _require_modern_bash()
    query = _write_registry_scope_query(
        tmp_path, [("demo", "demo.tar.gz")], variant="modalix_bf16"
    )
    cli, calls = _write_registry_variant_cli(tmp_path, ["other.tar.gz"])
    models_dir = tmp_path / "models"

    result = _run_registry_download(models_dir, query, cli, calls)

    assert result.returncode != 0
    assert "demo: requested file demo.tar.gz was not downloaded" in result.stderr
    assert not (models_dir / "demo.tar.gz").exists()


def test_download_models_skips_complete_registry_resource(tmp_path):
    _require_modern_bash()
    query = _write_registry_scope_query(
        tmp_path,
        [("first", "first.tar.gz"), ("second", "second.tar.gz")],
    )
    cli, calls = _write_registry_cli(tmp_path, [])
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    (models_dir / "first.tar.gz").touch()
    (models_dir / "second.tar.gz").touch()

    result = _run_registry_download(models_dir, query, cli, calls)

    assert result.returncode == 0, result.stderr
    assert not calls.exists()
    assert "[skip] first already exists" in result.stdout
    assert "[skip] second already exists" in result.stdout


def test_download_models_reports_missing_registry_file(tmp_path):
    _require_modern_bash()
    query = _write_registry_scope_query(
        tmp_path,
        [("first", "first.tar.gz"), ("second", "second.tar.gz")],
    )
    cli, calls = _write_registry_cli(tmp_path, ["first.tar.gz"])

    result = _run_registry_download(tmp_path / "models", query, cli, calls)

    assert result.returncode != 0
    assert (
        "second: requested file second.tar.gz was not installed by "
        "models/demo-models@main:latest"
    ) in result.stderr


def test_download_models_rejects_unsafe_registry_file(tmp_path):
    _require_modern_bash()
    query = _write_registry_scope_query(tmp_path, [("demo", "../outside.tar.gz")])
    cli, calls = _write_registry_cli(tmp_path, ["../outside.tar.gz"])
    outside = tmp_path / "outside.tar.gz"
    outside.write_text("keep", encoding="utf-8")

    result = _run_registry_download(tmp_path / "models", query, cli, calls)

    assert result.returncode != 0
    assert "demo has unsafe model-registry file: ../outside.tar.gz" in result.stderr
    assert outside.read_text(encoding="utf-8") == "keep"
    assert not calls.exists()


def test_download_models_stops_when_registry_temp_directory_fails(tmp_path):
    _require_modern_bash()
    query = _write_registry_scope_query(tmp_path, [("demo", "demo.tar.gz")])
    cli, calls = _write_registry_cli(tmp_path, ["demo.tar.gz"])
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_mktemp = fake_bin / "mktemp"
    fake_mktemp.write_text("#!/usr/bin/env bash\nexit 1\n", encoding="utf-8")
    fake_mktemp.chmod(0o755)

    result = _run_registry_download(
        tmp_path / "models",
        query,
        cli,
        calls,
        {"PATH": f"{fake_bin}:{os.environ['PATH']}"},
    )

    assert result.returncode != 0
    assert "failed to create temporary directory" in result.stderr
    assert not calls.exists()


def test_download_models_retries_after_failed_registry_copy(tmp_path):
    _require_modern_bash()
    query = _write_registry_scope_query(tmp_path, [("demo", "demo.tar.gz")])
    cli, calls = _write_registry_cli(tmp_path, ["demo.tar.gz"])
    models_dir = tmp_path / "models"
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_cp = fake_bin / "cp"
    fake_cp.write_text(
        "#!/usr/bin/env bash\n"
        'for argument in "$@"; do destination="$argument"; done\n'
        "printf 'partial' > \"$destination\"\n"
        "exit 1\n",
        encoding="utf-8",
    )
    fake_cp.chmod(0o755)

    failed = _run_registry_download(
        models_dir,
        query,
        cli,
        calls,
        {"PATH": f"{fake_bin}:{os.environ['PATH']}"},
    )

    assert failed.returncode != 0
    assert not (models_dir / "demo.tar.gz").exists()
    assert list(models_dir.glob("demo.tar.gz.tmp.*")) == []

    retried = _run_registry_download(models_dir, query, cli, calls)

    assert retried.returncode == 0, retried.stderr
    assert (models_dir / "demo.tar.gz").is_file()
    assert len(calls.read_text(encoding="utf-8").splitlines()) == 2


@pytest.mark.parametrize(
    ("manifest_json", "expected_version"),
    [
        ('{"platform-version": "2.1.3", "modelzoo-version": "2.1.2"}\n', "2.1.2"),
        ('{"platform-version": "2.1.1"}\n', "2.1.1"),
    ],
    ids=["modelzoo-version-wins", "platform-version-fallback"],
)
def test_download_models_resolves_modelzoo_version_from_manifest(
    tmp_path, manifest_json, expected_version
):
    _require_modern_bash()

    root = tmp_path / "apps"
    script = root / "scripts" / "download_models.sh"
    manifest = root / "deps" / "manifest.json"
    script.parent.mkdir(parents=True)
    manifest.parent.mkdir(parents=True)
    script.write_text(
        (APPS_ROOT / "scripts" / "download_models.sh").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    script.chmod(0o755)
    manifest.write_text(manifest_json, encoding="utf-8")

    sima_cli_args = tmp_path / "sima-cli-args.txt"
    fake_sima_cli = tmp_path / "sima-cli"
    fake_sima_cli.write_text(
        "#!/usr/bin/env bash\n"
        'printf \'%s\\n\' "$*" > "$NEAT_APPS_TEST_SIMA_CLI_ARGS"\n',
        encoding="utf-8",
    )
    fake_sima_cli.chmod(0o755)

    result = subprocess.run(
        ["bash", str(script), "resnet_50"],
        cwd=root,
        env={
            **os.environ,
            "MODELS_DIR": str(tmp_path / "models"),
            "PYTHON_TEST_BIN": sys.executable,
            "SIMA_CLI_BIN": str(fake_sima_cli),
            "NEAT_APPS_TEST_SIMA_CLI_ARGS": str(sima_cli_args),
        },
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert sima_cli_args.read_text(encoding="utf-8").strip() == (
        f"modelzoo -v {expected_version} get resnet_50"
    )


def _scope_with_variants(example_key: str) -> dict:
    scope = _scope(example_key)
    entry = scope["examples"][example_key]
    entry["models"]["small-model"] = {
        "source": "modelzoo",
        "name": "small_model",
        "file": "small_model_mpk.tar.gz",
    }
    entry["e2e"]["cpp"]["variants"] = ["small-model"]
    return scope


def test_scoped_model_files_add_variants_only_when_asked(monkeypatch):
    example_key = "classification/demo-example"
    scope = _scope_with_variants(example_key)

    monkeypatch.delenv(test_scope.MODEL_VARIANTS_ENV, raising=False)
    assert scoped_model_files(scope, "cpp", "e2e") == [(example_key, "demo_model_mpk.tar.gz")]

    monkeypatch.setenv(test_scope.MODEL_VARIANTS_ENV, "1")
    assert scoped_model_files(scope, "cpp", "e2e") == [
        (example_key, "demo_model_mpk.tar.gz"),
        (example_key, "small_model_mpk.tar.gz"),
    ]


def test_scoped_models_download_variants_only_when_asked(monkeypatch):
    scope = _scope_with_variants("classification/demo-example")

    monkeypatch.delenv(test_scope.MODEL_VARIANTS_ENV, raising=False)
    assert [m["file"] for _, m in scoped_models(scope, ["cpp"], "e2e")] == ["demo_model_mpk.tar.gz"]

    monkeypatch.setenv(test_scope.MODEL_VARIANTS_ENV, "1")
    assert [m["file"] for _, m in scoped_models(scope, ["cpp"], "e2e")] == [
        "demo_model_mpk.tar.gz",
        "small_model_mpk.tar.gz",
    ]


def test_validate_scope_checks_variants(tmp_path):
    example_key = _write_example(tmp_path)
    _write_cpp_tests(tmp_path, example_key)
    scope = _scope_with_variants(example_key)
    assert validate_scope(scope, tmp_path) == []

    scope["examples"][example_key]["e2e"]["cpp"]["variants"] = ["missing-model", "demo-model"]
    assert validate_scope(scope, tmp_path) == [
        f"{example_key}: e2e.cpp variants reference undefined model missing-model",
        f"{example_key}: e2e.cpp variant demo-model is already in models",
    ]



def _write_failing_registry_variant_cli(path: Path, failures: int) -> tuple[Path, Path]:
    cli, calls = _write_registry_variant_cli(path, ["demo_w8a8_mpk.tar.gz"])
    body = cli.read_text(encoding="utf-8").splitlines(keepends=True)
    guard = (
        f'if [[ "$(wc -l < "$NEAT_APPS_TEST_SIMA_CLI_CALLS")" -le {failures} ]]; then\n'
        '  echo \'{"error": "licence rejected"}\'; exit 1\n'
        "fi\n"
    )
    cli.write_text("".join(body[:2]) + guard + "".join(body[2:]), encoding="utf-8")
    return cli, calls


def test_download_models_retries_a_rejected_registry_download(tmp_path):
    _require_modern_bash()
    query = _write_registry_scope_query(
        tmp_path, [("demo", "demo_w8a8_mpk.tar.gz")], ref="main", variant="w8a8"
    )
    cli, calls = _write_failing_registry_variant_cli(tmp_path, failures=1)
    models_dir = tmp_path / "models"

    result = _run_registry_download(
        models_dir, query, cli, calls, {"SIMANEAT_APPS_MODEL_DOWNLOAD_RETRY_WAIT": "0"}
    )

    assert result.returncode == 0, result.stderr
    assert "[retry]" in result.stderr
    assert len(calls.read_text(encoding="utf-8").splitlines()) == 2
    assert (models_dir / "demo_w8a8_mpk.tar.gz").is_file()


def test_download_models_stops_after_four_registry_attempts(tmp_path):
    _require_modern_bash()
    query = _write_registry_scope_query(
        tmp_path, [("demo", "demo_w8a8_mpk.tar.gz")], ref="main", variant="w8a8"
    )
    cli, calls = _write_failing_registry_variant_cli(tmp_path, failures=99)

    result = _run_registry_download(
        tmp_path / "models", query, cli, calls, {"SIMANEAT_APPS_MODEL_DOWNLOAD_RETRY_WAIT": "0"}
    )

    assert result.returncode != 0
    assert "[error] failed to download model" in result.stderr
    assert "licence rejected" in result.stderr
    assert len(calls.read_text(encoding="utf-8").splitlines()) == 4


def test_pcie_scope_enables_only_the_cpp_e2e_suites_that_need_a_card():
    suites = {"unit": {"cpp": True, "python": True}}
    scope = {
        "examples": {
            "a/card": {**suites, "e2e": {"cpp": {"enabled": True, "requires_pcie_card": True},
                                         "python": {"enabled": True}}},
            "a/devkit": {**suites, "e2e": {"cpp": {"enabled": True}, "python": {"enabled": True}}},
        }
    }
    selected = test_scope.pcie_scope(scope)
    assert test_scope.enabled_examples(selected, "cpp", "e2e") == ["a/card"]
    for language in ("cpp", "python"):
        assert test_scope.enabled_examples(selected, language, "unit") == []
    assert test_scope.enabled_examples(selected, "python", "e2e") == []


def test_one_examples_scope_file_selects_only_its_tests():
    scope_file = APPS_ROOT / "examples/tracking/multi-stream-tracker/tests/test-scope.yaml"
    command = [sys.executable, str(APPS_ROOT / "tests/utils/test_scope.py")]
    command += ["--scope-file", str(scope_file), "ctest-regex", "--kind", "unit"]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == r"^(multi\-stream\-tracker\.unit|multi\-stream\-tracker\.requires_rtsp)$"


@pytest.mark.parametrize(
    ("arguments", "cpp", "python"),
    [
        (["speech-transcriber"], False, True),  # Python only
        (["speech-transcriber", "--cpp"], True, False),
        (["pcie-high-density-multi-stream-object-detector"], True, False),  # C++ only
        (["multi-stream-tracker"], True, True),
    ],
)
def test_one_example_runs_only_the_languages_it_has(tmp_path, arguments, cpp, python):
    # The fake interpreter passes every test, and without a build no C++ test runs.
    interpreter = tmp_path / "python"
    interpreter.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    interpreter.chmod(0o755)
    environment = {
        **os.environ,
        "PYTHON_TEST_BIN": str(interpreter),
        "TEST_SCOPE_PYTHON_BIN": sys.executable,
    }
    environment.pop("SIMANEAT_APPS_TEST_SCOPE_FILE", None)
    command = ["bash", str(APPS_ROOT / "tests/test.sh"), "--unit", "--build-dir", str(tmp_path / "no")]
    result = subprocess.run(
        [*command, "--example", *arguments],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert ("packaged C++ unit tests" in result.stdout) is cpp, result.stdout + result.stderr
    assert ("Python UNIT tests" in result.stdout) is python, result.stdout + result.stderr


def _package_scope(example_key: str, **fields) -> dict:
    scope = _registry_scope(example_key)
    scope["examples"][example_key]["models"]["demo-model"].update(
        {"variant": "w8a16", "package": True, **fields}
    )
    return scope


def test_validate_scope_accepts_a_whole_package_with_a_variant(tmp_path):
    example_key = _write_example(tmp_path)
    _write_cpp_tests(tmp_path, example_key)

    assert validate_scope(_package_scope(example_key), tmp_path) == []


def test_validate_scope_requires_a_variant_for_a_whole_package(tmp_path):
    example_key = _write_example(tmp_path)
    _write_cpp_tests(tmp_path, example_key)
    scope = _package_scope(example_key)
    del scope["examples"][example_key]["models"]["demo-model"]["variant"]

    assert (
        f"{example_key}: model-registry model demo-model with package: true needs variant, "
        "because a whole package is one build variant"
    ) in validate_scope(scope, tmp_path)


def test_validate_scope_rejects_a_non_boolean_package(tmp_path):
    example_key = _write_example(tmp_path)
    _write_cpp_tests(tmp_path, example_key)

    assert (
        f"{example_key}: model-registry model demo-model package must be boolean"
    ) in validate_scope(_package_scope(example_key, package="yes"), tmp_path)


def test_a_whole_package_lands_under_its_name_and_variant():
    example_key = "classification/demo-example"
    scope = _package_scope(example_key)
    model = scope["examples"][example_key]["models"]["demo-model"]

    assert test_scope.model_destination(model) == "demo-models/w8a16/demo-model.tar.gz"
    assert scoped_model_files(scope, "cpp", "e2e") == [
        (example_key, "demo-models/w8a16/demo-model.tar.gz")
    ]
    # The TSV row the downloader reads carries the flag as the word true.
    fields = dict(zip(test_scope.MODEL_FIELDS, test_scope.model_fields(model)))
    assert fields["package"] == "true"


def test_validate_scope_allows_two_packages_that_share_a_file_name(tmp_path):
    # Two LLiMa folders each hold a manifest.json; their destinations differ by name.
    example_key = _write_example(tmp_path)
    _write_cpp_tests(tmp_path, example_key)
    scope = _package_scope(example_key, file="manifest.json")
    entry = scope["examples"][example_key]
    entry["models"]["other-model"] = dict(entry["models"]["demo-model"], name="other-models")
    entry["e2e"]["cpp"]["models"].append("other-model")

    assert validate_scope(scope, tmp_path) == []


def test_validate_scope_accepts_a_whole_package_with_runtime_files(tmp_path):
    example_key = _write_example(tmp_path)
    _write_cpp_tests(tmp_path, example_key)
    scope = _package_scope(example_key, runtime_files=["model/runtime_config.json"])
    model = scope["examples"][example_key]["models"]["demo-model"]

    assert validate_scope(scope, tmp_path) == []
    # The TSV row the downloader reads carries the list as one comma-separated field.
    fields = dict(zip(test_scope.MODEL_FIELDS, test_scope.model_fields(model)))
    assert fields["runtime_files"] == "model/runtime_config.json"


@pytest.mark.parametrize("model_kind", ["registry-flat-file", "modelzoo"])
def test_validate_scope_requires_a_whole_package_for_runtime_files(tmp_path, model_kind):
    example_key = _write_example(tmp_path)
    _write_cpp_tests(tmp_path, example_key)
    scope = _scope(example_key)
    if model_kind == "registry-flat-file":
        scope = _package_scope(example_key, package=False)
    scope["examples"][example_key]["models"]["demo-model"]["runtime_files"] = [
        "model/runtime_config.json"
    ]

    assert (
        f"{example_key}: model demo-model with runtime_files needs source: model-registry and "
        "package: true, because only a whole package is staged with them"
    ) in validate_scope(scope, tmp_path)


@pytest.mark.parametrize(
    "runtime_files",
    [
        "model/tokenizer.json",
        ["../outside.json"],
        ["/etc/hosts"],
        ["a.json,b.json"],
        [""],
        [5],
        ["."],
        ["model/a\nb.json"],
        ["model/a\x1fb.json"],
        ["model\\a.json"],
        [" model/a.json "],
    ],
    ids=[
        "not-a-list",
        "parent-folder",
        "absolute",
        "comma",
        "empty",
        "not-a-string",
        "dot",
        "newline",
        "unit-separator",
        "backslash",
        "whitespace",
    ],
)
def test_validate_scope_rejects_runtime_files_outside_the_package(tmp_path, runtime_files):
    example_key = _write_example(tmp_path)
    _write_cpp_tests(tmp_path, example_key)

    assert (
        f"{example_key}: model demo-model runtime_files must be a list of paths inside the "
        "package"
    ) in validate_scope(_package_scope(example_key, runtime_files=runtime_files), tmp_path)


def _write_package_zip(path: Path, encoder: str) -> Path:
    package = path / "demo-models_w8a16_default.zip"
    with zipfile.ZipFile(package, "w") as archive:
        archive.writestr(encoder, b"mpk")
        archive.writestr("model/runtime_config.json", "{}")
        archive.writestr("model/predictor_cpu_int8.onnx", b"onnx")
        archive.writestr("licenses/LICENSE", "CC BY 4.0")
    return package


def _write_package_cli(path: Path, package: Path) -> tuple[Path, Path]:
    cli, calls = _write_registry_variant_cli(path, [])
    cli.write_text(
        cli.read_text(encoding="utf-8") + f'cp "{package}" "$output/$model_id/$variant/"\n',
        encoding="utf-8",
    )
    return cli, calls


def test_download_models_stages_a_whole_package_as_the_readme_unzips_it(tmp_path):
    _require_modern_bash()
    encoder = "demo-models_w8a16_mpk.tar.gz"
    query = _write_registry_scope_query(
        tmp_path, [("demo", encoder)], variant="w8a16", package="true"
    )
    cli, calls = _write_package_cli(tmp_path, _write_package_zip(tmp_path, encoder))
    models_dir = tmp_path / "models"

    result = _run_registry_download(models_dir, query, cli, calls)

    assert result.returncode == 0, result.stderr
    staged = models_dir / "demo-models" / "w8a16"
    assert (staged / encoder).read_bytes() == b"mpk"
    assert (staged / "model" / "runtime_config.json").is_file()
    assert (staged / "model" / "predictor_cpu_int8.onnx").is_file()
    assert (staged / "licenses" / "LICENSE").is_file()
    assert not (models_dir / encoder).exists()
    assert list(models_dir.rglob("*.tmp.*")) == []

    repeated = _run_registry_download(models_dir, query, cli, calls)

    assert repeated.returncode == 0, repeated.stderr
    assert "[skip] demo already exists" in repeated.stdout
    assert len(calls.read_text(encoding="utf-8").splitlines()) == 1


def test_download_models_stages_a_folder_package_the_cli_reports(tmp_path):
    # A LLiMa model such as Whisper comes as a folder named for its display name; the
    # CLI's JSON report names it, and the folder lands under <name>/<variant>/ as it is.
    _require_modern_bash()
    query = _write_registry_scope_query(
        tmp_path, [("demo", "manifest.json")], variant="w8a16", package="true"
    )
    cli, calls = _write_registry_variant_cli(tmp_path, [])
    cli.write_text(
        cli.read_text(encoding="utf-8")
        + 'mkdir -p "$output/Demo Model/elf_files"\n'
        + 'printf \'{"files": [{"path": "elf_files/encoder.elf", "size_bytes": 3}]}\\n\''
        + ' > "$output/Demo Model/manifest.json"\n'
        + 'printf elf > "$output/Demo Model/elf_files/encoder.elf"\n'
        + 'printf \'{"path": "%s/Demo Model", "format": "directory"}\\n\' "$output"\n',
        encoding="utf-8",
    )
    models_dir = tmp_path / "models"

    result = _run_registry_download(models_dir, query, cli, calls)

    assert result.returncode == 0, result.stderr
    staged = models_dir / "demo-models" / "w8a16"
    assert (staged / "manifest.json").is_file()
    assert (staged / "elf_files" / "encoder.elf").is_file()
    assert not (models_dir / "Demo Model").exists()


def test_download_models_rejects_a_package_without_the_expected_file(tmp_path):
    _require_modern_bash()
    expected = "demo-models_w8a16_mpk.tar.gz"
    query = _write_registry_scope_query(
        tmp_path, [("demo", expected)], variant="w8a16", package="true"
    )
    cli, calls = _write_package_cli(tmp_path, _write_package_zip(tmp_path, "other_mpk.tar.gz"))
    models_dir = tmp_path / "models"

    result = _run_registry_download(models_dir, query, cli, calls)

    assert result.returncode != 0
    assert f"expected {expected} in the package" in result.stderr
    assert f"demo: requested file {expected} was not downloaded" in result.stderr
    assert not (models_dir / "demo-models" / "w8a16").exists()
    assert list(models_dir.rglob("*.tmp.*")) == []


def test_download_models_rejects_a_package_without_a_runtime_file(tmp_path):
    _require_modern_bash()
    encoder = "demo-models_w8a16_mpk.tar.gz"
    query = _write_registry_scope_query(
        tmp_path,
        [("demo", encoder)],
        variant="w8a16",
        package="true",
        runtime_files="model/runtime_config.json,model/joiner_cpu_int8.onnx",
    )
    cli, calls = _write_package_cli(tmp_path, _write_package_zip(tmp_path, encoder))
    models_dir = tmp_path / "models"

    result = _run_registry_download(models_dir, query, cli, calls)

    assert result.returncode != 0
    assert "model/joiner_cpu_int8.onnx is missing or empty" in result.stderr
    assert "model/runtime_config.json" not in result.stderr
    assert "demo: the downloaded package is incomplete" in result.stderr
    assert not (models_dir / "demo-models" / "w8a16").exists()
    assert list(models_dir.rglob("*.tmp.*")) == []


def _download_folder_package(tmp_path: Path, manifest: dict) -> subprocess.CompletedProcess:
    """Downloads a LLiMa folder that holds `manifest`, a whole encoder.elf, and a cut decoder.elf."""
    _require_modern_bash()
    query = _write_registry_scope_query(
        tmp_path, [("demo", "manifest.json")], variant="w8a16", package="true"
    )
    cli, calls = _write_registry_variant_cli(tmp_path, [])
    cli.write_text(
        cli.read_text(encoding="utf-8")
        + 'mkdir -p "$output/Demo Model/elf_files"\n'
        + f"echo '{json.dumps(manifest)}' > \"$output/Demo Model/manifest.json\"\n"
        + 'printf elf > "$output/Demo Model/elf_files/encoder.elf"\n'
        + 'printf e > "$output/Demo Model/elf_files/decoder.elf"\n'
        + 'printf \'{"path": "%s/Demo Model", "format": "directory"}\\n\' "$output"\n',
        encoding="utf-8",
    )
    return _run_registry_download(tmp_path / "models", query, cli, calls)


def test_download_models_rejects_a_folder_package_without_a_file_its_manifest_lists(tmp_path):
    result = _download_folder_package(
        tmp_path,
        {
            "files": [
                {"path": "elf_files/encoder.elf", "size_bytes": 3},
                {"path": "elf_files/decoder.elf", "size_bytes": 3},
                {"path": "devkit/tokenizer.json", "size_bytes": 2},
            ]
        },
    )

    assert result.returncode != 0
    assert "elf_files/decoder.elf is missing or not 3 bytes" in result.stderr
    assert "devkit/tokenizer.json is missing or not 2 bytes" in result.stderr
    assert "elf_files/encoder.elf" not in result.stderr
    assert not (tmp_path / "models" / "demo-models" / "w8a16").exists()


def test_download_models_stages_a_folder_package_its_manifest_matches(tmp_path):
    result = _download_folder_package(
        tmp_path,
        {
            "files": [
                {"path": "elf_files/encoder.elf", "size_bytes": 3},
                {"path": "elf_files/decoder.elf", "size_bytes": 1},
            ]
        },
    )

    assert result.returncode == 0, result.stderr
    assert (tmp_path / "models" / "demo-models" / "w8a16" / "elf_files" / "encoder.elf").is_file()


def test_download_models_rejects_a_package_with_an_empty_runtime_file(tmp_path):
    _require_modern_bash()
    encoder = "demo-models_w8a16_mpk.tar.gz"
    package = tmp_path / "demo-models_w8a16_default.zip"
    with zipfile.ZipFile(package, "w") as archive:
        archive.writestr(encoder, b"mpk")
        archive.writestr("model/runtime_config.json", b"")
    query = _write_registry_scope_query(
        tmp_path,
        [("demo", encoder)],
        variant="w8a16",
        package="true",
        runtime_files="model/runtime_config.json",
    )
    cli, calls = _write_package_cli(tmp_path, package)
    models_dir = tmp_path / "models"

    result = _run_registry_download(models_dir, query, cli, calls)

    assert result.returncode != 0
    assert "model/runtime_config.json is missing or empty" in result.stderr
    assert not (models_dir / "demo-models" / "w8a16").exists()


@pytest.mark.parametrize(
    "manifest",
    [
        {},
        {"files": []},
        {"files": ["elf_files/encoder.elf"]},
        {"files": [{"path": "elf_files/encoder.elf", "size_bytes": True}]},
    ],
    ids=["missing-files", "empty-files", "no-sizes", "bool-size"],
)
def test_download_models_rejects_a_folder_package_with_an_invalid_manifest(tmp_path, manifest):
    result = _download_folder_package(tmp_path, manifest)

    assert result.returncode != 0
    assert "manifest.json does not list its files with path and size_bytes" in result.stderr
    assert not (tmp_path / "models" / "demo-models" / "w8a16").exists()


@pytest.mark.parametrize(
    "bad_path",
    ["../outside.elf", "/etc/hosts"],
    ids=["parent-traversal", "absolute"],
)
def test_download_models_rejects_a_folder_package_manifest_escaping_the_package(
    tmp_path, bad_path
):
    result = _download_folder_package(
        tmp_path, {"files": [{"path": bad_path, "size_bytes": 1}]}
    )

    assert result.returncode != 0
    assert f"{bad_path} escapes the package" in result.stderr
    assert not (tmp_path / "models" / "demo-models" / "w8a16").exists()


def test_download_models_rejects_a_package_with_an_unsafe_member(tmp_path):
    _require_modern_bash()
    encoder = "demo-models_w8a16_mpk.tar.gz"
    query = _write_registry_scope_query(
        tmp_path, [("demo", encoder)], variant="w8a16", package="true"
    )
    package = tmp_path / "demo-models_w8a16_default.zip"
    with zipfile.ZipFile(package, "w") as archive:
        archive.writestr(encoder, b"mpk")
        archive.writestr("../escaped.txt", "outside")
    cli, calls = _write_package_cli(tmp_path, package)
    models_dir = tmp_path / "models"

    result = _run_registry_download(models_dir, query, cli, calls)

    assert result.returncode != 0
    assert "unsafe member ../escaped.txt" in result.stderr
    assert not (models_dir / "escaped.txt").exists()
    assert not (models_dir / "demo-models" / "w8a16").exists()


def test_download_models_stops_when_the_registry_refuses_the_model(tmp_path):
    # sima-cli 2.1.24 answers a CC-BY-4.0 package with a policy refusal; retrying cannot help.
    _require_modern_bash()
    query = _write_registry_scope_query(
        tmp_path, [("demo", "demo-models_w8a16_mpk.tar.gz")], variant="w8a16", package="true"
    )
    cli, calls = _write_registry_variant_cli(tmp_path, [])
    cli.write_text(
        cli.read_text(encoding="utf-8")
        + "echo '{\"error\": {\"code\": \"registry_error\", \"message\": "
        + "\"Model demo-models is not downloadable: The Model Browser download policy "
        + "does not list CC-BY-4.0 as downloadable.\"}}'\n"
        + "exit 1\n",
        encoding="utf-8",
    )
    models_dir = tmp_path / "models"

    result = _run_registry_download(
        models_dir, query, cli, calls, {"SIMANEAT_APPS_MODEL_DOWNLOAD_RETRY_WAIT": "0"}
    )

    assert result.returncode != 0
    assert "does not list CC-BY-4.0 as downloadable" in result.stderr
    assert "[error] the registry refuses demo-models/w8a16@main with this sima-cli" in result.stderr
    assert len(calls.read_text(encoding="utf-8").splitlines()) == 1
    assert not (models_dir / "demo-models").exists()
