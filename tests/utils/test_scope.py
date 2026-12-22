"""Validate and query the apps test-scope contract."""

# Scope parsing reports malformed values consistently as ValueError.
# ruff: noqa: TRY004

from __future__ import annotations

import argparse
import copy
import os
import re
import sys
from pathlib import Path, PurePosixPath
from typing import Any

import yaml

APPS_ROOT = Path(__file__).resolve().parents[2]
VALID_SOURCES = {"modelzoo", "url", "huggingface", "model-registry"}
VALID_LANGUAGES = {"python", "cpp"}
VALID_KINDS = {"unit", "e2e"}
MODEL_FIELDS = (
    "source", "name", "url", "file", "repo", "path", "ref", "spec", "variant", "package",
    "runtime_files",
)
SCOPE_FILE_NAME = "test-scope.yaml"
SCOPE_FILE_SUBPATH = Path("tests") / SCOPE_FILE_NAME
MODEL_VARIANTS_ENV = "SIMANEAT_APPS_TEST_MODEL_VARIANTS"


def load_yaml_mapping(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a mapping")
    return payload


def examples_root_from_source(path: Path, apps_root: Path) -> Path:
    if path.name == "examples":
        return path
    if (path / "examples").is_dir():
        return path / "examples"
    return apps_root / "examples"


def example_key_from_scope_file(path: Path, examples_root: Path) -> str:
    try:
        if path.parent.name != "tests":
            raise ValueError
        relative = path.parent.parent.relative_to(examples_root)
    except ValueError as exc:
        raise ValueError(f"{path} is not under {examples_root}") from exc
    parts = relative.parts
    if len(parts) != 2:
        raise ValueError(
            f"{path} must be at examples/<category>/<example>/{SCOPE_FILE_SUBPATH}"
        )
    return str(relative)


def scope_entry_from_file(
    path: Path, examples_root: Path
) -> tuple[str, dict[str, Any]]:
    payload = load_yaml_mapping(path)
    example_key = example_key_from_scope_file(path, examples_root)
    if "examples" in payload:
        entries = payload.get("examples")
        if not isinstance(entries, dict):
            raise ValueError(f"{path} examples must be a mapping")
        if set(entries) != {example_key}:
            raise ValueError(f"{path} examples must contain only {example_key}")
        entry = entries[example_key]
    else:
        entry = payload
    if not isinstance(entry, dict):
        raise ValueError(f"{path} scope entry must be a mapping")
    return example_key, entry


def discover_scope(scope_source: Path, apps_root: Path = APPS_ROOT) -> dict[str, Any]:
    examples_root = examples_root_from_source(scope_source, apps_root)
    scope_files = sorted(examples_root.glob(f"*/*/{SCOPE_FILE_SUBPATH}"))
    if not scope_files:
        raise FileNotFoundError(
            f"no {SCOPE_FILE_SUBPATH} files found under {examples_root}"
        )

    examples: dict[str, Any] = {}
    for scope_file in scope_files:
        example_key, entry = scope_entry_from_file(scope_file, examples_root)
        if example_key in examples:
            raise ValueError(f"duplicate scope entry for examples/{example_key}")
        examples[example_key] = entry
    return {"examples": examples}


def load_scope(path: Path, apps_root: Path = APPS_ROOT) -> dict[str, Any]:
    path = path if path.is_absolute() else (Path.cwd() / path).resolve()
    if path.is_dir():
        return discover_scope(path, apps_root)
    examples_root = apps_root / "examples"
    if path.name == SCOPE_FILE_NAME and path.is_relative_to(examples_root):
        example_key, entry = scope_entry_from_file(path, examples_root)
        return {"examples": {example_key: entry}}

    payload = load_yaml_mapping(path)
    if not isinstance(payload, dict) or not isinstance(payload.get("examples"), dict):
        raise ValueError(f"{path} must contain an examples mapping")
    return payload


def example_paths(apps_root: Path) -> set[str]:
    return {
        str(readme.parent.relative_to(apps_root / "examples"))
        for readme in (apps_root / "examples").glob("*/*/README.md")
    }


def example_name(example_key: str) -> str:
    return example_key.split("/", 1)[1]


def test_source_path(
    apps_root: Path, example_key: str, language: str, kind: str
) -> Path:
    if language == "python":
        filename = "test_unit.py" if kind == "unit" else "test_e2e.py"
        return apps_root / "examples" / example_key / "tests" / "python" / filename
    filename = "test_unit.cpp" if kind == "unit" else "test_e2e.cpp"
    return apps_root / "examples" / example_key / "tests" / "cpp" / filename


def cpp_packaged_test_paths(apps_root: Path, example_key: str, kind: str) -> list[Path]:
    category, name = example_key.split("/", 1)
    binary = f"{name}_{kind}_test"
    return [
        apps_root / "examples" / example_key / "tests" / "cpp" / binary,
        apps_root / "examples" / category / f"{name}_cpp" / "tests" / "cpp" / binary,
    ]


def test_artifact_paths(
    apps_root: Path, example_key: str, language: str, kind: str
) -> list[Path]:
    source_path = test_source_path(apps_root, example_key, language, kind)
    if language == "python":
        return [source_path]
    return [source_path, *cpp_packaged_test_paths(apps_root, example_key, kind)]


def format_expected_paths(apps_root: Path, paths: list[Path]) -> str:
    return ", ".join(str(path.relative_to(apps_root)) for path in paths)


def is_package_file_path(value: Any) -> bool:
    """True for a relative path that stays inside a package and fits one field of a model row."""
    if (
        not isinstance(value, str)
        or not value
        or value != value.strip()
        or any(ch in value for ch in (",", "\t", "\n", "\r", "\x1f", "\\"))
    ):
        return False
    path = PurePosixPath(value)
    return (
        bool(path.parts)
        and not path.is_absolute()
        and ".." not in path.parts
        and path.as_posix() == value
    )


def e2e_config(entry: dict[str, Any], language: str) -> dict[str, Any]:
    e2e = entry.get("e2e", {})
    config = e2e.get(language, {})
    if not isinstance(config, dict):
        raise ValueError(f"e2e.{language} must be a mapping")
    return config


def is_enabled(entry: dict[str, Any], language: str, kind: str) -> bool:
    if kind == "unit":
        unit = entry.get("unit", {})
        if not isinstance(unit, dict):
            raise ValueError("unit must be a mapping")
        return bool(unit.get(language, False))
    return bool(e2e_config(entry, language).get("enabled", False))


def requires_pcie_card(entry: dict[str, Any], language: str) -> bool:
    """True for a C++ e2e suite that runs from a PCIe host build with a card, not on a DevKit."""
    return (
        language == "cpp"
        and is_enabled(entry, language, "e2e")
        and bool(e2e_config(entry, language).get("requires_pcie_card", False))
    )


def scope_for_tasks(scope: dict[str, Any], tasks) -> dict[str, Any]:
    """The scope with only the given "<language>:<kind>:<example>" suites enabled."""
    selected = copy.deepcopy(scope)
    wanted = set(tasks)
    for example, entry in selected["examples"].items():
        for language in ("cpp", "python"):
            entry.setdefault("unit", {})[language] = f"{language}:unit:{example}" in wanted
            entry.setdefault("e2e", {}).setdefault(language, {})["enabled"] = (
                f"{language}:e2e:{example}" in wanted
            )
    return selected


def pcie_scope(scope: dict[str, Any]) -> dict[str, Any]:
    """The PCIe job's scope: only the C++ e2e suites that need a PCIe card enabled."""
    return scope_for_tasks(
        scope,
        [
            f"cpp:e2e:{example}"
            for example, entry in scope["examples"].items()
            if requires_pcie_card(entry, "cpp")
        ],
    )


def enabled_models(entry: dict[str, Any], language: str) -> list[str]:
    raw = e2e_config(entry, language).get("models", [])
    if not isinstance(raw, list) or not all(isinstance(item, str) for item in raw):
        raise ValueError("e2e model selection must be a list of strings")
    return raw


def enabled_variants(entry: dict[str, Any], language: str) -> list[str]:
    """Models the e2e suite is also run with when the run asks for variants."""
    raw = e2e_config(entry, language).get("variants", [])
    if not isinstance(raw, list) or not all(isinstance(item, str) for item in raw):
        raise ValueError("e2e model variants must be a list of strings")
    return raw


def model_variants_enabled() -> bool:
    return os.environ.get(MODEL_VARIANTS_ENV, "").strip() == "1"


def suite_models(entry: dict[str, Any], language: str) -> list[str]:
    """The models a suite is run with, in order: its first selected model, then the
    variants when SIMANEAT_APPS_TEST_MODEL_VARIANTS=1."""
    selected = enabled_models(entry, language)
    if not selected:
        return []
    models = [selected[0]]
    if model_variants_enabled():
        models.extend(v for v in enabled_variants(entry, language) if v not in models)
    return models


def downloadable_models(entry: dict[str, Any], language: str) -> list[str]:
    """Every model the suite may need: its selection, plus the variants when
    SIMANEAT_APPS_TEST_MODEL_VARIANTS=1."""
    models = list(enabled_models(entry, language))
    if model_variants_enabled():
        models.extend(v for v in enabled_variants(entry, language) if v not in models)
    return models


def validate_scope(
    scope: dict[str, Any], apps_root: Path, complete: bool = True
) -> list[str]:
    """`complete` requires an entry for every example. One example's own file holds only its own."""
    errors: list[str] = []
    scoped_examples = set(scope["examples"])
    actual_examples = example_paths(apps_root)
    registry_destinations: dict[str, tuple[tuple[str, str, str], str]] = {}

    for missing in sorted(actual_examples - scoped_examples) if complete else ():
        errors.append(f"missing scope entry for examples/{missing}")
    for extra in sorted(scoped_examples - actual_examples):
        errors.append(f"scope references missing example: examples/{extra}")

    for example_key, entry in sorted(scope["examples"].items()):
        if not isinstance(entry, dict):
            errors.append(f"{example_key}: entry must be a mapping")
            continue
        models = entry.get("models", {})
        if not isinstance(models, dict):
            errors.append(f"{example_key}: models must be a mapping")
            models = {}
        for model_id, model in models.items():
            if not isinstance(model, dict):
                errors.append(f"{example_key}: model {model_id} must be a mapping")
                continue
            source = model.get("source")
            if source not in VALID_SOURCES:
                errors.append(
                    f"{example_key}: model {model_id} has invalid source {source!r}"
                )
            if source == "modelzoo" and not str(model.get("name", "")).strip():
                errors.append(f"{example_key}: modelzoo model {model_id} needs name")
            if source == "url" and not str(model.get("url", "")).strip():
                errors.append(f"{example_key}: url model {model_id} needs url")
            runtime_files = model.get("runtime_files", [])
            if not isinstance(runtime_files, list) or not all(
                is_package_file_path(name) for name in runtime_files
            ):
                errors.append(
                    f"{example_key}: model {model_id} runtime_files must be a list of paths "
                    "inside the package"
                )
            elif runtime_files and (source != "model-registry" or model.get("package") is not True):
                errors.append(
                    f"{example_key}: model {model_id} with runtime_files needs source: "
                    "model-registry and package: true, because only a whole package is staged "
                    "with them"
                )
            if source == "model-registry":
                for field in ("name", "ref", "spec", "file"):
                    if not str(model.get(field, "") or "").strip():
                        errors.append(
                            f"{example_key}: model-registry model {model_id} needs {field}"
                        )
                variant = str(model.get("variant", "") or "").strip()
                if variant and str(model.get("spec", "") or "").strip() != "latest":
                    errors.append(
                        f"{example_key}: model-registry model {model_id} with a variant "
                        "downloads the latest artifact; set spec: latest"
                    )
                package = model.get("package", False)
                if not isinstance(package, bool):
                    errors.append(
                        f"{example_key}: model-registry model {model_id} package must be boolean"
                    )
                elif package and not variant:
                    errors.append(
                        f"{example_key}: model-registry model {model_id} with package: true "
                        "needs variant, because a whole package is one build variant"
                    )
                file_name = str(model.get("file", "") or "")
                if file_name and (
                    file_name in {".", ".."}
                    or Path(file_name).is_absolute()
                    or len(Path(file_name).parts) != 1
                ):
                    errors.append(
                        f"{example_key}: model-registry model {model_id} file must "
                        "be a filename without directory components"
                    )
        selected_registry_models: set[str] = set()
        for language in sorted(VALID_LANGUAGES):
            try:
                config = e2e_config(entry, language)
                for key, default in (("requires_rtsp", True), ("requires_pcie_card", False)):
                    if not isinstance(config.get(key, default), bool):
                        errors.append(f"{example_key}: e2e.{language}.{key} must be boolean")
                if language != "cpp" and "requires_pcie_card" in config:
                    errors.append(
                        f"{example_key}: e2e.{language}.requires_pcie_card is not supported: "
                        "the PCIe job runs C++ host builds only"
                    )
            except ValueError as exc:
                errors.append(f"{example_key}: {exc}")
            for kind in sorted(VALID_KINDS):
                try:
                    enabled = is_enabled(entry, language, kind)
                except ValueError as exc:
                    errors.append(f"{example_key}: {exc}")
                    continue
                artifact_paths = test_artifact_paths(
                    apps_root, example_key, language, kind
                )
                if enabled and not any(path.exists() for path in artifact_paths):
                    errors.append(
                        f"{example_key}: {language} {kind} is enabled but no test "
                        f"artifact exists; expected one of: "
                        f"{format_expected_paths(apps_root, artifact_paths)}"
                    )
            try:
                selected_models = enabled_models(entry, language)
                for model_id in selected_models:
                    if model_id not in models:
                        errors.append(
                            f"{example_key}: e2e.{language} references undefined model {model_id}"
                        )
                if is_enabled(entry, language, "e2e") and not selected_models:
                    errors.append(
                        f"{example_key}: e2e.{language} is enabled but models is empty"
                    )
                variants = enabled_variants(entry, language)
                for model_id in variants:
                    if model_id not in models:
                        errors.append(
                            f"{example_key}: e2e.{language} variants reference undefined "
                            f"model {model_id}"
                        )
                    elif model_id in selected_models:
                        errors.append(
                            f"{example_key}: e2e.{language} variant {model_id} is already "
                            "in models"
                        )
                if is_enabled(entry, language, "e2e"):
                    for model_id in [*selected_models, *variants]:
                        model = models.get(model_id)
                        if (
                            isinstance(model, dict)
                            and model.get("source") == "model-registry"
                        ):
                            selected_registry_models.add(model_id)
            except ValueError as exc:
                errors.append(f"{example_key}: {exc}")
        for model_id in sorted(selected_registry_models):
            model = models[model_id]
            destination = model_destination(model)
            if not destination:
                continue
            identity = tuple(
                str(model.get(field, "") or "")
                for field in ("name", "ref", "spec", "variant")
            )
            owner = f"{example_key}: model {model_id}"
            previous = registry_destinations.setdefault(destination, (identity, owner))
            if previous[0] != identity:
                errors.append(
                    f"{owner} conflicts with {previous[1]}: model-registry file "
                    f"{destination!r} maps to different name/ref/spec"
                )
    return errors


def enabled_examples(scope: dict[str, Any], language: str, kind: str) -> list[str]:
    return [
        example_key
        for example_key, entry in sorted(scope["examples"].items())
        if is_enabled(entry, language, kind)
    ]


def ctest_regex(scope: dict[str, Any], kind: str) -> str:
    names: list[str] = []
    for example_key in enabled_examples(scope, "cpp", kind):
        name = re.escape(example_name(example_key))
        if kind == "unit":
            names.append(f"{name}\\.unit")
            names.append(f"{name}\\.requires_rtsp")
        else:
            names.append(f"{name}\\.e2e")
            names.append(f"{name}\\.metadata_json_e2e")
    return "^(" + "|".join(names) + ")$" if names else ""


def python_files(scope: dict[str, Any], kind: str) -> list[Path]:
    return [
        test_source_path(APPS_ROOT, example_key, "python", kind)
        for example_key in enabled_examples(scope, "python", kind)
    ]


def scoped_models(
    scope: dict[str, Any], languages: list[str], kind: str
) -> list[tuple[str, dict[str, Any]]]:
    if kind == "unit":
        return []

    result: dict[tuple[str, ...], tuple[str, dict[str, Any]]] = {}
    for example_key, entry in sorted(scope["examples"].items()):
        models = entry.get("models", {})
        for language in languages:
            if not is_enabled(entry, language, "e2e"):
                continue
            for model_id in downloadable_models(entry, language):
                model = models[model_id]
                identity = (model_id, *model_fields(model))
                result.setdefault(identity, (model_id, model))
    return [item for _, item in sorted(result.items())]


def selected_models(
    scope: dict[str, Any], model_ids: list[str]
) -> list[tuple[str, dict[str, Any]]]:
    """The named models, whether or not a suite selects them."""
    models: dict[str, dict[str, Any]] = {}
    for entry in scope["examples"].values():
        for model_id, model in (entry.get("models") or {}).items():
            if models.setdefault(model_id, model) != model and model_id in model_ids:
                raise ValueError(f"examples define {model_id} differently; name one scope file")
    unknown = [model_id for model_id in model_ids if model_id not in models]
    if unknown:
        raise ValueError(f"no test scope defines the model(s): {', '.join(unknown)}")
    return [(model_id, models[model_id]) for model_id in dict.fromkeys(model_ids)]


def scoped_model_files(
    scope: dict[str, Any], language: str, kind: str
) -> list[tuple[str, str]]:
    if kind == "unit":
        return []

    result: list[tuple[str, str]] = []
    for example_key, entry in sorted(scope["examples"].items()):
        if not is_enabled(entry, language, "e2e"):
            continue
        models = entry.get("models", {})
        for model_id in suite_models(entry, language):
            destination = model_destination(models[model_id])
            if destination:
                result.append((example_key, destination))
    return result


def model_field(model: dict[str, Any], key: str) -> str:
    if key == "package":
        return "true" if model.get("package") is True else ""
    if key == "runtime_files":
        return ",".join(model.get("runtime_files") or [])
    return str(model.get(key, "") or "").replace("\t", " ")


def model_destination(model: dict[str, Any]) -> str:
    """Where the downloader puts the model under the models directory: `file`, or for a
    whole package `<name>/<variant>/<file>`, as the README's unzip command lays it out."""
    file_name = model_field(model, "file")
    if not file_name or not model_field(model, "package"):
        return file_name
    return f"{model_field(model, 'name')}/{model_field(model, 'variant')}/{file_name}"


def model_fields(model: dict[str, Any]) -> tuple[str, ...]:
    return tuple(model_field(model, field) for field in MODEL_FIELDS)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scope-file", type=Path, default=APPS_ROOT / "examples")
    sub = parser.add_subparsers(dest="command", required=True)

    validate = sub.add_parser("validate")
    validate.add_argument("--quiet", action="store_true")

    sub.add_parser("generate")

    stream_requirement = sub.add_parser("requires-rtsp")
    stream_requirement.add_argument("--language", choices=sorted(VALID_LANGUAGES),
                                    action="append", required=True)

    py_files = sub.add_parser("python-files")
    py_files.add_argument("--kind", choices=sorted(VALID_KINDS), required=True)

    regex = sub.add_parser("ctest-regex")
    regex.add_argument("--kind", choices=sorted(VALID_KINDS), required=True)

    sub.add_parser("pcie-scope")

    examples = sub.add_parser("enabled-examples")
    examples.add_argument("--kind", choices=sorted(VALID_KINDS), required=True)
    examples.add_argument("--language", choices=sorted(VALID_LANGUAGES), required=True)

    models = sub.add_parser("models")
    models.add_argument("--kind", choices=sorted(VALID_KINDS), default="e2e")
    models.add_argument(
        "--language", choices=sorted(VALID_LANGUAGES), action="append", required=True
    )
    models.add_argument(
        "--model", action="append", help="a key under models:, in place of the suites' selection"
    )

    model_files = sub.add_parser("model-files")
    model_files.add_argument("--kind", choices=sorted(VALID_KINDS), default="e2e")
    model_files.add_argument(
        "--language", choices=sorted(VALID_LANGUAGES), required=True
    )

    args = parser.parse_args()
    scope = load_scope(args.scope_file, APPS_ROOT)
    complete = args.scope_file.name != SCOPE_FILE_NAME
    errors = validate_scope(scope, APPS_ROOT, complete)
    if errors:
        for error in errors:
            print(f"[scope] {error}", file=sys.stderr)
        return 1

    if args.command == "validate":
        if not args.quiet:
            print(f"validated {args.scope_file}")
        return 0
    elif args.command == "requires-rtsp":
        required = any(
            is_enabled(entry, language, "e2e")
            and e2e_config(entry, language).get("requires_rtsp", True)
            for entry in scope["examples"].values() for language in args.language
        )
        print("true" if required else "false")
        return 0
    if args.command == "generate":
        print(yaml.safe_dump(scope, sort_keys=False), end="")
        return 0
    if args.command == "python-files":
        for path in python_files(scope, args.kind):
            print(path)
        return 0
    if args.command == "ctest-regex":
        print(ctest_regex(scope, args.kind))
        return 0
    if args.command == "pcie-scope":
        print(yaml.safe_dump(pcie_scope(scope), sort_keys=False), end="")
        return 0
    if args.command == "enabled-examples":
        for example_key in enabled_examples(scope, args.language, args.kind):
            print(example_key)
        return 0
    if args.command == "models":
        try:
            rows = (
                selected_models(scope, args.model)
                if args.model
                else scoped_models(scope, args.language, args.kind)
            )
        except ValueError as error:
            print(f"[scope] {error}", file=sys.stderr)
            return 1
        for model_id, model in rows:
            fields = [model_id, *model_fields(model)]
            print("\t".join(fields))
        return 0
    if args.command == "model-files":
        for example_key, file_name in scoped_model_files(
            scope, args.language, args.kind
        ):
            print(f"{example_key}\t{file_name}")
        return 0
    raise AssertionError(args.command)


if __name__ == "__main__":
    raise SystemExit(main())
