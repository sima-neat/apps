"""Download the models an example's run config names, each to the path the config names.

scripts/download_models.sh does the download. It reads the model's source from the example's
tests/test-scope.yaml and writes every model to one folder, so this script asks it for only the
missing models and moves each one to its model.path.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import yaml
from bundle import BUNDLE, REPO, Example, UsageError, load_yaml, model_paths, run_main

# RF-DETR loads the decoder package that sits next to the backbone package its config names.
BACKBONE, DECODER = "_backbone_mpk.tar.gz", "_decoder_mpk.tar.gz"
# EfficientSAM3 loads its text encoder from the folder of the package its config names.
SAM3, SAM3_TEXT_ENCODER = "efficientsam3_mpk.tar.gz", "efficientsam3_text_encoder_mpk.tar.gz"


def needed_files(example: Example) -> list[Path]:
    paths = model_paths(example, example.load_run_config())
    beside = [p.with_name(p.name.replace(BACKBONE, DECODER)) for p in paths if BACKBONE in p.name]
    beside += [p.with_name(SAM3_TEXT_ENCODER) for p in paths if p.name == SAM3]
    return list(dict.fromkeys(paths + beside))


def scope_for(example: Example, models: dict[str, Any]) -> dict[str, Any]:
    """A test scope in which only `example` is enabled, with only `models`."""
    off = {"unit": {}, "e2e": {}}
    readmes = (REPO / "examples").glob("*/*/README.md")
    entries: dict[str, Any] = {str(p.parent.relative_to(REPO / "examples")): off for p in readmes}
    tests = REPO / "examples" / example.key / "tests"
    language = "python" if (tests / "python" / "test_e2e.py").is_file() else "cpp"
    suite = {language: {"enabled": True, "models": list(models)}}
    entries[example.key] = {"models": models, "unit": {}, "e2e": suite}
    return {"examples": entries}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("example", help="example folder name")
    args = parser.parse_args()

    example = Example(args.example)
    needed = needed_files(example)
    missing = {path.name: path for path in needed if not path.is_file()}
    for path in needed:
        if path.name not in missing:
            print(f"present {path}")
    if not missing:
        return 0

    scope = load_yaml(REPO / "examples" / example.key / "tests" / "test-scope.yaml")
    models = scope.get("models") or {}
    by_file = {model.get("file"): (key, model) for key, model in models.items()}
    unknown = [str(path) for name, path in missing.items() if name not in by_file]
    if unknown:
        raise UsageError(
            f"{example.key}/tests/test-scope.yaml has no model with the file name of:\n  "
            + "\n  ".join(unknown)
            + "\nDownload it with the command in the README's Prepare the Model section."
        )
    packages = [name for name in missing if by_file[name][1].get("package")]
    if packages:
        raise UsageError(
            f"{', '.join(packages)} belongs to a model package that is a whole folder, which this "
            "script does not download. Run the command in the README's Prepare the Model section."
        )

    models_dir = BUNDLE / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    # Next to the target, so the move below is a rename.
    with tempfile.TemporaryDirectory(dir=models_dir, prefix=".download-") as folder:
        scope_file = Path(folder) / "scope.yaml"
        models = dict(by_file[name] for name in missing)
        scope_file.write_text(yaml.safe_dump(scope_for(example, models)), encoding="utf-8")
        environment = {
            **os.environ,
            "MODELS_DIR": folder,
            "TEST_SCOPE_PYTHON_BIN": sys.executable,
            "PYTHON_TEST_BIN": sys.executable,
        }
        downloader = str(REPO / "scripts/download_models.sh")
        command = ["bash", downloader, "--scope-file", str(scope_file)]
        status = subprocess.run(command, env=environment, check=False).returncode
        if status:
            print(f"ERROR: scripts/download_models.sh exited {status}", file=sys.stderr)
            return 1
        for name, path in missing.items():
            downloaded = Path(folder) / name
            if not downloaded.is_file():
                print(f"ERROR: the download wrote no {name}", file=sys.stderr)
                return 1
            path.parent.mkdir(parents=True, exist_ok=True)
            downloaded.replace(path)
            print(f"downloaded {path}")
    return 0


if __name__ == "__main__":
    run_main(main)
