"""scripts/get-example.sh against a local copy of the published bundle index."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tarfile
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "get-example.sh"
BUNDLE = "neat-apps-team-demo-abc1234.tar.gz"
BUILD = "abc1234def56"
FILES = {
    "examples/demo/sample/README.md": "Images are in assets/datasets/coco\n",
    "examples/demo/sample/src/common/config.yaml": "images: assets/datasets/coco\n",
    "examples/demo/combo/README.md": "combo\n",
    "examples/demo/combo/src/common/run-all.sh": "for app in demo/sample demo/other; do\n",
    "examples/demo/other/README.md": "Run demo/sample first.\n",
    "support/python/sima_examples/config.py": "",
    "scripts/get-example.sh": "#!/usr/bin/env bash\n",
    "deps/neat-apps.json": "{}",
    "assets/datasets/coco/a.jpg": "jpg",
    "assets/datasets/coco2017/b.jpg": "jpg",
    "assets/datasets/SOURCES.md": "sources",
}
SAMPLE_FILES = {
    "examples/demo/sample/README.md",
    "examples/demo/sample/src/common/config.yaml",
    "support/python/sima_examples/config.py",
    "scripts/get-example.sh",
    "deps/neat-apps.json",
    "assets/datasets/coco/a.jpg",
    "assets/datasets/SOURCES.md",
}


def make_index(tmp_path: Path, checksum: str | None = None) -> Path:
    """Lay out <base>/apps/<ref key>/... as the published index does for ref team/demo."""
    tree = tmp_path / "tree" / "prebuilt-apps"
    for name, text in FILES.items():
        (tree / name).parent.mkdir(parents=True, exist_ok=True)
        (tree / name).write_text(text)
    # The ref is URL-encoded, then encoded again in the path: team/demo -> team%252Fdemo.
    build = tmp_path / "index" / "apps" / "team%252Fdemo" / BUILD
    build.mkdir(parents=True)
    with tarfile.open(build / BUNDLE, "w:gz") as tar:
        tar.add(tree, arcname="prebuilt-apps")
    digest = checksum or hashlib.sha256((build / BUNDLE).read_bytes()).hexdigest()
    # CI also uploads the test overlay. The runtime bundle is the first neat-apps-*.tar.gz.
    metadata = {
        "resources": [BUNDLE, "neat-apps-tests.tar.gz"],
        "resources-checksum": {BUNDLE: digest, "neat-apps-tests.tar.gz": "e" * 64},
    }
    (build / "metadata.json").write_text(json.dumps(metadata, indent=4))
    (build.parent / "latest.tag").write_text(f"{BUILD}\n")
    return tmp_path / "index"


def get_example(tmp_path: Path, index: Path | str, *args: str, **env: str) -> subprocess.CompletedProcess:
    run_env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "NEAT_APPS_ARTIFACTS_URL": str(index), **env}
    return subprocess.run(["bash", str(SCRIPT), *args], cwd=tmp_path, env=run_env, capture_output=True, text=True)


def files_under(folder: Path) -> set[str]:
    return {str(path.relative_to(folder)) for path in folder.rglob("*") if path.is_file()}


def fetched_before(folder: Path, *files: str) -> Path:
    """A folder as an earlier fetch left it, with deps/neat-apps.json and the given files."""
    for name in ("deps/neat-apps.json", *files):
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text("user data")
    return folder


def test_fetches_the_example_with_support_deps_and_its_datasets(tmp_path: Path) -> None:
    result = get_example(tmp_path, make_index(tmp_path), "--ref", "team/demo", "sample")

    assert result.returncode == 0, result.stderr
    assert files_under(tmp_path / "sample") == SAMPLE_FILES


def test_an_example_without_datasets_gets_no_image_sources(tmp_path: Path) -> None:
    result = get_example(tmp_path, make_index(tmp_path), "--ref", "team/demo", "other")

    assert result.returncode == 0, result.stderr
    assert not (tmp_path / "other" / "assets").exists()


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *args: object) -> None:
        pass


def test_fetches_over_http(tmp_path: Path) -> None:
    index = make_index(tmp_path)
    # The server decodes the path once, so team%252Fdemo is served from team%2Fdemo.
    (index / "apps/team%252Fdemo").rename(index / "apps/team%2Fdemo")
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(QuietHandler, directory=str(index)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}"
        result = get_example(tmp_path, url, "--ref", "team/demo", "sample")
    finally:
        server.shutdown()

    assert result.returncode == 0, result.stderr
    assert files_under(tmp_path / "sample") == SAMPLE_FILES


def test_a_bundle_whose_checksum_differs_is_refused(tmp_path: Path) -> None:
    result = get_example(tmp_path, make_index(tmp_path, checksum="0" * 64), "--ref", "team/demo", "sample")

    assert result.returncode == 1
    assert not (tmp_path / "sample").exists()


def test_an_archive_url_skips_the_index(tmp_path: Path) -> None:
    make_index(tmp_path)
    bundle = tmp_path / "index/apps/team%252Fdemo" / BUILD / BUNDLE

    result = get_example(tmp_path, tmp_path / "no-index", "sample", NEAT_APPS_ARCHIVE_URL=str(bundle))

    assert result.returncode == 0, result.stderr
    assert files_under(tmp_path / "sample") == SAMPLE_FILES


@pytest.mark.parametrize(
    "args",
    [
        ("--ref", "team/demo", "missing"),
        ("--ref", "no/such", "sample"),
        ("--ref", "team/demo", "--dest", "file", "sample"),
        ("--ref", "team/demo", "combo"),
    ],
    ids=["unknown example", "unknown ref", "existing destination", "runs another example"],
)
def test_fails_and_changes_nothing(tmp_path: Path, args: tuple[str, ...]) -> None:
    (tmp_path / "file").write_text("")

    result = get_example(tmp_path, make_index(tmp_path), *args)

    assert result.returncode == 1
    assert (tmp_path / "file").read_text() == ""
    assert not (tmp_path / "sample").exists() and not (tmp_path / "combo").exists()


def test_force_replaces_a_fetched_example_and_keeps_its_models(tmp_path: Path) -> None:
    old = fetched_before(tmp_path / "sample", "models/m.tar.gz", "config.local.yaml")

    result = get_example(tmp_path, make_index(tmp_path), "--ref", "team/demo", "--force", "sample")

    assert result.returncode == 0, result.stderr
    assert files_under(old) == SAMPLE_FILES | {"models/m.tar.gz"}
    assert (old / "models/m.tar.gz").read_text() == "user data"


@pytest.mark.skipif(os.geteuid() == 0, reason="root moves a read-only folder")
def test_a_failed_swap_puts_the_old_folder_back(tmp_path: Path) -> None:
    old = fetched_before(tmp_path / "sample", "models/m.tar.gz")
    # A read-only models/, such as one root created, cannot move into the new folder.
    (old / "models").chmod(0o555)

    result = get_example(tmp_path, make_index(tmp_path), "--ref", "team/demo", "--force", "sample")

    (old / "models").chmod(0o755)
    assert result.returncode != 0
    assert files_under(old) == {"deps/neat-apps.json", "models/m.tar.gz"}


@pytest.mark.parametrize(
    "files", [("notes.txt",), ("deps/neat-apps.json", "examples/a/one/README.md", "examples/b/two/README.md")],
    ids=["not fetched", "sima-cli install"],
)
def test_force_refuses_a_folder_it_did_not_fetch(tmp_path: Path, files: tuple[str, ...]) -> None:
    for name in files:
        (tmp_path / "sample" / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "sample" / name).write_text("user data")

    result = get_example(tmp_path, make_index(tmp_path), "--ref", "team/demo", "--force", "sample")

    assert result.returncode == 1
    assert files_under(tmp_path / "sample") == set(files)


def test_force_refuses_a_file(tmp_path: Path) -> None:
    (tmp_path / "sample").write_text("user data")

    result = get_example(tmp_path, make_index(tmp_path), "--ref", "team/demo", "--force", "sample")

    assert result.returncode == 1
    assert (tmp_path / "sample").read_text() == "user data"
