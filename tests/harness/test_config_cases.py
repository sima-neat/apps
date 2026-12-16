"""Harness self-tests for the shared configuration-test helpers."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from tests.utils.config_cases import config_writer, load_example_main, shipped_config, write_config

pytestmark = pytest.mark.unit


def _write_example(root: Path, example: str, tracker_name: str) -> Path:
    example_dir = root / "examples" / "tracking" / example
    python_dir = example_dir / "src" / "python"
    (python_dir / "utils").mkdir(parents=True)
    (python_dir / "utils" / "__init__.py").write_text("", encoding="utf-8")
    (python_dir / "utils" / "tracker.py").write_text(
        f"class {tracker_name}:\n    pass\n", encoding="utf-8"
    )
    (python_dir / "main.py").write_text(
        f"from utils.tracker import {tracker_name}\n\nTRACKER = {tracker_name}\n",
        encoding="utf-8",
    )
    return example_dir


def test_each_example_imports_its_own_packages(tmp_path):
    # Two examples ship a package of the same name. Loading the second must not hand it
    # the first one's cached copy, and loading is idempotent.
    first_dir = _write_example(tmp_path, "first-tracker", "FirstTracker")
    second_dir = _write_example(tmp_path, "second-tracker", "SecondTracker")

    first = load_example_main(first_dir, "harness_first_tracker_main")
    second = load_example_main(second_dir, "harness_second_tracker_main")

    assert first.TRACKER.__name__ == "FirstTracker"
    assert second.TRACKER.__name__ == "SecondTracker"
    assert load_example_main(first_dir, "harness_first_tracker_main") is first
    assert first.TRACKER.__name__ == "FirstTracker"


def test_write_config_applies_overrides_to_a_copy(tmp_path):
    base = {"model": {"path": "model.tar.gz"}, "source": {"type": "rtsp"}}

    path = write_config(tmp_path, base, [(("source", "type"), "http"), (("model", "path"), "")])

    assert yaml.safe_load(path.read_text(encoding="utf-8")) == {
        "model": {"path": ""},
        "source": {"type": "http"},
    }
    assert base == {"model": {"path": "model.tar.gz"}, "source": {"type": "rtsp"}}


def test_write_config_root_replaces_the_baseline(tmp_path):
    write = config_writer({"model": {"path": "model.tar.gz"}})

    assert yaml.safe_load(write(tmp_path, root=["not", "a", "mapping"]).read_text()) == [
        "not",
        "a",
        "mapping",
    ]
    assert yaml.safe_load(write(tmp_path).read_text()) == {"model": {"path": "model.tar.gz"}}


def test_shipped_config_sets_each_placeholder_to_its_test_value(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(
        "input:\n  source:\n    - <rtsp-url-2>\n"
        "  url: rtsp://<rtsp-source-ip>:<port>/<stream-name>   # <not-a-value>\n"
        "output:\n  host: <insight-host-ip>\n",
        encoding="utf-8",
    )
    config = shipped_config(path)
    assert config.string_list("input.source") == ["rtsp://127.0.0.1/2"]
    assert config.string("input.url") == "rtsp://127.0.0.1:8554/stream"
    assert config.string("output.host") == "127.0.0.1"


def test_shipped_config_names_a_placeholder_without_a_test_value(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("model:\n  path: <new-model-path>\n", encoding="utf-8")
    with pytest.raises(ValueError, match="<new-model-path>, which has no test value"):
        shipped_config(path)


@pytest.mark.parametrize(
    "path",
    sorted(
        path
        for path in (Path(__file__).resolve().parents[2] / "examples").glob("*/*/src/common/*.yaml")
        if path.parts[-4] != "neat-genai-studio"
    ),
    ids=lambda path: f"{path.parts[-4]}/{path.name}",
)
def test_every_shipped_placeholder_has_a_test_value(path):
    shipped_config(path)
