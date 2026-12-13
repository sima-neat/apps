"""Regression tests for portal image asset discovery and sync."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path


APPS_ROOT = Path(__file__).resolve().parents[2]


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_portal_cards_always_use_category_asset_cover():
    app_jsx = (APPS_ROOT / "portal" / "src" / "App.jsx").read_text()

    assert 'event.currentTarget.src = fallbackImage' in app_jsx
    assert 'src={example.image_path ? `./${example.image_path}` : fallbackImage}' not in app_jsx


def test_portal_markdown_uses_normal_paragraph_flow():
    app_jsx = (APPS_ROOT / "portal" / "src" / "App.jsx").read_text()

    assert "marked.setOptions({ breaks: false });" in app_jsx
    assert "breaks: true" not in app_jsx


def test_portal_code_blocks_preserve_tokens_and_scroll_internally():
    styles = (APPS_ROOT / "portal" / "src" / "styles.css").read_text()
    pre_rule = styles.split(".markdown-body pre {", 1)[1].split("}", 1)[0]
    documentation_rule = styles.split(".example-documentation {", 1)[1].split("}", 1)[0]
    table_rule = styles.split(".markdown-body table {", 1)[1].split("}", 1)[0]

    assert "white-space: pre;" in pre_rule
    assert "word-break: normal;" in pre_rule
    assert "overflow-wrap: normal;" in pre_rule
    assert "overflow-x: auto;" in pre_rule
    assert "max-width: 100%;" in pre_rule
    assert "background: var(--bg-alt);" in pre_rule
    assert "color: var(--text);" in pre_rule
    assert "white-space: pre-wrap;" not in pre_rule
    assert "min-width: 0;" in documentation_rule
    assert "grid-template-columns: minmax(0, 1fr);" in styles
    assert "display: block;" in table_rule
    assert "overflow-x: auto;" in table_rule


def test_generate_catalog_uses_repo_level_portal_assets_for_example():
    module = _load_module(
        "generate_catalog_for_test",
        APPS_ROOT / "scripts" / "generate_catalog.py",
    )

    app_dir = (
        APPS_ROOT
        / "examples"
        / "tracking"
        / "multi-stream-tracker"
    )

    assert module.find_image_path(app_dir) == (
        "portal/assets/examples/tracking/"
        "multi-stream-tracker/image.png"
    )


def test_generate_catalog_gives_the_detail_page_its_topology_image():
    module = _load_module(
        "generate_catalog_for_topology_test",
        APPS_ROOT / "scripts" / "generate_catalog.py",
    )
    app_dir = APPS_ROOT / "examples" / "tracking" / "multi-stream-tracker"

    assert module.find_topology_path(app_dir) == (
        "portal/assets/examples/tracking/multi-stream-tracker/topology.svg"
    )
    assert module.find_topology_path(APPS_ROOT / "examples" / "genai" / "neat-genai-studio") == (
        "portal/assets/examples/genai/neat-genai-studio/topology.svg"
    )
    assert module.find_topology_path(APPS_ROOT / "examples" / "genai" / "missing-example") is None
    single_stream = module.find_topologies(
        APPS_ROOT / "examples" / "object-detection" / "single-stream-object-detector"
    )
    assert [item["label"] for item in single_stream] == ["RTSP", "HTTP MJPEG", "USB MJPEG", "USB YUYV"]
    tracked = module.find_topologies(APPS_ROOT / "examples" / "genai" / "tracked-object-describer")
    assert [item["label"] for item in tracked] == ["MIPI", "USB"]
    patchcore = module.find_topologies(
        APPS_ROOT / "examples" / "anomaly-detection" / "patchcore-anomaly-detector"
    )
    assert [item["label"] for item in patchcore] == ["RTSP", "Image folder"]
    app_jsx = (APPS_ROOT / "portal" / "src" / "App.jsx").read_text(encoding="utf-8")
    assert "example?.topologies" in app_jsx
    assert "example?.topology_path" in app_jsx


def test_generate_catalog_rewrites_readme_preview_images_to_portal_assets(tmp_path):
    module = _load_module(
        "generate_catalog_for_preview_test",
        APPS_ROOT / "scripts" / "generate_catalog.py",
    )

    repo_root = tmp_path / "apps"
    readme = repo_root / "examples" / "tracking" / "demo-example" / "README.md"
    readme.parent.mkdir(parents=True, exist_ok=True)
    readme.write_text(
        "\n".join(
            [
                "# Demo Example",
                "",
                "## Metadata",
                "| Field | Value |",
                "| --- | --- |",
                "| Category | tracking |",
                "| Difficulty | Intermediate |",
                "| Tags | tracking |",
                "| Languages | C++, Python |",
                "| Status | experimental |",
                "| Binary Name | demo-example |",
                "| Model | yolo26m-det-bf16-mla_tess-b1 |",
                "",
                "## Concept",
                "Demo concept.",
                "",
                "## Preview",
                "![Demo](../../../portal/assets/examples/tracking/demo-example/image.png)",
            ]
        )
    )

    asset = (
        repo_root
        / "portal"
        / "assets"
        / "examples"
        / "tracking"
        / "demo-example"
        / "image.png"
    )
    asset.parent.mkdir(parents=True, exist_ok=True)
    asset.write_bytes(b"png")

    module.REPO_ROOT = repo_root
    parsed = module.parse_example(readme)

    assert parsed is not None
    preview = next(section for section in parsed["sections"] if section["slug"] == "preview")
    assert preview["markdown"] == "![Demo](./example-assets/tracking/demo-example/image.png)"
    assert parsed["asset_paths"] == ["portal/assets/examples/tracking/demo-example/image.png"]


def test_sync_portal_assets_copies_repo_level_portal_asset(tmp_path):
    module = _load_module(
        "sync_portal_assets_for_test",
        APPS_ROOT / "scripts" / "sync_portal_assets.py",
    )

    repo_root = tmp_path / "apps"
    portal_public = repo_root / "portal" / "public"
    asset_root = portal_public / "example-assets"
    source_image = (
        repo_root
        / "portal"
        / "assets"
        / "examples"
        / "tracking"
        / "demo-example"
        / "image.png"
    )
    source_image.parent.mkdir(parents=True, exist_ok=True)
    source_image.write_bytes(b"png")

    catalog_path = portal_public / "catalog.json"
    catalog_path.parent.mkdir(parents=True, exist_ok=True)
    catalog_path.write_text(
        json.dumps(
            {
                "examples": [
                    {
                        "id": "tracking/demo-example",
                        "image_path": "portal/assets/examples/tracking/demo-example/image.png",
                    }
                ]
            }
        )
    )

    module.REPO_ROOT = repo_root
    module.PORTAL_PUBLIC = portal_public
    module.CATALOG_PATH = catalog_path
    module.ASSET_ROOT = asset_root

    assert module.main() == 0

    synced_image = asset_root / "tracking" / "demo-example" / "image.png"
    assert synced_image.read_bytes() == b"png"


def test_sync_portal_assets_copies_every_mode_topology(tmp_path):
    module = _load_module(
        "sync_portal_assets_topologies_test",
        APPS_ROOT / "scripts" / "sync_portal_assets.py",
    )

    repo_root = tmp_path / "apps"
    portal_public = repo_root / "portal" / "public"
    asset_root = portal_public / "example-assets"
    source_dir = repo_root / "portal" / "assets" / "examples" / "tracking" / "demo-example"
    source_dir.mkdir(parents=True, exist_ok=True)
    (source_dir / "topology.svg").write_text("<svg>default</svg>", encoding="utf-8")
    (source_dir / "topology-usb.svg").write_text("<svg>usb</svg>", encoding="utf-8")

    catalog_path = portal_public / "catalog.json"
    catalog_path.parent.mkdir(parents=True, exist_ok=True)
    catalog_path.write_text(
        json.dumps(
            {
                "examples": [
                    {
                        "id": "tracking/demo-example",
                        "image_path": None,
                        "topology_path": "portal/assets/examples/tracking/demo-example/topology.svg",
                        "topologies": [
                            {
                                "label": "MIPI",
                                "path": "portal/assets/examples/tracking/demo-example/topology.svg",
                            },
                            {
                                "label": "USB",
                                "path": "portal/assets/examples/tracking/demo-example/topology-usb.svg",
                            },
                        ],
                        "asset_paths": [],
                        "sections": [],
                    }
                ]
            }
        )
    )

    module.REPO_ROOT = repo_root
    module.PORTAL_PUBLIC = portal_public
    module.CATALOG_PATH = catalog_path
    module.ASSET_ROOT = asset_root

    assert module.main() == 0

    assert (asset_root / "tracking" / "demo-example" / "topology.svg").read_text() == "<svg>default</svg>"
    assert (asset_root / "tracking" / "demo-example" / "topology-usb.svg").read_text() == "<svg>usb</svg>"
    synced = json.loads(catalog_path.read_text())["examples"][0]
    assert synced["topologies"] == [
        {"label": "MIPI", "path": "example-assets/tracking/demo-example/topology.svg"},
        {"label": "USB", "path": "example-assets/tracking/demo-example/topology-usb.svg"},
    ]

    updated_catalog = json.loads(catalog_path.read_text())
    assert updated_catalog["examples"][0]["image_path"] == (
        "example-assets/tracking/demo-example/image.png"
    )


def test_sync_portal_assets_copies_readme_linked_assets(tmp_path):
    module = _load_module(
        "sync_portal_assets_for_preview_test",
        APPS_ROOT / "scripts" / "sync_portal_assets.py",
    )

    repo_root = tmp_path / "apps"
    portal_public = repo_root / "portal" / "public"
    asset_root = portal_public / "example-assets"
    source_image = (
        repo_root
        / "portal"
        / "assets"
        / "examples"
        / "tracking"
        / "demo-example"
        / "image.png"
    )
    source_image.parent.mkdir(parents=True, exist_ok=True)
    source_image.write_bytes(b"png")

    catalog_path = portal_public / "catalog.json"
    catalog_path.parent.mkdir(parents=True, exist_ok=True)
    catalog_path.write_text(
        json.dumps(
            {
                "examples": [
                    {
                        "id": "tracking/demo-example",
                        "image_path": None,
                        "asset_paths": ["portal/assets/examples/tracking/demo-example/image.png"],
                        "sections": [
                            {
                                "title": "Preview",
                                "slug": "preview",
                                "markdown": "![Demo](./example-assets/tracking/demo-example/image.png)",
                            }
                        ],
                    }
                ]
            }
        )
    )

    module.REPO_ROOT = repo_root
    module.PORTAL_PUBLIC = portal_public
    module.CATALOG_PATH = catalog_path
    module.ASSET_ROOT = asset_root

    assert module.main() == 0

    synced_image = asset_root / "tracking" / "demo-example" / "image.png"
    assert synced_image.read_bytes() == b"png"


def test_sync_portal_assets_copies_every_mode_topology(tmp_path):
    module = _load_module(
        "sync_portal_assets_topologies_test",
        APPS_ROOT / "scripts" / "sync_portal_assets.py",
    )

    repo_root = tmp_path / "apps"
    portal_public = repo_root / "portal" / "public"
    asset_root = portal_public / "example-assets"
    source_dir = repo_root / "portal" / "assets" / "examples" / "tracking" / "demo-example"
    source_dir.mkdir(parents=True, exist_ok=True)
    (source_dir / "topology.svg").write_text("<svg>default</svg>", encoding="utf-8")
    (source_dir / "topology-usb.svg").write_text("<svg>usb</svg>", encoding="utf-8")

    catalog_path = portal_public / "catalog.json"
    catalog_path.parent.mkdir(parents=True, exist_ok=True)
    catalog_path.write_text(
        json.dumps(
            {
                "examples": [
                    {
                        "id": "tracking/demo-example",
                        "image_path": None,
                        "topology_path": "portal/assets/examples/tracking/demo-example/topology.svg",
                        "topologies": [
                            {
                                "label": "MIPI",
                                "path": "portal/assets/examples/tracking/demo-example/topology.svg",
                            },
                            {
                                "label": "USB",
                                "path": "portal/assets/examples/tracking/demo-example/topology-usb.svg",
                            },
                        ],
                        "asset_paths": [],
                        "sections": [],
                    }
                ]
            }
        )
    )

    module.REPO_ROOT = repo_root
    module.PORTAL_PUBLIC = portal_public
    module.CATALOG_PATH = catalog_path
    module.ASSET_ROOT = asset_root

    assert module.main() == 0

    assert (asset_root / "tracking" / "demo-example" / "topology.svg").read_text() == "<svg>default</svg>"
    assert (asset_root / "tracking" / "demo-example" / "topology-usb.svg").read_text() == "<svg>usb</svg>"
    synced = json.loads(catalog_path.read_text())["examples"][0]
    assert synced["topologies"] == [
        {"label": "MIPI", "path": "example-assets/tracking/demo-example/topology.svg"},
        {"label": "USB", "path": "example-assets/tracking/demo-example/topology-usb.svg"},
    ]


def test_algolia_apps_records_use_examples_source_and_route(tmp_path):
    module = _load_module(
        "sync_algolia_apps_index_for_test",
        APPS_ROOT / "scripts" / "sync_algolia_apps_index.py",
    )

    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(
        json.dumps(
            {
                "examples": [
                    {
                        "id": "tracking/demo-example",
                        "name": "Demo Example",
                        "category": "tracking",
                        "summary": "Tracks people.",
                        "binary_name": "demo-example",
                        "model": "yolo26m-det-bf16-mla_tess-b1",
                        "languages": "C++, Python",
                        "tags": ["tracking", "rtsp"],
                        "readme_path": "examples/tracking/demo-example/README.md",
                        "sections": [
                            {
                                "title": "Concept",
                                "slug": "concept",
                                "markdown": "Use **Neat** to track detections.",
                            }
                        ],
                    }
                ]
            }
        )
    )

    records, summary = module.generate_records(
        catalog_path,
        "https://build.neat.sima.ai/examples",
        module.DEFAULT_MAX_RECORD_BYTES,
    )

    assert summary["count"] == 1
    assert records[0]["source"] == "examples"
    assert records[0]["url"] == "https://build.neat.sima.ai/examples/app/tracking/demo-example"
    assert records[0]["route"] == "/examples/app/tracking/demo-example"
    assert records[0]["hierarchy"]["lvl1"] == "tracking"
    assert "tracking rtsp" in records[0]["content"]
