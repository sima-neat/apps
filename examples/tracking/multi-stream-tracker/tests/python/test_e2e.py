"""End-to-end test: two to four RTSP streams reach Insight as video and tracks, each stream on
its own channel."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from tests.utils.insight_receiver import assert_every_stream_tracked, run_as_insight

EXAMPLE_DIR = Path(__file__).resolve().parents[2]
APPS_ROOT = EXAMPLE_DIR.parents[2]
MAIN_PY = EXAMPLE_DIR / "src" / "python" / "main.py"
DETECTOR = "yolo26m_w8a8_mpk.tar.gz"
FRAMES = 60
CLASSES = {"person", "car"}  # The shipped tracking.


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name, "").strip()
    return int(value) if value else default


def _config(e2e_config_writer, models_dir, urls, codec, video_port, metadata_port) -> Path:
    return e2e_config_writer(
        {
            "model": {"path": str(models_dir / DETECTOR)},
            "input": {"source": urls, "codec": codec},
            "inference": {"frames": FRAMES},
            # This test is the Insight receiver, so the example publishes to loopback.
            "output": {
                "insight": {
                    "host": "127.0.0.1",
                    "video_port_base": video_port,
                    "metadata_port_base": metadata_port,
                }
            },
        }
    )


@pytest.mark.e2e
@pytest.mark.parametrize("codec", ["h264", "h265"])
def test_sends_video_and_tracks_for_every_stream(
    codec,
    request,
    models_dir,
    skip_unless_e2e_ready,
    e2e_config_writer,
    process_log_dir,
    test_timeout_ms,
):
    skip_unless_e2e_ready((models_dir / DETECTOR).is_file(), f"{DETECTOR} not found under {models_dir}")
    urls = request.getfixturevalue(f"rtsp_{codec}_urls")[:4]
    skip_unless_e2e_ready(len(urls) >= 2, f"need two {codec} RTSP URLs for a multi-stream run")
    video_port = _env_int("SIMANEAT_APPS_TEST_INSIGHT_VIDEO_PORT", 9000)
    metadata_port = _env_int("SIMANEAT_APPS_TEST_INSIGHT_METADATA_PORT", 9100)
    config = _config(e2e_config_writer, models_dir, urls, codec, video_port, metadata_port)
    run = run_as_insight(
        [sys.executable, str(MAIN_PY), "--config", str(config)],
        streams=len(urls),
        video_port=video_port,
        metadata_port=metadata_port,
        timeout_s=test_timeout_ms / 1000,
        metadata_type="tracking",
        data_array_key="tracks",
        cwd=APPS_ROOT,
        log_dir=process_log_dir,
    )

    assert_every_stream_tracked(
        run, streams=len(urls), frames=FRAMES, metadata_port=metadata_port, classes=CLASSES
    )
