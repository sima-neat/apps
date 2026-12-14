"""End-to-end test: the tracker's image runs in a container on the DevKit with the settings
`deploy` uses, and reaches Insight with video and tracks as the native run does.

The image comes from the CI build, which builds it from the packaged runtime without a
model. The test loads it with `docker load`, mounts the harness's model folder and its
own config over the image's, as the containerizer skill does for a large model, and is
the Insight of the run: the same checks as the tracker's own suite, so a difference
between the container and the native run shows as a failed check, not a blank channel.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from tests.utils.e2e_config import (
    load_common_config,
    resolve_configured_model_path,
    write_merged_config,
)
from tests.utils.insight_receiver import assert_every_stream_tracked, run_as_insight

sys.path.insert(0, str(Path(__file__).resolve().parent))
from parallel_apps import (
    APPS_ROOT,
    IMAGE_MODELS,
    app_table,
    entrypoint_config,
    image_workdir,
    run_args,
)

# The container this test runs: the multi-stream tracker, whose suite the checks below mirror.
CONTAINER = "neat-tracking"
# The label on the test's containers and images. The CI shard removes what an interrupted
# run left by it before its tests, and the CI build puts it on every image it builds.
TEST_LABEL = "neat-apps-test"
FRAMES = 60


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name, "").strip()
    return int(value) if value else default


def _docker(*args: str) -> tuple[int, str, str]:
    """Run a docker command and return its exit code and output. Popen, not run: the harness
    keeps the output of subprocess.run as the test's logs, and these are not the run."""
    with subprocess.Popen(
        ["docker", *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    ) as process:
        stdout, stderr = process.communicate()
    return process.returncode, stdout, stderr


@pytest.fixture
def docker_image(container_image_dir: Path, skip_unless_e2e_ready):
    """Load the container's image from the run's image folder, and remove it afterwards."""
    image_file = container_image_dir / f"{CONTAINER}.tar"
    skip_unless_e2e_ready(
        image_file.is_file(),
        f"{image_file} not found; CI builds it with scripts/ci/build_container_images.sh",
    )
    returncode, stdout, stderr = _docker("info")
    skip_unless_e2e_ready(
        returncode == 0, f"docker is not usable on this DevKit: {(stderr or stdout).strip()}"
    )
    returncode, stdout, stderr = _docker("load", "--input", str(image_file))
    assert returncode == 0, f"docker load failed:\n{stderr}"
    loaded = re.search(r"^Loaded image: (\S+)$", stdout, re.M)
    assert loaded, f"docker load named no image:\n{stdout}"
    try:
        yield loaded.group(1)
    finally:
        _docker("rmi", "--force", loaded.group(1))


@pytest.mark.e2e
@pytest.mark.parametrize("codec", ["h264", "h265"])
def test_container_sends_video_and_tracks_for_every_stream(
    codec,
    request,
    models_dir,
    skip_unless_e2e_ready,
    tmp_output_dir,
    process_log_dir,
    test_timeout_ms,
    docker_image,
):
    table = app_table()
    assert CONTAINER in table, f"parallel-apps.sh no longer lists {CONTAINER}: {sorted(table)}"
    common_config = APPS_ROOT / "examples" / table[CONTAINER] / "src" / "common" / "config.yaml"
    model_path = resolve_configured_model_path(common_config, models_dir)
    skip_unless_e2e_ready(
        model_path is not None and model_path.is_file(),
        f"{model_path} not found under {models_dir}",
    )
    urls = request.getfixturevalue(f"rtsp_{codec}_urls")[:4]
    skip_unless_e2e_ready(len(urls) >= 2, f"need two {codec} RTSP URLs for a multi-stream run")
    video_port = _env_int("SIMANEAT_APPS_TEST_INSIGHT_VIDEO_PORT", 9000)
    metadata_port = _env_int("SIMANEAT_APPS_TEST_INSIGHT_METADATA_PORT", 9100)

    shipped = load_common_config(common_config)
    classes = {entry["class"] for entry in shipped["tracking"]}
    workdir = image_workdir()
    config = write_merged_config(
        common_config,
        tmp_output_dir.parent / "config.yaml",
        {
            # The model folder is mounted into the image. The labels stay relative to the
            # image's working directory, where the Dockerfile copies support/labels/.
            "model": {
                "path": f"{workdir}/{IMAGE_MODELS}/{model_path.name}",
                "labels": shipped["model"]["labels"],
            },
            "input": {"source": urls, "codec": codec},
            "inference": {"frames": FRAMES},
            # With host networking the container's loopback is this test's.
            "output": {
                "insight": {
                    "host": "127.0.0.1",
                    "video_port_base": video_port,
                    "metadata_port_base": metadata_port,
                }
            },
        },
        models_dir,
    )

    name = f"{TEST_LABEL}-{CONTAINER}-{os.getpid()}"
    command = [
        "docker", "run", "--name", name, "--label", TEST_LABEL,
        "--mount", f"type=bind,src={models_dir},dst={workdir}/{IMAGE_MODELS},readonly",
        "--mount", f"type=bind,src={config},dst={workdir}/{entrypoint_config()},readonly",
        # deploy's settings, for this user: the DevKit account whose group owns the devices.
        *run_args(f"{os.getuid()}:{os.getgid()}"),
        docker_image,
    ]
    try:
        run = run_as_insight(
            command,
            streams=len(urls),
            video_port=video_port,
            metadata_port=metadata_port,
            timeout_s=test_timeout_ms / 1000,
            metadata_type="tracking",
            data_array_key="tracks",
            log_dir=process_log_dir,
        )
    finally:
        # A run the deadline killed left its container running, because the Docker client's
        # exit does not stop it.
        _docker("rm", "--force", name)

    assert_every_stream_tracked(
        run, streams=len(urls), frames=FRAMES, metadata_port=metadata_port, classes=classes
    )
