"""Shared pytest fixtures for NEAT Apps example tests."""

import os
import shutil
import signal
import shlex
import subprocess
import time
import warnings
from pathlib import Path
from typing import Any

import pytest

from tests.utils.e2e_config import (
    APPS_ROOT,
    common_config_path_for_test,
    prepare_output_dir,
    resolve_configured_model_path,
    resolve_configured_model_paths,
    section_from_common_config,
    write_merged_config,
)

__all__ = [
    "apps_root",
    "e2e_config_section",
    "models_dir",
    "rtsp_h264_url",
    "rtsp_h264_urls",
    "rtsp_h265_url",
    "rtsp_h265_urls",
    "rtsp_mjpeg_url",
    "rtsp_mjpeg_urls",
    "http_mjpeg_url",
    "http_mjpeg_urls",
    "usb_camera_id",
    "tmp_output_dir",
    "e2e_config_writer",
    "e2e_subprocess_artifacts",
    "e2e_model_path",
    "pytest_generate_tests",
    "run_until_output_files",
    "test_images_dir",
    "test_timeout_ms",
    "require_e2e",
    "skip_unless_e2e_ready",
    "container_image_dir",
    "process_log_dir",
]


def _require_env(key: str, description: str) -> str:
    """Return env var value or skip/fail depending on strict mode."""
    value = os.environ.get(key, "").strip()
    if value:
        return value

    strict = os.environ.get("SIMANEAT_APPS_TEST_REQUIRE_E2E", "") == "1"
    if strict:
        pytest.fail(
            f"{key} is required ({description}) but not set. "
            "Set it or unset SIMANEAT_APPS_TEST_REQUIRE_E2E."
        )
    pytest.skip(f"set {key} ({description}) to run this test")
    raise AssertionError("pytest.skip returned unexpectedly")


@pytest.fixture
def apps_root() -> Path:
    """Return the apps/ repository root."""
    return APPS_ROOT


@pytest.fixture
def e2e_config_section():
    """Return one section from an example's src/common/config.yaml."""

    def _get(example_name: str, section: str) -> dict[str, Any]:
        try:
            return section_from_common_config(example_name, section)
        except (FileNotFoundError, TypeError) as exc:
            pytest.fail(str(exc))

    return _get


def _models_dir_from_env() -> Path:
    raw = os.environ.get("SIMANEAT_APPS_TEST_MODELS_DIR", "").strip()
    return Path(raw) if raw else APPS_ROOT / "models"


@pytest.fixture
def models_dir() -> Path:
    """Resolve SIMANEAT_APPS_TEST_MODELS_DIR (default: models)."""
    return _models_dir_from_env()


def _parametrized_model_path(request) -> Path | None:
    """The model this test instance was generated for, when pytest_generate_tests made one."""
    callspec = getattr(request.node, "callspec", None)
    if callspec is None:
        return None
    return callspec.params.get("e2e_model_path")


def _csv_env(key: str, description: str) -> list[str]:
    raw = _require_env(key, description)
    return [u.strip() for u in raw.split(",") if u.strip()]


@pytest.fixture
def container_image_dir() -> Path:
    """Resolve SIMANEAT_APPS_TEST_CONTAINER_IMAGE_DIR, the folder of the container images
    the Docker e2e suites load, one <container>.tar per container. Skips when unset."""
    return Path(
        _require_env(
            "SIMANEAT_APPS_TEST_CONTAINER_IMAGE_DIR",
            "folder of the container images the Docker e2e suites load",
        )
    )


@pytest.fixture
def rtsp_h264_url() -> str:
    """Resolve SIMANEAT_TEST_RTSP_H264_URL; skip if unset."""
    return _require_env("SIMANEAT_TEST_RTSP_H264_URL", "single RTSP H.264 stream URL")


@pytest.fixture
def rtsp_h264_urls() -> list[str]:
    """Resolve SIMANEAT_TEST_RTSP_H264_URLS; skip if unset."""
    return _csv_env(
        "SIMANEAT_TEST_RTSP_H264_URLS", "comma-separated RTSP H.264 URLs for multistream"
    )


@pytest.fixture
def rtsp_h265_url() -> str:
    """Resolve SIMANEAT_TEST_RTSP_H265_URL; skip if unset."""
    return _require_env("SIMANEAT_TEST_RTSP_H265_URL", "single RTSP H.265 stream URL")


@pytest.fixture
def rtsp_h265_urls() -> list[str]:
    """Resolve SIMANEAT_TEST_RTSP_H265_URLS; skip if unset."""
    return _csv_env(
        "SIMANEAT_TEST_RTSP_H265_URLS", "comma-separated RTSP H.265 URLs for multistream"
    )


@pytest.fixture
def rtsp_mjpeg_url() -> str:
    """Resolve SIMANEAT_TEST_RTSP_MJPEG_URL; skip if unset."""
    return _require_env("SIMANEAT_TEST_RTSP_MJPEG_URL", "single RTSP MJPEG stream URL")


@pytest.fixture
def rtsp_mjpeg_urls() -> list[str]:
    """Resolve SIMANEAT_TEST_RTSP_MJPEG_URLS; skip if unset."""
    return _csv_env(
        "SIMANEAT_TEST_RTSP_MJPEG_URLS", "comma-separated RTSP MJPEG URLs"
    )


def usb_camera_cases(source: dict[str, Any], case_id: str = "usb-camera") -> list[Any]:
    """A USB camera e2e case, collected only when SIMANEAT_TEST_USB_CAMERA names a camera.

    CI runners have no USB camera, and strict e2e fails on any skip, so without the variable
    the case is not collected and a warning names the variable instead.
    """
    if os.environ.get("SIMANEAT_TEST_USB_CAMERA", "").strip():
        return [pytest.param(source, id=case_id)]
    warnings.warn(
        f"{case_id} e2e not collected: set SIMANEAT_TEST_USB_CAMERA to a USB camera ID",
        stacklevel=2,
    )
    return []


@pytest.fixture
def usb_camera_id() -> str:
    """Resolve SIMANEAT_TEST_USB_CAMERA; usb_camera_cases() collects USB cases only when set."""
    value = os.environ.get("SIMANEAT_TEST_USB_CAMERA", "").strip()
    if not value:
        pytest.skip("set SIMANEAT_TEST_USB_CAMERA to a USB camera ID to run this test")
    return value


@pytest.fixture
def http_mjpeg_url() -> str:
    """Resolve SIMANEAT_TEST_HTTP_MJPEG_URL; skip if unset."""
    return _require_env("SIMANEAT_TEST_HTTP_MJPEG_URL", "single HTTP MJPEG stream URL")


@pytest.fixture
def http_mjpeg_urls() -> list[str]:
    """Resolve SIMANEAT_TEST_HTTP_MJPEG_URLS; skip if unset."""
    return _csv_env(
        "SIMANEAT_TEST_HTTP_MJPEG_URLS", "comma-separated HTTP MJPEG URLs"
    )


@pytest.fixture
def tmp_output_dir(request) -> Path:
    """Provide a stable per-test out/ directory, cleared before each run."""
    base_raw = os.environ.get("SIMANEAT_APPS_TEST_OUTPUT_DIR", "").strip()
    base_root = Path(base_raw) if base_raw else APPS_ROOT / "sandbox-test"
    keep_output = os.environ.get("SIMANEAT_APPS_TEST_KEEP_OUTPUT", "").strip() == "1"
    cleanup_needed = not keep_output
    # tests/python/test_e2e.py -> example directory is parents[2]
    test_file = Path(str(request.node.fspath))
    example_name = test_file.parents[2].name
    test_name = request.node.name.replace("/", "_")
    out = prepare_output_dir(base_root, "python", example_name, test_name)
    run_dir = out.parent

    try:
        yield out
    finally:
        if cleanup_needed:
            shutil.rmtree(run_dir, ignore_errors=True)


def _writes_process_logs() -> bool:
    """Whether e2e runs keep command.txt, stdout.log and stderr.log. Off with
    SIMANEAT_APPS_TEST_WRITE_PROCESS_LOGS=0."""
    return os.environ.get("SIMANEAT_APPS_TEST_WRITE_PROCESS_LOGS", "1").strip() != "0"


@pytest.fixture
def process_log_dir(tmp_output_dir) -> Path | None:
    """Where a suite that runs its example itself writes command.txt, stdout.log and
    stderr.log, beside its config, or None when SIMANEAT_APPS_TEST_WRITE_PROCESS_LOGS=0."""
    return tmp_output_dir.parent if _writes_process_logs() else None


@pytest.fixture
def e2e_config_writer(request, tmp_output_dir, models_dir):
    """Write a per-test config by overlaying overrides onto src/common/config.yaml."""

    def _write(overrides: dict[str, Any]) -> Path:
        test_file = Path(str(request.node.fspath))
        common_config = common_config_path_for_test(test_file)
        config_path = tmp_output_dir.parent / "config.yaml"
        return write_merged_config(
            common_config,
            config_path,
            overrides,
            models_dir,
            model_path=_parametrized_model_path(request),
        )

    return _write


@pytest.fixture(autouse=True)
def e2e_subprocess_artifacts(request, monkeypatch):
    """Persist command/stdout/stderr for e2e subprocess runs."""
    if request.node.get_closest_marker("e2e") is None:
        yield
        return

    write_logs = _writes_process_logs()
    base_raw = os.environ.get("SIMANEAT_APPS_TEST_OUTPUT_DIR", "").strip()
    base_root = Path(base_raw) if base_raw else APPS_ROOT / "sandbox-test"
    test_file = Path(str(request.node.fspath))
    example_name = test_file.parents[2].name
    test_name = request.node.name.replace("/", "_")
    run_dir = base_root / "python" / example_name / test_name
    real_run = subprocess.run

    def _format_command(args: Any) -> str:
        if isinstance(args, (list, tuple)):
            return " ".join(shlex.quote(str(part)) for part in args)
        return str(args)

    def _text(value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, bytes):
            return value.decode("utf-8", errors="replace")
        return str(value)

    def _run(*args: Any, **kwargs: Any):
        command = args[0] if args else kwargs.get("args", "")
        if write_logs:
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "command.txt").write_text(_format_command(command) + "\n", encoding="utf-8")
        try:
            result = real_run(*args, **kwargs)
        except Exception as exc:
            if write_logs:
                (run_dir / "stdout.log").write_text("", encoding="utf-8")
                (run_dir / "stderr.log").write_text(
                    f"[test harness] subprocess.run raised {type(exc).__name__}: {exc}\n",
                    encoding="utf-8",
                )
            raise
        if write_logs:
            (run_dir / "stdout.log").write_text(_text(result.stdout), encoding="utf-8")
            (run_dir / "stderr.log").write_text(_text(result.stderr), encoding="utf-8")
        return result

    monkeypatch.setattr(subprocess, "run", _run)
    yield


def _output_sizes(output_dir: Path) -> dict[Path, int]:
    sizes: dict[Path, int] = {}
    for path in output_dir.rglob("*"):
        if not path.is_file() or path.name == "config.yaml":
            continue
        try:
            sizes[path] = path.stat().st_size
        except OSError:
            # The producer is replacing the file right now; treat it as in flight.
            sizes[path] = -1
    return sizes


def _confirm_finished_outputs(
    sizes: dict[Path, int], previous: dict[Path, int] | None, finished: dict[Path, int]
) -> dict[Path, int]:
    """Which output files the producer has demonstrably finished writing.

    The applications write each frame straight to its final path, so a file is
    visible, and already non-empty, before its last byte lands. Counting a file
    on sight lets the poll stop the producer mid-write, and the truncated frame
    then reads as an application failure that the harness caused. A file counts
    only once its size has stopped changing and it decodes as an image, which
    costs one decode per file because the answer is remembered per size.
    """
    # Imported here so the shared fixtures stay importable without OpenCV.
    import cv2

    confirmed = {path: size for path, size in finished.items() if sizes.get(path) == size}
    if previous is None:
        return confirmed

    for path, size in sizes.items():
        if path in confirmed or size <= 0 or previous.get(path) != size:
            continue
        if cv2.imread(str(path)) is not None:
            confirmed[path] = size
    return confirmed


def _discard_unfinished_writes(output_dir: Path, finished: dict[Path, int]) -> None:
    """Drop whatever the producer had not finished when the signal reached it.

    Termination is requested as soon as enough frames are confirmed, so a later
    frame can still be mid-write when SIGTERM arrives and lose its tail. That
    truncation belongs to the harness, not to the application, and the confirmed
    frames already satisfy the count the suite asked for. Nothing is discarded
    when the producer exits on its own, so a crash mid-write is still visible.
    """
    for path, size in _output_sizes(output_dir).items():
        if finished.get(path) != size:
            path.unlink(missing_ok=True)


@pytest.fixture
def e2e_model_path(request, models_dir, skip_unless_e2e_ready) -> Path:
    """Resolve the model path named by src/common/config.yaml under the active models dir."""
    model_path = _parametrized_model_path(request)
    if model_path is None:
        test_file = Path(str(request.node.fspath))
        model_path = resolve_configured_model_path(
            common_config_path_for_test(test_file), models_dir
        )
    skip_unless_e2e_ready(
        model_path is not None and model_path.is_file(),
        f"configured model not found under {models_dir}: {model_path}",
    )
    return model_path


def _model_id(model_path: Path, models_dir: Path | None = None) -> str:
    """The name a generated test gets: a flat model file's stem, or a whole package's name,
    which is the first folder of its `<name>/<variant>/<file>` path under the models dir."""
    if models_dir is not None and model_path.is_relative_to(models_dir):
        parts = model_path.relative_to(models_dir).parts
        if len(parts) > 1:
            return parts[0]
    name = model_path.name
    return name[: -len(".tar.gz")] if name.endswith(".tar.gz") else model_path.stem


def pytest_generate_tests(metafunc) -> None:
    """Run an e2e test once per model its suite is scoped to.

    The scope's first selected model is the suite's model. When
    SIMANEAT_APPS_TEST_MODEL_VARIANTS=1 adds the scope's ``variants``, a test that takes
    ``e2e_model_path`` is generated once per model and named after it, and the config
    writer uses that model. With a single model in play nothing about the test changes.
    """
    if "e2e_model_path" not in metafunc.fixturenames:
        return
    test_file = Path(str(getattr(metafunc.definition, "path", metafunc.definition.fspath)))
    common_config = common_config_path_for_test(test_file)
    if not common_config.is_file():
        return
    models_dir = _models_dir_from_env()
    model_paths = resolve_configured_model_paths(common_config, models_dir)
    if len(model_paths) < 2:
        return
    metafunc.parametrize(
        "e2e_model_path",
        model_paths,
        indirect=True,
        ids=[_model_id(path, models_dir) for path in model_paths],
    )


class StoppedProcess(subprocess.CompletedProcess):
    """A CompletedProcess that also records whether the harness stopped the
    application, and with which signal, so a test can tell "exited 130 because it
    handled our SIGINT" from "exited 130 for its own reasons"."""

    def __init__(self, args, returncode, stdout, stderr, *, stopped_by_harness: bool, stop_signal: int | None):
        super().__init__(args, returncode, stdout, stderr)
        self.stopped_by_harness = stopped_by_harness
        self.stop_signal = stop_signal


@pytest.fixture
def run_until_output_files(request):
    """Run a process until the requested number of output files exists."""

    write_logs = _writes_process_logs()
    base_raw = os.environ.get("SIMANEAT_APPS_TEST_OUTPUT_DIR", "").strip()
    base_root = Path(base_raw) if base_raw else APPS_ROOT / "sandbox-test"
    test_file = Path(str(request.node.fspath))
    example_name = test_file.parents[2].name
    test_name = request.node.name.replace("/", "_")
    run_dir = base_root / "python" / example_name / test_name

    def _format_command(args: list[str]) -> str:
        return " ".join(shlex.quote(str(part)) for part in args)

    def _write_artifacts(command: list[str], stdout: str, stderr: str) -> None:
        if not write_logs:
            return
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "command.txt").write_text(_format_command(command) + "\n", encoding="utf-8")
        (run_dir / "stdout.log").write_text(stdout, encoding="utf-8")
        (run_dir / "stderr.log").write_text(stderr, encoding="utf-8")

    def _stop(process: subprocess.Popen[str]) -> tuple[str, str, int]:
        """Stop the application the way an operator would, then escalate.

        SIGINT is what every application here handles: the Python ones through
        KeyboardInterrupt, closing their run in a finally and exiting 130, the
        C++ ones through a handler that ends their loop and exits 0. SIGTERM and
        SIGKILL are only for an application that ignores it, and the signal that
        finally ended it is reported so a test can tell the two apart.
        """
        for sig, grace_s in ((signal.SIGINT, 10.0), (signal.SIGTERM, 5.0)):
            process.send_signal(sig)
            try:
                stdout, stderr = process.communicate(timeout=grace_s)
                return stdout, stderr, sig
            except subprocess.TimeoutExpired:
                continue
        process.kill()
        stdout, stderr = process.communicate()
        return stdout, stderr, signal.SIGKILL

    def _run(
        command: list[str],
        output_dir: Path,
        expected_files: int,
        timeout_s: float,
        cwd: str,
    ) -> subprocess.CompletedProcess[str]:
        process = subprocess.Popen(
            command,
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        deadline = time.monotonic() + timeout_s
        previous_sizes: dict[Path, int] | None = None
        finished: dict[Path, int] = {}
        while True:
            if expected_files > 0:
                sizes = _output_sizes(output_dir)
                finished = _confirm_finished_outputs(sizes, previous_sizes, finished)
                previous_sizes = sizes
                if len(finished) >= expected_files:
                    stdout, stderr, stop_signal = _stop(process)
                    _discard_unfinished_writes(output_dir, finished)
                    _write_artifacts(command, stdout, stderr)
                    # The real exit status, not a stand-in 0: whether the
                    # application shut down cleanly is part of what the test
                    # proves. assert_exited_cleanly knows what "clean" means here.
                    return StoppedProcess(
                        command,
                        process.returncode,
                        stdout,
                        stderr,
                        stopped_by_harness=True,
                        stop_signal=stop_signal,
                    )

            returncode = process.poll()
            if returncode is not None:
                stdout, stderr = process.communicate()
                _write_artifacts(command, stdout, stderr)
                return StoppedProcess(
                    command, returncode, stdout, stderr, stopped_by_harness=False, stop_signal=None
                )

            if time.monotonic() >= deadline:
                stdout, stderr, stop_signal = _stop(process)
                stderr += f"\n[test_process] killed after timeout ({int(timeout_s * 1000)}ms)"
                _write_artifacts(command, stdout, stderr)
                return StoppedProcess(
                    command, -1, stdout, stderr, stopped_by_harness=False, stop_signal=stop_signal
                )

            time.sleep(0.1)

    return _run


@pytest.fixture
def test_images_dir() -> Path:
    """Return the path to bundled test images."""
    raw = os.environ.get("SIMANEAT_APPS_TEST_INPUT_DIR", "").strip()
    return Path(raw) if raw else APPS_ROOT / "assets/datasets-test/coco"


@pytest.fixture
def test_timeout_ms() -> int:
    """Resolve SIMANEAT_APPS_TEST_TIMEOUT_MS (default: 180000)."""
    raw = os.environ.get("SIMANEAT_APPS_TEST_TIMEOUT_MS", "180000").strip()
    return int(raw)


@pytest.fixture
def require_e2e() -> bool:
    """True when strict mode is enabled for e2e tests."""
    return os.environ.get("SIMANEAT_APPS_TEST_REQUIRE_E2E", "").strip() == "1"


@pytest.fixture
def skip_unless_e2e_ready(require_e2e):
    """Skip in local mode or fail in strict mode when a prerequisite is missing."""

    def _check(condition: bool, reason: str) -> None:
        if condition:
            return
        if require_e2e:
            pytest.fail(reason)
        pytest.skip(reason)

    return _check
