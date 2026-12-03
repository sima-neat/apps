"""Contract tests for the shared e2e output assertions.

These guard the helpers themselves: an assertion that cannot fail is worse than
no assertion, because it reads like coverage. Each test drives the helper with
output an application would produce when it is broken in a way the previous
`st_size > 0` check waved through.

The harness side of the same contract is here too, because the assertions are
only about the application if the harness stopped it between writes.
"""

import builtins
import importlib
import sys
import tempfile
from pathlib import Path

import pytest

# The frames these tests write and decode need NumPy and OpenCV. Missing either
# is a prerequisite problem, not a traceback at collection: skip with the
# package named, and let tests/test.sh --strict turn that skip into a failure.
np = pytest.importorskip("numpy", reason="the harness self-tests build frames with NumPy")
cv2 = pytest.importorskip("cv2", reason="the harness self-tests decode frames with OpenCV")

from tests.utils.output_assertions import (
    assert_every_stream_advances,
    assert_frames_decode,
    assert_saved_frames_are_usable,
    assert_streamed_frames_are_usable,
    group_frames_by_stream,
    saved_image_files,
    supported_image_files,
)
from tests.utils.process_assertions import assert_exited_cleanly
from tests.utils.pytest_fixtures import (
    _confirm_finished_outputs,
    _discard_unfinished_writes,
    _output_sizes,
)

# Marked `unit` so tests/test.sh --unit runs this file: it needs no hardware and
# no model, only the helper it tests. It lives apart from the repository
# contract tests under tests/scripts, which need a source checkout.
pytestmark = pytest.mark.unit


# A producer that takes a visible amount of time over each frame, the way a
# large JPEG does on a loaded device, and keeps running afterwards like the
# streaming applications do. Anything that stops it on first sight of a file
# catches one of these part-written.
_SLOW_PRODUCER = """
import sys
import time
from pathlib import Path

import cv2
import numpy as np

out = Path(sys.argv[1])
try:
    for index in range(40):
        image = np.full((48, 64, 3), (index * 11) % 255, dtype=np.uint8)
        data = cv2.imencode(".jpg", image)[1].tobytes()
        with open(out / f"stream_{index % 2}_frame_{index}.jpg", "wb") as handle:
            handle.write(data[: len(data) // 2])
            handle.flush()
            time.sleep(0.3)
            handle.write(data[len(data) // 2 :])
        time.sleep(0.2)
    time.sleep(60)
except KeyboardInterrupt:
    # Like the applications: the harness stops with SIGINT, and a clean stop
    # exits 130 after the shutdown path has run.
    sys.exit(130)
"""


def _write_frame(path, *, shade=0, size=(64, 48)):
    width, height = size
    image = np.full((height, width, 3), shade, dtype=np.uint8)
    assert cv2.imwrite(str(path), image)
    return image


class TestSavedImageFiles:
    def test_files_that_are_not_images_are_not_counted_as_output(self, tmp_path):
        _write_frame(tmp_path / "frame_1.jpg")
        (tmp_path / "config.yaml").write_text("source: {}\n")
        (tmp_path / "detections.json").write_text('{"images": []}\n')

        files = saved_image_files(tmp_path)

        assert [path.name for path in files] == ["frame_1.jpg"]

    def test_nested_output_directories_are_included(self, tmp_path):
        (tmp_path / "stream0").mkdir()
        _write_frame(tmp_path / "stream0" / "frame_1.jpg")

        assert len(saved_image_files(tmp_path)) == 1


class TestAssertFramesDecode:
    def test_truncated_file_is_rejected_although_it_is_not_empty(self, tmp_path):
        path = tmp_path / "frame_1.jpg"
        _write_frame(path)
        data = path.read_bytes()
        path.write_bytes(data[: len(data) // 3])

        assert path.stat().st_size > 0, "precondition: the old check would pass this"
        with pytest.raises(AssertionError, match="does not decode"):
            assert_frames_decode([path])

    def test_non_image_content_is_rejected(self, tmp_path):
        path = tmp_path / "frame_1.jpg"
        path.write_text("this is not a JPEG")

        with pytest.raises(AssertionError, match="does not decode"):
            assert_frames_decode([path])

    def test_degenerate_dimensions_are_rejected(self, tmp_path):
        path = tmp_path / "frame_1.jpg"
        _write_frame(path, size=(8, 8))

        with pytest.raises(AssertionError, match="implausible"):
            assert_frames_decode([path], min_side=16)

    def test_no_output_at_all_is_rejected(self):
        with pytest.raises(AssertionError, match="no output frames"):
            assert_frames_decode([])

    def test_valid_frames_are_returned_for_further_assertions(self, tmp_path):
        paths = [tmp_path / f"frame_{i}.jpg" for i in range(3)]
        for index, path in enumerate(paths):
            _write_frame(path, shade=index * 40)

        frames = assert_frames_decode(paths)

        assert len(frames) == 3
        assert all(frame.shape == (48, 64, 3) for frame in frames)


class TestAssertFramesAdvance:
    def test_a_stalled_pipeline_writing_one_frame_repeatedly_is_rejected(self, tmp_path):
        paths = [tmp_path / f"frame_{i}.jpg" for i in range(4)]
        for path in paths:
            _write_frame(path, shade=120)

        frames = assert_frames_decode(paths)
        with pytest.raises(AssertionError, match="not advancing"):
            assert_every_stream_advances(frames, paths)

    def test_frames_that_differ_are_accepted(self, tmp_path):
        paths = [tmp_path / f"frame_{i}.jpg" for i in range(3)]
        for index, path in enumerate(paths):
            _write_frame(path, shade=index * 60)

        frames = assert_frames_decode(paths)
        assert_every_stream_advances(frames, paths)

    def test_a_single_frame_run_is_not_treated_as_stalled(self, tmp_path):
        path = tmp_path / "frame_1.jpg"
        _write_frame(path)

        assert_every_stream_advances(assert_frames_decode([path]), [path])


class TestAssertEveryStreamAdvances:
    """A multi-stream run writes every stream into one directory.

    Whole-directory comparison is satisfied by a single moving stream, so these
    drive the helper with the output of a run where only some streams work.
    """

    def _write_streams(self, tmp_path, shades_per_stream):
        for stream, shades in enumerate(shades_per_stream):
            for index, shade in enumerate(shades):
                _write_frame(tmp_path / f"stream_{stream}_frame_{index}.jpg", shade=shade)

    def test_a_frozen_stream_beside_an_advancing_one_is_rejected(self, tmp_path):
        self._write_streams(tmp_path, [[100, 100, 100], [0, 60, 120]])

        with pytest.raises(AssertionError, match=r"stream 0 .*not advancing"):
            assert_streamed_frames_are_usable(tmp_path, 6)

    def test_a_stream_showing_its_own_static_image_is_rejected(self, tmp_path):
        self._write_streams(tmp_path, [[0, 60, 120], [200, 200, 200]])

        with pytest.raises(AssertionError, match=r"stream 1 .*not advancing"):
            assert_streamed_frames_are_usable(tmp_path, 6)

    def test_every_stream_advancing_is_accepted(self, tmp_path):
        self._write_streams(tmp_path, [[0, 60, 120], [10, 70, 130]])

        assert len(assert_streamed_frames_are_usable(tmp_path, 6)) == 6

    def test_frames_are_grouped_by_the_stream_named_in_their_filename(self, tmp_path):
        self._write_streams(tmp_path, [[0, 60], [10, 70, 130]])
        paths = saved_image_files(tmp_path)

        groups = group_frames_by_stream(paths, assert_frames_decode(paths))

        assert {label: len(group) for label, group in groups.items()} == {
            "stream 0": 2,
            "stream 1": 3,
        }

    def test_frames_without_a_stream_in_their_name_stay_one_group(self, tmp_path):
        for index in range(3):
            _write_frame(tmp_path / f"frame_{index}.jpg", shade=index * 60)
        paths = saved_image_files(tmp_path)

        groups = group_frames_by_stream(paths, assert_frames_decode(paths))

        assert [len(group) for group in groups.values()] == [3]


class TestBatchOutputIsNotHeldToMotion:
    """A batch run owes one output per input, not motion.

    A directory of images is whatever the caller pointed the application at.
    Two identical inputs correctly produce two identical outputs, so the
    advancement check that a looping stream earns would report a working
    offline application as a stalled pipeline.
    """

    def test_identical_outputs_from_identical_inputs_are_accepted(self, tmp_path):
        for index in range(3):
            _write_frame(tmp_path / f"image_{index}_depth.png", shade=90)

        assert len(assert_saved_frames_are_usable(tmp_path, 3)) == 3

    def test_a_truncated_batch_output_is_still_rejected(self, tmp_path):
        _write_frame(tmp_path / "image_0_depth.png", shade=90)
        path = tmp_path / "image_1_depth.png"
        _write_frame(path, shade=90)
        data = path.read_bytes()
        path.write_bytes(data[: len(data) // 3])

        with pytest.raises(AssertionError, match="does not decode"):
            assert_saved_frames_are_usable(tmp_path, 2)

    def test_a_degenerate_batch_output_is_still_rejected(self, tmp_path):
        _write_frame(tmp_path / "image_0_depth.png", size=(8, 8))

        with pytest.raises(AssertionError, match="implausible"):
            assert_saved_frames_are_usable(tmp_path, 1)


class TestSupportedImageFiles:
    """Batch suites size their expectation from the directory they hand over.

    A minimum of one lets an application that annotates the first image and
    exits cleanly pass: the single output decodes, and advancement is not
    asked of a batch at all.
    """

    def test_only_the_suffixes_the_applications_accept_are_counted(self, tmp_path):
        for name in ("a.jpg", "b.JPEG", "c.png", "d.bmp"):
            _write_frame(tmp_path / name)
        (tmp_path / "notes.txt").write_text("not an image")
        (tmp_path / "labels.json").write_text("{}")
        (tmp_path / "nested").mkdir()

        assert [path.name for path in supported_image_files(tmp_path)] == [
            "a.jpg",
            "b.JPEG",
            "c.png",
            "d.bmp",
        ]

    def test_an_application_that_stops_after_the_first_image_is_rejected(self, tmp_path):
        input_dir = tmp_path / "in"
        input_dir.mkdir()
        for index in range(4):
            _write_frame(input_dir / f"image_{index}.jpg", shade=index * 50)
        output_dir = tmp_path / "out"
        output_dir.mkdir()
        _write_frame(output_dir / "image_0_depth.png", shade=0)

        with pytest.raises(AssertionError, match="expected at least 4 saved frames, got 1"):
            assert_saved_frames_are_usable(
                output_dir, len(supported_image_files(input_dir))
            )


class TestOutputCompletion:
    """The harness has to stop the producer between writes, not during one.

    These assertions are only about the application if the frames on disk are
    the ones it finished writing. `run_until_output_files` polls while the
    application writes frames straight to their final paths, so that is where a
    truncated frame would come from, and the decode assertion would blame it on
    the application.
    """

    def _truncate(self, path):
        data = path.read_bytes()
        path.write_bytes(data[: len(data) // 3])

    def test_a_file_seen_only_once_is_not_confirmed(self, tmp_path):
        _write_frame(tmp_path / "frame_0.jpg")

        assert _confirm_finished_outputs(_output_sizes(tmp_path), None, {}) == {}

    def test_a_file_still_growing_is_not_confirmed(self, tmp_path):
        path = tmp_path / "frame_0.jpg"
        _write_frame(path)
        previous = _output_sizes(tmp_path)
        _write_frame(path, size=(128, 96))

        assert _confirm_finished_outputs(_output_sizes(tmp_path), previous, {}) == {}

    def test_a_file_that_holds_still_but_does_not_decode_is_not_confirmed(self, tmp_path):
        path = tmp_path / "frame_0.jpg"
        _write_frame(path)
        self._truncate(path)
        previous = _output_sizes(tmp_path)

        assert _confirm_finished_outputs(_output_sizes(tmp_path), previous, {}) == {}

    def test_a_file_that_holds_still_and_decodes_is_confirmed(self, tmp_path):
        path = tmp_path / "frame_0.jpg"
        _write_frame(path)
        previous = _output_sizes(tmp_path)

        finished = _confirm_finished_outputs(_output_sizes(tmp_path), previous, {})

        assert finished == {path: path.stat().st_size}

    def test_a_confirmed_file_that_changes_again_is_unconfirmed(self, tmp_path):
        path = tmp_path / "frame_0.jpg"
        _write_frame(path)
        previous = _output_sizes(tmp_path)
        finished = _confirm_finished_outputs(_output_sizes(tmp_path), previous, {})
        _write_frame(path, size=(128, 96))

        assert _confirm_finished_outputs(_output_sizes(tmp_path), None, finished) == {}

    def test_a_frame_written_during_shutdown_is_discarded(self, tmp_path):
        _write_frame(tmp_path / "frame_0.jpg")
        finished = _confirm_finished_outputs(
            _output_sizes(tmp_path), _output_sizes(tmp_path), {}
        )
        # The frame the producer had started when our SIGTERM reached it.
        _write_frame(tmp_path / "frame_1.jpg")
        self._truncate(tmp_path / "frame_1.jpg")

        _discard_unfinished_writes(tmp_path, finished)

        assert [path.name for path in saved_image_files(tmp_path)] == ["frame_0.jpg"]

    def test_confirmed_frames_survive_the_discard(self, tmp_path):
        for index in range(2):
            _write_frame(tmp_path / f"frame_{index}.jpg", shade=index * 60)
        finished = _confirm_finished_outputs(
            _output_sizes(tmp_path), _output_sizes(tmp_path), {}
        )

        _discard_unfinished_writes(tmp_path, finished)

        assert len(saved_image_files(tmp_path)) == 2

    def test_a_slow_producer_is_never_stopped_part_way_through_a_frame(
        self, tmp_path, run_until_output_files
    ):
        producer = tmp_path / "producer.py"
        producer.write_text(_SLOW_PRODUCER)
        output_dir = tmp_path / "out"
        output_dir.mkdir()

        result = run_until_output_files(
            [sys.executable, str(producer), str(output_dir)],
            output_dir,
            4,
            60.0,
            cwd=str(tmp_path),
        )

        assert_exited_cleanly(result)
        assert_saved_frames_are_usable(output_dir, 4)


class TestAssertSavedFramesAreUsable:
    def test_too_few_frames_is_reported_with_both_counts(self, tmp_path):
        _write_frame(tmp_path / "frame_1.jpg")

        with pytest.raises(AssertionError, match="expected at least 3 saved frames, got 1"):
            assert_saved_frames_are_usable(tmp_path, 3)

    def test_a_healthy_run_passes_and_returns_its_frames(self, tmp_path):
        for index in range(3):
            _write_frame(tmp_path / f"frame_{index}.jpg", shade=index * 50)

        paths = assert_saved_frames_are_usable(tmp_path, 3)

        assert len(paths) == 3


class TestStalledStreamWithOneFrame:
    """A stream that saves one frame and stops is a stall, not a short run.

    Without a configured stream count the helper cannot tell "this stream wrote
    one frame" from "this run only ever writes one frame", so a one-frame group
    is skipped. The multi-stream suites know how many streams they configured,
    and passing that turns the ambiguity into a failure.
    """

    def _mixed_streams(self, tmp_path):
        # stream 0 stalls after one frame; stream 1 runs normally.
        _write_frame(tmp_path / "stream_0_frame_1.jpg", shade=10)
        for index, shade in enumerate((20, 60, 100), start=1):
            _write_frame(tmp_path / f"stream_1_frame_{index}.jpg", shade=shade)

    def test_a_one_frame_stream_passes_when_no_count_is_given(self, tmp_path):
        """The pre-existing behaviour, kept for the single-stream suites."""
        self._mixed_streams(tmp_path)

        assert_streamed_frames_are_usable(tmp_path, 4)

    def test_a_one_frame_stream_fails_when_the_count_is_given(self, tmp_path):
        self._mixed_streams(tmp_path)

        with pytest.raises(AssertionError, match="one frame cannot show the stream advancing"):
            assert_streamed_frames_are_usable(tmp_path, 4, streams=2)

    def test_a_stream_that_saved_nothing_is_reported(self, tmp_path):
        for index, shade in enumerate((20, 60, 100), start=1):
            _write_frame(tmp_path / f"stream_1_frame_{index}.jpg", shade=shade)

        with pytest.raises(AssertionError, match="expected frames from 2 streams, got 1"):
            assert_streamed_frames_are_usable(tmp_path, 3, streams=2)

    def test_two_healthy_streams_pass_with_the_count(self, tmp_path):
        for stream in (0, 1):
            for index, shade in enumerate((20, 60, 100), start=1):
                _write_frame(tmp_path / f"stream_{stream}_frame_{index}.jpg", shade=shade)

        assert_streamed_frames_are_usable(tmp_path, 6, streams=2)


class TestHelperImportsWithoutOpenCV:
    def test_the_module_imports_when_opencv_is_missing(self, monkeypatch):
        """A suite that cannot run e2e still imports this during collection.

        On an interpreter with pytest and PyYAML but no OpenCV, the suite's own
        `_runtime_deps_ready()` guard is what should skip the test. If this
        module needed cv2 to import, that supported skip would instead be a
        collection error naming the wrong cause.
        """
        real_import = builtins.__import__

        def without_cv2(name, *args, **kwargs):
            if name == "cv2" or name.startswith("cv2."):
                raise ModuleNotFoundError("No module named 'cv2'")
            return real_import(name, *args, **kwargs)

        monkeypatch.delitem(sys.modules, "tests.utils.output_assertions", raising=False)
        monkeypatch.delitem(sys.modules, "cv2", raising=False)
        monkeypatch.setattr(builtins, "__import__", without_cv2)

        module = importlib.import_module("tests.utils.output_assertions")

        # The functions that do not decode stay usable without OpenCV.
        assert module.supported_image_files(Path(tempfile.gettempdir())) is not None
