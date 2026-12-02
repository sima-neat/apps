"""Unit tests of the face recognizer's own logic. tests/cpp/test_unit.cpp runs the same cases in
C++."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from tests.utils.config_cases import load_example_main

EXAMPLE_DIR = Path(__file__).resolve().parents[2]
COMMON_DIR = EXAMPLE_DIR / "src" / "common"

main_module = load_example_main(EXAMPLE_DIR, "face_recognizer_main")
scrfd = main_module.scrfd
recognition = main_module.recognition

pytestmark = pytest.mark.unit


def test_shipped_config_is_usable():
    """The checks the application leaves to its config: the values it reads are usable."""
    config = main_module.Config.load(COMMON_DIR / "config.yaml")
    # The packaged paths reach prebuilt-apps/models from the config file.
    models = EXAMPLE_DIR.parents[2] / "models"
    for key in ("model.path", "app.embedding_model_path"):
        assert (COMMON_DIR / config.string(key)).resolve().parent == models, key
    assert config.string("input.codec") in main_module.RTSP_CODECS
    assert config.string("input.codec") in main_module.DECODE_TYPES
    for key in ("input.width", "input.height", "input.fps", "input.rtsp.latency_ms",
                "inference.frames", "output.insight.video_port_base",
                "output.insight.metadata_port_base"):
        assert config.integer(key) >= 0, key
    # The decode compares logits with log(t / (1 - t)), which needs 0 < t < 1.
    assert 0 < config.number("inference.min_score") < 1
    # Cosine similarities of unit embeddings lie in [-1, 1].
    assert 0 <= config.number("app.match_threshold") <= 1
    assert 0 <= config.number("app.match_margin") <= 1
    assert config.string("app.gallery_dir")
    assert config.string("output.insight.host")


def scrfd_outputs() -> list[np.ndarray]:
    """SCRFD outputs with every anchor below any score: logits, boxes, landmarks per stride."""
    cells = [(scrfd.INPUT_SIZE // stride) ** 2 * scrfd.ANCHORS_PER_CELL for stride in scrfd.STRIDES]
    return (
        [np.full(count, -10.0, dtype=np.float32) for count in cells]
        + [np.zeros((count, 4), dtype=np.float32) for count in cells]
        + [np.zeros((count, 10), dtype=np.float32) for count in cells]
    )


def put_face(outputs, stride_index, row, column, anchor, logit, sides, points):
    stride = scrfd.STRIDES[stride_index]
    index = (row * (scrfd.INPUT_SIZE // stride) + column) * scrfd.ANCHORS_PER_CELL + anchor
    outputs[stride_index][index] = logit
    outputs[3 + stride_index][index] = sides
    outputs[6 + stride_index][index] = points


def test_decode_maps_faces_to_frame_pixels_and_keeps_the_best():
    outputs = scrfd_outputs()
    # Stride 16, cell row 20, column 30: the anchor center is (480, 320) in the model input.
    put_face(outputs, 1, 20, 30, 1, 3.0, [2, 3, 4, 5], [1, 1, -1, 1, 0, 0, 1, -1, -1, -1])
    # A weaker detection of the same face at stride 8, removed by NMS.
    put_face(outputs, 0, 40, 60, 0, 2.0, [4, 6, 8, 10], [0] * 10)
    # A face below min_score (sigmoid(0) = 0.5).
    put_face(outputs, 2, 5, 5, 0, 0.0, [1, 1, 1, 1], [0] * 10)
    # A 1280x720 frame fits the 640x640 input at half size, with 140 rows of bars on top.
    fit = scrfd.letterbox(1280, 720)
    assert (fit.width, fit.height, fit.pad_left, fit.pad_top) == (640, 360, 0, 140)

    faces = scrfd.decode(outputs, fit, 0.6, 10)

    assert len(faces) == 1
    face = faces[0]
    assert face.score == pytest.approx(1 / (1 + np.exp(-3.0)))
    # x: (480 -/+ side * 16) / 0.5, y: (320 -/+ side * 16 - 140) / 0.5.
    assert [face.x1, face.y1, face.x2, face.y2] == pytest.approx([896, 264, 1088, 520])
    assert face.landmarks[0] == pytest.approx([992, 392])
    assert face.landmarks[4] == pytest.approx([928, 328])
    assert face.class_id == -1


def test_decode_returns_at_most_max_faces_best_first():
    outputs = scrfd_outputs()
    put_face(outputs, 2, 2, 2, 0, 1.0, [1, 1, 1, 1], [0] * 10)
    put_face(outputs, 2, 15, 15, 0, 2.0, [1, 1, 1, 1], [0] * 10)
    fit = scrfd.letterbox(640, 640)

    assert [face.score for face in scrfd.decode(outputs, fit, 0.6, 10)] == pytest.approx(
        [1 / (1 + np.exp(-2.0)), 1 / (1 + np.exp(-1.0))]
    )
    assert len(scrfd.decode(outputs, fit, 0.6, 1)) == 1
    # A min_score above 1 keeps no face, in both languages.
    with np.errstate(invalid="ignore"):
        assert scrfd.decode(outputs, fit, 1.5, 10) == []


def test_letterbox_rounds_the_short_side_up_as_core_does():
    """Neat Core 0.6.2 rounds the scaled short side up, so a 1000x563 frame fills 361 rows and
    its boxes start 139 rows down, not 140."""
    fit = scrfd.letterbox(1000, 563)
    assert (fit.width, fit.height, fit.pad_left, fit.pad_top) == (640, 361, 0, 139)
    fit = scrfd.letterbox(563, 1000)
    assert (fit.width, fit.height, fit.pad_left, fit.pad_top) == (361, 640, 139, 0)


def test_photo_input_matches_the_graph_preprocessing():
    """A photo goes through the preprocessing the EV74 gives the frames, so a person's photo and
    the same person in the stream give comparable embeddings."""
    blue = np.zeros((100, 200, 3), dtype=np.uint8)
    blue[:, :, 0] = 255

    pixels, fit = scrfd.photo_input(blue)

    assert pixels.shape == (640, 640, 3) and pixels.dtype == np.float32
    assert (fit.width, fit.height, fit.pad_left, fit.pad_top) == (640, 320, 0, 160)
    # Black bars above and below, and the photo in RGB scaled to [0, 1].
    assert not pixels[:160].any() and not pixels[480:].any()
    assert pixels[320, 320] == pytest.approx([0.0, 0.0, 1.0])


def test_alignment_moves_the_landmarks_onto_the_arcface_template():
    angle = np.deg2rad(25.0)
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    landmarks = recognition.ARCFACE_TEMPLATE @ rotation.T * 1.7 + [400.0, 400.0]

    matrix = recognition.similarity_transform(landmarks)

    moved = landmarks @ matrix[:, :2].T + matrix[:, 2]
    assert moved == pytest.approx(recognition.ARCFACE_TEMPLATE, abs=1e-6)
    crop = recognition.aligned_face(np.full((1000, 1000, 3), 255, np.uint8), landmarks)
    assert crop.shape == (112, 112, 3) and crop.dtype == np.float32
    assert crop == pytest.approx(1.0)


def gallery(*rows) -> recognition.Gallery:
    return recognition.Gallery(
        [f"person{index}" for index in range(len(rows))],
        np.array([recognition.unit(np.array(row, dtype=np.float32)) for row in rows]),
    )


def test_match_names_a_person_only_above_the_threshold_and_with_a_margin():
    people = gallery([1, 0, 0], [0, 1, 0])

    assert recognition.match(np.array([0.9, 0.1, 0.0]), people, 0.55, 0.12) == 0
    assert recognition.match(np.array([0.1, 0.9, 0.0]), people, 0.55, 0.12) == 1
    # Below the threshold: similarity 0.45 to person 0.
    assert recognition.match(np.array([0.45, 0.0, 0.89]), people, 0.55, 0.12) == -1
    # A near tie: 0.74 and 0.67, less than the margin apart.
    assert recognition.match(np.array([0.74, 0.67, 0.0]), people, 0.55, 0.12) == -1
    # One person has no runner-up to tie with.
    assert recognition.match(np.array([1.0, 0.0, 0.0]), gallery([1, 0, 0]), 0.55, 0.12) == 0


def write_photo(path: Path, value: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.full((8, 8, 3), value, np.uint8))


def test_gallery_averages_each_persons_photos_and_skips_photos_without_a_face(
    tmp_path, capsys
):
    write_photo(tmp_path / "Ann" / "front.png", 10)
    write_photo(tmp_path / "Ann" / "side.png", 30)
    write_photo(tmp_path / "Bob" / "front.png", 20)
    write_photo(tmp_path / "Bob" / "blank.png", 0)
    write_photo(tmp_path / "Eve" / "blank.png", 0)
    embeddings = {10: [1.0, 0.0], 30: [0.0, 1.0], 20: [3.0, 4.0]}

    def embed_photo(bgr):
        embedding = embeddings.get(int(bgr[0, 0, 0]))
        return None if embedding is None else np.array(embedding)

    people = recognition.load_gallery(tmp_path, embed_photo)

    assert people.names == ["Ann", "Bob"]
    assert people.embeddings == pytest.approx(np.array([[0.7071068, 0.7071068], [0.6, 0.8]]))
    # The design names each skipped photo, so the customer can replace it.
    warnings = capsys.readouterr().err
    assert str(tmp_path / "Bob" / "blank.png") in warnings
    assert str(tmp_path / "Eve" / "blank.png") in warnings


def test_gallery_without_a_face_stops_the_application(tmp_path):
    write_photo(tmp_path / "Eve" / "blank.png", 0)

    with pytest.raises(RuntimeError, match=str(tmp_path)):
        recognition.load_gallery(tmp_path, lambda bgr: None)
    with pytest.raises(RuntimeError, match="missing"):
        recognition.load_gallery(tmp_path / "missing", lambda bgr: None)
