"""The host work between YOLO26 and BlazePose: person ROIs, their crops, the pose decode, the
landmark smoothing, the ROI tracker, and the Insight messages.

Mirrors src/cpp/utils/pose.h, so both languages send the same metadata.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

LANDMARK_NAMES = (
    "nose", "left_eye_inner", "left_eye", "left_eye_outer", "right_eye_inner",
    "right_eye", "right_eye_outer", "left_ear", "right_ear", "mouth_left",
    "mouth_right", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_pinky", "right_pinky", "left_index",
    "right_index", "left_thumb", "right_thumb", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle", "left_heel",
    "right_heel", "left_foot_index", "right_foot_index",
)
INPUT_SIZE = 256  # BlazePose input side, in pixels.
# Landmarks, presence, segmentation mask, heatmaps, and world landmarks.
MODEL_OUTPUTS = 5
# The model outputs 39 landmarks; the first 33 are the body.
RAW_LANDMARKS = 39
# MediaPipe's landmark refinement: a landmark moves to the center of its heatmap within REFINE_REACH
# cells, when a cell there reaches REFINE_CONFIDENCE.
HEATMAP_SIZE = 64
REFINE_REACH = 3
REFINE_CONFIDENCE = 0.5
# YOLO26 refreshes a tracked stream this often, so people who enter the scene are found.
REDETECT_PERIOD_S = 0.2
SMOOTHING = 0.5  # Share of the new estimate a matched landmark moves toward.
MIN_MATCH_IOU = 0.15  # Box overlap at which a pose continues the previous frame's pose.


@dataclass(frozen=True)
class Person:
    """A person box in frame pixels."""

    x1: float
    y1: float
    x2: float
    y2: float
    score: float


@dataclass
class Pose:
    """One person's landmarks. `image` rows are (x, y, confidence) in frame pixels, `world` rows
    (x, y, z, confidence) in meters."""

    index: int  # The person's place in the frame's ROI list.
    person: Person
    presence: float
    image: np.ndarray
    world: np.ndarray


def round_half_away(value: float) -> int:
    return math.floor(value + 0.5) if value >= 0.0 else math.ceil(value - 0.5)


def round_away(values: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """Round half away from zero to 1/scale, as the C++ application does."""
    return np.sign(values) * np.floor(np.abs(values) * scale + 0.5) / scale


def people(boxes, max_people: int) -> list[Person]:
    """The highest-scoring person boxes (COCO class 0) of a detector result."""
    found = sorted(
        (box for box in boxes if box.class_id == 0 and math.isfinite(box.score)),
        key=lambda box: box.score,
        reverse=True,
    )
    return [Person(box.x1, box.y1, box.x2, box.y2, box.score) for box in found[:max_people]]


def square_roi(person: Person, scale: float) -> tuple[int, int, int]:
    """The square crop around a person: x, y of its corner and its side, in frame pixels."""
    side = max(1, round_half_away(max(person.x2 - person.x1, person.y2 - person.y1) * scale))
    center_x = (person.x1 + person.x2) * 0.5
    center_y = (person.y1 + person.y2) * 0.5
    return round_half_away(center_x - side * 0.5), round_half_away(center_y - side * 0.5), side


def crop_rgb(y: np.ndarray, uv: np.ndarray, roi: tuple[int, int, int]) -> np.ndarray:
    """The ROI resized to the BlazePose input and converted to RGB. The part of the ROI outside
    the frame is black."""
    x, top, side = roi
    scale = side / INPUT_SIZE
    offset = 0.5 * scale - 0.5  # Aligns pixel centers.
    flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    y_crop = cv2.warpAffine(
        y, np.array([[scale, 0.0, x + offset], [0.0, scale, top + offset]]),
        (INPUT_SIZE, INPUT_SIZE), flags=flags, borderMode=cv2.BORDER_CONSTANT, borderValue=(16,),
    )
    uv_crop = cv2.warpAffine(
        uv, np.array([[scale, 0.0, x * 0.5 + offset], [0.0, scale, top * 0.5 + offset]]),
        (INPUT_SIZE // 2, INPUT_SIZE // 2), flags=flags, borderMode=cv2.BORDER_CONSTANT,
        borderValue=(128, 128),
    )
    return cv2.cvtColorTwoPlane(y_crop, uv_crop, cv2.COLOR_YUV2RGB_NV12)


def padded(values: int) -> int:
    """The MLA pads an output's last axis to a multiple of 8 values."""
    return (values + 7) // 8 * 8


def sigmoid(values: np.ndarray) -> np.ndarray:
    exp = np.exp(-np.abs(values))
    return np.where(values >= 0.0, 1.0 / (1.0 + exp), exp / (1.0 + exp))


def refine(points: np.ndarray, heatmap: np.ndarray) -> np.ndarray:
    """The body landmarks' x, y in crop pixels, each moved to the probability-weighted mean of its
    heatmap logits around it."""
    stride = INPUT_SIZE / HEATMAP_SIZE
    cells = np.trunc(points / stride)
    # A landmark whose cell is not on the heatmap keeps its place.
    landmarks = np.flatnonzero(((cells >= 0) & (cells < HEATMAP_SIZE)).all(axis=1))
    reach = np.arange(-REFINE_REACH, REFINE_REACH + 1)
    columns, rows = cells[landmarks].astype(int).T[:, :, None] + reach
    # Every landmark's window, as (landmark, row, column). Its cells past the edge weigh nothing.
    rows, columns = rows[:, :, None], columns[:, None, :]
    last = HEATMAP_SIZE - 1
    maps = heatmap.reshape(HEATMAP_SIZE, HEATMAP_SIZE, padded(RAW_LANDMARKS))
    logits = maps[rows.clip(0, last), columns.clip(0, last), landmarks[:, None, None]]
    on_map = (rows >= 0) & (rows <= last) & (columns >= 0) & (columns <= last)
    weights = sigmoid(logits.astype(np.float64)) * on_map
    # A window with a NaN fails this comparison too.
    refined = weights.max(axis=(1, 2)) >= REFINE_CONFIDENCE
    weights = weights[refined]
    centers = [
        (weights * cell[refined]).sum(axis=(1, 2)) / weights.sum(axis=(1, 2)) * stride
        for cell in (columns, rows)
    ]
    points = points.copy()
    points[landmarks[refined]] = np.column_stack(centers)
    return points


def decode_pose(
    landmarks: np.ndarray,
    heatmap: np.ndarray,
    world_landmarks: np.ndarray,
    presence: float,
    roi: tuple[int, int, int],
    person: Person,
    index: int,
) -> Pose | None:
    """The 33 body landmarks of one BlazePose result, refined with their heatmaps and mapped from
    the crop to the frame, or None when a landmark is not finite. The outputs are the MLA's own,
    with the last axis padded to a multiple of 8."""
    if (
        landmarks.size != padded(RAW_LANDMARKS * 5)
        or world_landmarks.size != padded(RAW_LANDMARKS * 3)
        or heatmap.size != HEATMAP_SIZE * HEATMAP_SIZE * padded(RAW_LANDMARKS)
    ):
        raise RuntimeError("BlazePose returned outputs of an unexpected size")
    # The padding holds no landmark.
    landmarks = landmarks[: RAW_LANDMARKS * 5]
    world_landmarks = world_landmarks[: RAW_LANDMARKS * 3]
    if not (np.isfinite(landmarks).all() and np.isfinite(world_landmarks).all()):
        return None
    values = np.asarray(landmarks, dtype=np.float64).reshape(RAW_LANDMARKS, 5)[: len(LANDMARK_NAMES)]
    world = np.asarray(world_landmarks, dtype=np.float64).reshape(RAW_LANDMARKS, 3)[
        : len(LANDMARK_NAMES)
    ]
    x, top, side = roi
    scale = side / INPUT_SIZE
    # A landmark's confidence is the lower of its visibility and presence probabilities.
    confidence = np.minimum(sigmoid(values[:, 3]), sigmoid(values[:, 4]))
    points = refine(values[:, :2], heatmap)
    image = np.column_stack((points[:, 0] * scale + x, points[:, 1] * scale + top, confidence))
    return Pose(index, person, presence, image, np.column_stack((world, confidence)))


def box_iou(left: Person, right: Person) -> float:
    width = max(0.0, min(left.x2, right.x2) - max(left.x1, right.x1))
    height = max(0.0, min(left.y2, right.y2) - max(left.y1, right.y1))
    intersection = width * height
    union = (
        (left.x2 - left.x1) * (left.y2 - left.y1)
        + (right.x2 - right.x1) * (right.y2 - right.y1)
        - intersection
    )
    return intersection / union if union > 0.0 else 0.0


class PoseSmoother:
    """One stream's landmark smoothing: a pose that continues one of the previous frame's poses,
    the one whose box overlaps it most, moves SMOOTHING of the way from it."""

    def __init__(self) -> None:
        self.previous: list[Pose] = []

    def smooth(self, poses: list[Pose]) -> list[Pose]:
        used: set[int] = set()
        for pose in poses:
            match, best = -1, MIN_MATCH_IOU
            for index, previous in enumerate(self.previous):
                overlap = 0.0 if index in used else box_iou(pose.person, previous.person)
                if overlap >= best:
                    match, best = index, overlap
            if match < 0:
                continue
            used.add(match)
            previous = self.previous[match]
            pose.image[:, :2] = previous.image[:, :2] + SMOOTHING * (
                pose.image[:, :2] - previous.image[:, :2]
            )
            pose.world[:, :3] = previous.world[:, :3] + SMOOTHING * (
                pose.world[:, :3] - previous.world[:, :3]
            )
        self.previous = poses
        return poses


class RoiTracker:
    """One stream's people to crop. Each frame's landmarks give the next frame's boxes, so a
    tracked stream skips YOLO26, which runs only when nobody is tracked and every
    REDETECT_PERIOD_S."""

    def __init__(self) -> None:
        self.people: list[Person] = []
        self.last_detection_s = -math.inf

    def needs_detection(self, now_s: float) -> bool:
        return not self.people or now_s - self.last_detection_s >= REDETECT_PERIOD_S

    def detected(self, found: list[Person], now_s: float) -> None:
        """A refresh that finds nobody keeps the tracked people; BlazePose presence ends them."""
        self.last_detection_s = now_s
        if found or not self.people:
            self.people = found

    def observe(self, poses: list[Pose], max_people: int) -> None:
        """The boxes around this frame's poses, most present first, for the next frame."""
        boxes = [
            Person(*pose.image[:, :2].min(axis=0), *pose.image[:, :2].max(axis=0), pose.presence)
            for pose in poses
        ]
        self.people = sorted(boxes, key=lambda box: box.score, reverse=True)[:max_people]


def pose_message(poses: list[Pose], stream_id: str) -> dict:
    """The `pose-estimation` data Insight draws over the video, rounded as C++ rounds it."""
    published = []
    for pose in sorted(poses, key=lambda item: item.index):
        person = pose.person
        xy = round_away(pose.image[:, :2]).astype(np.int64).tolist()
        confidence = round_away(pose.image[:, 2], 1000.0).tolist()
        world = round_away(pose.world[:, :3], 1_000_000.0).tolist()
        published.append(
            {
                "id": f"pose_{pose.index + 1}",
                "label": "person",
                "presence": float(round_away(np.float64(pose.presence), 1000.0)),
                "confidence": float(round_away(np.float64(person.score), 1000.0)),
                "bbox": [
                    round_half_away(person.x1),
                    round_half_away(person.y1),
                    round_half_away(max(0.0, person.x2 - person.x1)),
                    round_half_away(max(0.0, person.y2 - person.y1)),
                ],
                "keypoints": [
                    {"name": name, "x": x, "y": y, "confidence": score}
                    for name, (x, y), score in zip(LANDMARK_NAMES, xy, confidence)
                ],
                "world_keypoints": [
                    {"name": name, "x": x, "y": y, "z": z, "confidence": score}
                    for name, (x, y, z), score in zip(LANDMARK_NAMES, world, confidence)
                ],
            }
        )
    return {"stream_id": stream_id, "poses": published}


def world_view_message(pose_data: dict) -> dict:
    """The `auxiliary-visualization` data of Insight's 3D Pose panel: the world landmarks of
    `pose_message`."""
    return {
        "schema_version": 1,
        "id": "world-pose",
        "renderer": "blazepose-3d",
        "title": "3D Pose",
        "stream_id": pose_data["stream_id"],
        "payload": {
            "poses": [
                {"id": pose["id"], "presence": pose["presence"], "keypoints": pose["world_keypoints"]}
                for pose in pose_data["poses"]
            ]
        },
    }
