"""The reference and live frames joined in NV12 with one colored line per match, and the counts
of the frames sent. Mirrors utils/nv12_compose.h."""

from __future__ import annotations

import collections
import functools
import time
from dataclasses import dataclass, field
from typing import NamedTuple

import cv2
import numpy as np

# Line colors, from red at the match threshold to green at score 1. Each color's lines are drawn
# in one call, without anti-aliasing.
COLOR_STEPS = 16
# Line thickness in luma pixels (chroma is half resolution, so its lines use thickness 1).
LINE_THICKNESS = 2
# Each match also gets a dot at both ends, a square of this radius in luma pixels. All dots are set
# in one numpy assignment, because an OpenCV call per dot holds the GIL too long.
DOT_RADIUS = 3
# The summary's inlier ratio samples every tenth frame, as RANSAC is too slow for every frame.
INLIER_SAMPLE_INTERVAL = 10
# Frames the displayed rate is measured over.
FPS_WINDOW = 30
# The encoder reads NV12 with a row pitch that is a multiple of 64 bytes and a row count that is a
# multiple of 8.
ENCODER_PITCH_ALIGNMENT = 64
ENCODER_ROW_ALIGNMENT = 8


class Rendered(NamedTuple):
    """A composed NV12 frame, its match count (None when not matched), and its inlier ratio
    (None when not sampled)."""

    canvas: np.ndarray
    match_count: int | None
    inlier_ratio: float | None


@dataclass
class MatchStats:
    """What the example sent, for the summary line and the displayed rate."""

    frames: int = 0
    matched_frames: int = 0
    total_matches: int = 0
    inlier_sum: float = 0.0
    inlier_samples: int = 0
    first_sent_s: float = 0.0
    last_sent_s: float = 0.0
    recent_sent_s: collections.deque = field(
        default_factory=lambda: collections.deque(maxlen=FPS_WINDOW)
    )

    def record(self, rendered: Rendered) -> None:
        now = time.perf_counter()
        if not self.frames:
            self.first_sent_s = now
        self.frames += 1
        self.last_sent_s = now
        self.recent_sent_s.append(now)
        if rendered.match_count is not None:
            self.matched_frames += 1
            self.total_matches += rendered.match_count
        if rendered.inlier_ratio is not None:
            self.inlier_sum += rendered.inlier_ratio
            self.inlier_samples += 1

    def recent_fps(self) -> float:
        times = self.recent_sent_s
        return (len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 else 0.0

    def summary(self) -> str:
        average = self.total_matches / self.matched_frames if self.matched_frames else 0.0
        inliers = self.inlier_sum / self.inlier_samples if self.inlier_samples else 0.0
        elapsed = self.last_sent_s - self.first_sent_s
        fps = (self.frames - 1) / elapsed if elapsed > 0 else 0.0
        return (
            f"frames={self.frames} matched={self.matched_frames} "
            f"skipped={self.frames - self.matched_frames} average_matches={average:.1f} "
            f"inlier_ratio={inliers:.2f} output_fps={fps:.1f}"
        )


def nv12_height(nv12: np.ndarray) -> int:
    return nv12.shape[0] * 2 // 3


def luma_plane(nv12: np.ndarray) -> np.ndarray:
    """The frame's gray image [H, W, 1]."""
    return nv12[: nv12_height(nv12), :, None]


def nv12_from_planes(
    payload: bytes,
    width: int,
    height: int,
    y_offset: int,
    y_stride: int,
    uv_offset: int,
    uv_stride: int,
    nv16: bool,
) -> np.ndarray:
    """A decoded frame as one NV12 array [3H/2, W], its luma rows then its interleaved chroma
    rows, read past the decoder's padding. NV16, which 4:2:2 MJPEG decodes to, keeps every other
    chroma row."""

    def plane(offset: int, stride: int, rows: int) -> np.ndarray:
        return np.ndarray((rows, width), np.uint8, payload, offset, (stride, 1))

    chroma_stride = 2 * uv_stride if nv16 else uv_stride
    return np.concatenate(
        [plane(y_offset, y_stride, height), plane(uv_offset, chroma_stride, height // 2)]
    )


def pad_nv12_for_encoder(nv12: np.ndarray) -> tuple[np.ndarray, int, int]:
    """The frame in the encoder's layout, zero-padded where it is not aligned, with its row pitch
    in bytes and its luma row count. The chroma rows start at `pitch * rows`."""
    height, width = nv12_height(nv12), nv12.shape[1]
    pitch = -(-width // ENCODER_PITCH_ALIGNMENT) * ENCODER_PITCH_ALIGNMENT
    rows = -(-height // ENCODER_ROW_ALIGNMENT) * ENCODER_ROW_ALIGNMENT
    if (pitch, rows) == (width, height):
        return nv12, pitch, rows
    aligned = np.zeros((rows * 3 // 2, pitch), np.uint8)
    aligned[:height, :width] = nv12[:height]
    aligned[rows : rows + height // 2, :width] = nv12[height:]
    return aligned, pitch, rows


def color_steps(scores: np.ndarray, threshold: float) -> np.ndarray:
    """Each score's color step, 0 (red) at the match threshold to COLOR_STEPS - 1 (green) at 1."""
    strength = np.clip((scores - threshold) / (1.0 - threshold), 0.0, 1.0)
    return np.rint(strength * (COLOR_STEPS - 1)).astype(int)


def step_color(step: int) -> tuple[int, int, int]:
    """The step's BGR color."""
    strength = step / (COLOR_STEPS - 1)
    return (0, round(255 * strength), round(255 * (1 - strength)))


@functools.cache
def nv12_color(bgr: tuple[int, int, int]) -> tuple[int, tuple[int, int]]:
    """A BGR color's luma and (U, V) chroma, as OpenCV converts BGR to YUV 4:2:0."""
    yuv = cv2.cvtColor(np.full((2, 2, 3), bgr, np.uint8), cv2.COLOR_BGR2YUV_I420)
    return int(yuv[0, 0]), (int(yuv[2, 0]), int(yuv[2, 1]))


@functools.cache
def step_palette() -> tuple[np.ndarray, np.ndarray]:
    """Each color step's luma and (U, V) chroma, indexed by step."""
    colors = [nv12_color(step_color(step)) for step in range(COLOR_STEPS)]
    return np.array([y for y, _ in colors], np.uint8), np.array([uv for _, uv in colors], np.uint8)


@functools.cache
def _dot_offsets(radius: int) -> tuple[np.ndarray, np.ndarray]:
    """The row and column offsets of a filled square dot matching C++'s thick pen."""
    span = np.arange(-radius, radius + 1)
    rows, cols = np.meshgrid(span, span, indexing="ij")
    return rows.ravel(), cols.ravel()


def draw_dots(plane: np.ndarray, points: np.ndarray, colors: np.ndarray, radius: int) -> None:
    """A dot of each color around each (x, y) point, later points on top."""
    row_offsets, col_offsets = _dot_offsets(radius)
    rows = np.clip(points[:, 1, None] + row_offsets, 0, plane.shape[0] - 1)
    cols = np.clip(points[:, 0, None] + col_offsets, 0, plane.shape[1] - 1)
    plane[rows, cols] = colors[:, None]


def draw_label(
    luma: np.ndarray, chroma: np.ndarray, text: str, origin: tuple[int, int], scale: float
) -> None:
    """White text on a darkened box, readable on any frame."""
    thickness = max(1, round(scale * 1.5))
    (width, height), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    x, y = origin
    pad = max(4, height // 3)
    # A small frame puts the box past its edge, and a negative slice start would wrap around.
    top, left = max(0, y - height - pad), max(0, x - pad)
    bottom, right = y + baseline + pad, x + width + pad
    luma[top:bottom, left:right] //= 3
    box = chroma[top // 2 : bottom // 2, left // 2 : right // 2]
    box[:] = 128 + (box.astype(np.int16) - 128) // 3
    white, _ = nv12_color((255, 255, 255))
    cv2.putText(luma, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, white, thickness, cv2.LINE_AA)


def compose_frame(
    reference_nv12: np.ndarray,
    live_nv12: np.ndarray,
    lines: np.ndarray,
    steps: np.ndarray,
    status: str,
) -> np.ndarray:
    """The reference on the left and the live frame on the right, in NV12, with one line per
    match and a dot at each of its ends. The strongest color steps are drawn last, on top."""
    height, width = nv12_height(reference_nv12), reference_nv12.shape[1]
    canvas = cv2.hconcat([reference_nv12, live_nv12])
    luma = canvas[:height]
    # The chroma plane has half the resolution, so everything is drawn there at half coordinates.
    chroma = canvas[height:].reshape(height // 2, width, 2)
    for step in np.unique(steps):
        segments = lines[steps == step].reshape(-1, 2, 2).astype(np.int32)
        y, uv = nv12_color(step_color(int(step)))
        cv2.polylines(luma, list(segments), False, y, LINE_THICKNESS, cv2.LINE_8)
        cv2.polylines(chroma, list(segments // 2), False, uv, LINE_THICKNESS // 2, cv2.LINE_8)
    points = lines.reshape(-1, 2)
    point_steps = np.repeat(steps, 2)
    luma_colors, chroma_colors = step_palette()
    draw_dots(luma, points, luma_colors[point_steps], DOT_RADIUS)
    draw_dots(chroma, points // 2, chroma_colors[point_steps], DOT_RADIUS // 2)

    scale = height / 1200
    margin, line_height = round(30 * scale), round(56 * scale)
    top = margin + line_height // 2
    draw_label(luma, chroma, "Reference", (margin, top), scale)
    draw_label(luma, chroma, "Live", (width + margin, top), scale)
    draw_label(luma, chroma, status, (width + margin, top + line_height), scale)
    legend = "Line color: match score, red low, green high"
    draw_label(luma, chroma, legend, (margin, height - margin), scale)
    return canvas
