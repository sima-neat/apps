"""LightGlue (SiMa)'s steps around its model, and what the matches become. Mirrors
utils/lightglue.h."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# LightGlue takes exactly 512 keypoints per image and has no padding mask.
KEYPOINTS = 512
# SuperPoint's input size, which LightGlue's keypoint normalization assumes.
MODEL_INPUT_SIZE = (640, 480)
# SuperPoint Open's score threshold for LightGlue (SiMa)'s MagicLeapDemoV1 profile.
SCORE_THRESHOLD = 0.0005
# LightGlue (SiMa)'s learned keypoint projection (positional_encoder.projector.weight, [32, 2]).
# Each row turns a normalized keypoint into one rotary phase.
LIGHTGLUE_PROJECTION = (
    (0.08318950235843658, 0.6774044632911682),
    (0.2920153737068176, -1.3349378108978271),
    (-0.17980918288230896, 0.3783778250217438),
    (-1.7823086977005005, 0.07210353016853333),
    (4.744513988494873, 0.04180072993040085),
    (-0.6157473921775818, -0.5543196201324463),
    (0.5716578364372253, -0.7401420474052429),
    (0.9733695387840271, 0.8295098543167114),
    (-0.2004658728837967, 0.27083060145378113),
    (1.287962794303894, -1.4621189832687378),
    (-0.19961653649806976, 2.511103630065918),
    (-1.2951748371124268, -1.531430959701538),
    (-0.019307244569063187, -0.262973815202713),
    (-0.5902109146118164, -3.9794089794158936),
    (0.4916444718837738, -0.07793774455785751),
    (-2.10978627204895, -1.044113278388977),
    (-0.7042346000671387, 1.3306858539581299),
    (0.2637191712856293, -0.06063549965620041),
    (0.08325491845607758, -0.4559934139251709),
    (-1.1780943870544434, -1.8275517225265503),
    (-0.24958890676498413, -0.008069454692304134),
    (-2.4558589458465576, 3.657297372817993),
    (-1.3794723749160767, 0.7489506602287292),
    (0.3159292936325073, -1.082567572593689),
    (-1.5829063653945923, -0.0016104200622066855),
    (0.510277271270752, 2.450988292694092),
    (-1.1056272983551025, 0.18773646652698517),
    (0.26688459515571594, -0.5642189383506775),
    (-0.6180219054222107, 0.06329232454299927),
    (-0.3679959177970886, 1.752336859703064),
    (0.5551366806030273, 1.0927859544754028),
    (0.462662011384964, 0.6437541842460632),
)
_PROJECTION_T = np.asarray(LIGHTGLUE_PROJECTION, np.float64).T
# H.264 levels the encoder accepts, lowest first, with each level's largest frame in
# macroblocks, macroblocks per second, and Main-profile bitrate in kbit/s (ITU-T H.264 Table A-1).
H264_LEVELS = (
    ("4.0", 8192, 245760, 20000),
    ("4.1", 8192, 245760, 50000),
    ("4.2", 8704, 522240, 50000),
    ("5.0", 22080, 589824, 135000),
    ("5.1", 36864, 983040, 240000),
    ("5.2", 36864, 2073600, 240000),
)


@dataclass(frozen=True)
class Features:
    """One frame's 512 best keypoints, in pixels of the model's input."""

    keypoints: np.ndarray  # float32 [512, 2], (x, y)
    descriptors: np.ndarray  # float32 [512, 256], unit length


@dataclass(frozen=True)
class Matches:
    """Keypoint pairs, as indices into the reference's and the live frame's keypoints."""

    reference: np.ndarray  # int [M]
    live: np.ndarray  # int [M]
    scores: np.ndarray  # float32 [M]


def lightglue_encoding(keypoints: np.ndarray) -> np.ndarray:
    """LightGlue's rotary encoding [N, 128] of 640x480 keypoints: each one normalized as
    ((x, y) - (320, 240)) / 320 and projected to 32 phases, then the cosines and the sines, each
    repeated twice."""
    phases = ((keypoints.astype(np.float64) - (320.0, 240.0)) / 320.0) @ _PROJECTION_T
    encoding = np.empty((len(keypoints), 128), np.float32)
    encoding[:, 0:64:2] = encoding[:, 1:64:2] = np.cos(phases)
    encoding[:, 64::2] = encoding[:, 65::2] = np.sin(phases)
    return encoding


def mutual_matches(scores: np.ndarray, scores_t: np.ndarray, threshold: float) -> Matches:
    """The mutual best pairs of a score matrix whose score exceeds the threshold. `scores_t` is
    its transpose, so both argmaxes run along contiguous rows."""
    best_live = scores.argmax(1)
    best_reference = scores_t.argmax(1)
    rows = np.arange(len(best_live))
    best = scores[rows, best_live]
    keep = (best_reference[best_live] == rows) & (best > threshold)
    return Matches(rows[keep], best_live[keep], best[keep])


def lightglue_matches(scores: np.ndarray, threshold: float) -> Matches:
    """The matches in LightGlue's output, the probability that each two keypoints match."""
    if scores.size != KEYPOINTS * KEYPOINTS:
        raise RuntimeError(
            f"LightGlue returned {scores.size} scores, expected {KEYPOINTS * KEYPOINTS}"
        )
    assignment = scores.reshape(KEYPOINTS, KEYPOINTS)
    return mutual_matches(assignment, cv2.transpose(assignment), threshold)


def match_lines(
    matches: Matches, reference: Features, live: Features, scale: np.ndarray, width: int
) -> tuple[np.ndarray, np.ndarray]:
    """Line endpoints [M, 4] in pixels of the composed frame and their scores, weakest match
    first, so the strongest lines are drawn on top. `scale` maps the keypoints from model-input
    pixels (sima-neat/core#1328) to the frame, and `width` is one frame's width."""
    order = np.argsort(matches.scores)
    start = reference.keypoints[matches.reference[order]] * scale
    end = live.keypoints[matches.live[order]] * scale + (width, 0)
    return np.rint(np.hstack([start, end])).astype(int), matches.scores[order]


def inlier_ratio(lines: np.ndarray) -> float:
    """The share of matches consistent with one camera motion (a fundamental matrix)."""
    if len(lines) < 8:
        return 0.0
    _, inliers = cv2.findFundamentalMat(
        lines[:, :2].astype(np.float32), lines[:, 2:].astype(np.float32), cv2.FM_RANSAC, 1.0, 0.999
    )
    return float(inliers.sum()) / len(lines) if inliers is not None else 0.0


def encoder_level(width: int, height: int, fps: int, bitrate_kbps: int) -> str:
    """The lowest H.264 level that holds the frame size, its macroblock rate, and the bitrate."""
    macroblocks = ((width + 15) // 16) * ((height + 15) // 16)
    for level, max_frame, max_rate, max_bitrate in H264_LEVELS:
        if (
            macroblocks <= max_frame
            and macroblocks * fps <= max_rate
            and bitrate_kbps <= max_bitrate
        ):
            return level
    raise ValueError(
        f"{width}x{height} at {fps} fps and {bitrate_kbps} kbit/s exceeds H.264 level 5.2"
    )
