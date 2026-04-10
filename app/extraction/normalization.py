"""Coordinate normalization utilities for landmark arrays."""
from __future__ import annotations

import numpy as np

from app.extraction.landmark_indices import LEFT_SHOULDER_IDX, RIGHT_SHOULDER_IDX

_VISIBILITY_THRESHOLD = 0.5


def normalize_pose(pose: np.ndarray) -> np.ndarray:
    """Normalize pose landmarks (33, 4) relative to shoulder midpoint and scale.

    Returns a copy with (x, y, z) shifted so the shoulder midpoint is the
    origin and divided by the shoulder width.  Visibility column is kept as-is;
    landmarks with visibility < threshold have x/y/z zeroed out.
    """
    result = pose.copy().astype(np.float32)

    left_shoulder = pose[LEFT_SHOULDER_IDX, :3]
    right_shoulder = pose[RIGHT_SHOULDER_IDX, :3]
    midpoint = (left_shoulder + right_shoulder) / 2.0
    scale = np.linalg.norm(left_shoulder - right_shoulder) + 1e-6

    result[:, :3] = (pose[:, :3] - midpoint) / scale

    # Zero out low-visibility landmarks
    low_vis = pose[:, 3] < _VISIBILITY_THRESHOLD
    result[low_vis, :3] = 0.0

    return result


def normalize_hand(hand: np.ndarray, pose: np.ndarray) -> np.ndarray:
    """Normalize hand landmarks (21, 3) using the same pose reference frame."""
    result = hand.copy().astype(np.float32)

    left_shoulder = pose[LEFT_SHOULDER_IDX, :3]
    right_shoulder = pose[RIGHT_SHOULDER_IDX, :3]
    midpoint = (left_shoulder + right_shoulder) / 2.0
    scale = np.linalg.norm(left_shoulder - right_shoulder) + 1e-6

    result = (hand - midpoint) / scale
    return result


def normalize_face(face_key: np.ndarray, pose: np.ndarray) -> np.ndarray:
    """Normalize selected face landmarks (N, 3) using the same pose reference frame."""
    result = face_key.copy().astype(np.float32)

    left_shoulder = pose[LEFT_SHOULDER_IDX, :3]
    right_shoulder = pose[RIGHT_SHOULDER_IDX, :3]
    midpoint = (left_shoulder + right_shoulder) / 2.0
    scale = np.linalg.norm(left_shoulder - right_shoulder) + 1e-6

    result = (face_key - midpoint) / scale
    return result
