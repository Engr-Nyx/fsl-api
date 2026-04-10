"""Build the canonical 468-float feature vector from RawLandmarks."""
from __future__ import annotations

import numpy as np

from app.extraction.landmark_indices import (
    FACE_KEY_INDICES,
    LEFT_HAND_FEATURES,
    POSE_FEATURES,
    RIGHT_HAND_FEATURES,
    TOTAL_FEATURES,
)
from app.extraction.normalization import normalize_face, normalize_hand, normalize_pose
from app.schemas.landmarks import FeatureVector, RawLandmarks


def build_feature_vector(raw: RawLandmarks) -> FeatureVector:
    """Convert RawLandmarks to a flat 468-float FeatureVector.

    Missing detections (None) are filled with zeros so the model can learn
    the absence of a hand or face as a valid signal.

    Feature layout:
        [0:132]   pose       (33 × 4: x, y, z, vis — normalised)
        [132:195] left_hand  (21 × 3: x, y, z — normalised)
        [195:258] right_hand (21 × 3: x, y, z — normalised)
        [258:468] face       (70 × 3: x, y, z — normalised)
    """
    pose_flat = np.zeros(POSE_FEATURES, dtype=np.float32)
    left_hand_flat = np.zeros(LEFT_HAND_FEATURES, dtype=np.float32)
    right_hand_flat = np.zeros(RIGHT_HAND_FEATURES, dtype=np.float32)
    face_flat = np.zeros(70 * 3, dtype=np.float32)

    pose_array = raw.pose  # used as normalisation anchor

    if pose_array is not None:
        norm_pose = normalize_pose(pose_array)
        pose_flat = norm_pose.flatten()

        if raw.left_hand is not None:
            norm_lh = normalize_hand(raw.left_hand, pose_array)
            left_hand_flat = norm_lh.flatten()

        if raw.right_hand is not None:
            norm_rh = normalize_hand(raw.right_hand, pose_array)
            right_hand_flat = norm_rh.flatten()

        if raw.face is not None:
            key_face = raw.face[FACE_KEY_INDICES]  # (70, 3)
            norm_face = normalize_face(key_face, pose_array)
            face_flat = norm_face.flatten()
    else:
        # No pose detected — normalise hands in their own local frame if present.
        if raw.left_hand is not None:
            left_hand_flat = raw.left_hand.flatten()
        if raw.right_hand is not None:
            right_hand_flat = raw.right_hand.flatten()
        if raw.face is not None:
            face_flat = raw.face[FACE_KEY_INDICES].flatten()

    data = np.concatenate([pose_flat, left_hand_flat, right_hand_flat, face_flat])
    assert data.shape == (TOTAL_FEATURES,), f"Unexpected feature shape: {data.shape}"

    return FeatureVector(data=data)
