"""Data augmentation for FSL keypoint sequences.

All operations work on raw (T, 468) float32 numpy arrays and preserve the
feature vector layout (pose, hands, face).
"""
from __future__ import annotations

import numpy as np

from app.extraction.landmark_indices import (
    FACE_SLICE,
    LEFT_HAND_SLICE,
    POSE_SLICE,
    RIGHT_HAND_SLICE,
)


def augment_sequence(sequence: np.ndarray, p: float = 0.5) -> np.ndarray:
    """Apply a randomised combination of augmentations.

    Args:
        sequence: (T, 468) feature array.
        p:        Probability of applying each individual augmentation.

    Returns:
        Augmented (T, 468) array.
    """
    seq = sequence.copy()

    if np.random.rand() < p:
        seq = temporal_jitter(seq)
    if np.random.rand() < p:
        seq = time_warp(seq)
    if np.random.rand() < p * 0.5:
        seq = drop_frames(seq)
    if np.random.rand() < p:
        seq = add_landmark_noise(seq)
    if np.random.rand() < p * 0.3:
        seq = mirror_hands(seq)

    return seq


def temporal_jitter(sequence: np.ndarray, max_shift: int = 3) -> np.ndarray:
    """Shift the sequence in time by a random number of frames."""
    shift = np.random.randint(-max_shift, max_shift + 1)
    if shift == 0:
        return sequence
    if shift > 0:
        return np.concatenate([sequence[shift:], np.zeros((shift, sequence.shape[1]), dtype=np.float32)])
    return np.concatenate([np.zeros((-shift, sequence.shape[1]), dtype=np.float32), sequence[:shift]])


def time_warp(sequence: np.ndarray, sigma: float = 0.15) -> np.ndarray:
    """Randomly stretch or compress the sequence along the time axis."""
    T = sequence.shape[0]
    scale = 1.0 + np.random.uniform(-sigma, sigma)
    new_T = max(1, int(T * scale))
    old_indices = np.linspace(0, T - 1, new_T)
    new_seq = np.stack([
        np.interp(np.arange(T), np.linspace(0, T - 1, new_T), sequence[:, i])
        if new_T != T else sequence[:, i]
        for i in range(sequence.shape[1])
    ], axis=-1)
    return new_seq.astype(np.float32)


def drop_frames(sequence: np.ndarray, max_drop_ratio: float = 0.1) -> np.ndarray:
    """Randomly drop a small fraction of frames and fill with interpolated values."""
    T = sequence.shape[0]
    n_drop = max(0, int(T * np.random.uniform(0, max_drop_ratio)))
    if n_drop == 0:
        return sequence
    drop_idx = np.random.choice(T, size=n_drop, replace=False)
    result = sequence.copy()
    for idx in drop_idx:
        prev = max(0, idx - 1)
        nxt = min(T - 1, idx + 1)
        result[idx] = (sequence[prev] + sequence[nxt]) / 2.0
    return result


def add_landmark_noise(sequence: np.ndarray, std: float = 0.005) -> np.ndarray:
    """Add small Gaussian noise to all landmark coordinates."""
    noise = np.random.normal(0, std, size=sequence.shape).astype(np.float32)
    return sequence + noise


def mirror_hands(sequence: np.ndarray) -> np.ndarray:
    """Swap left and right hand channels (simulates signer laterality variation).

    Also negates the x-coordinate of both hands to mirror across the body axis.
    """
    seq = sequence.copy()
    lh = seq[:, LEFT_HAND_SLICE].copy()
    rh = seq[:, RIGHT_HAND_SLICE].copy()

    # Swap
    seq[:, LEFT_HAND_SLICE] = rh
    seq[:, RIGHT_HAND_SLICE] = lh

    # Mirror x (every 3rd element starting at 0 within each hand block)
    for sl in (LEFT_HAND_SLICE, RIGHT_HAND_SLICE):
        seq[:, sl][:, 0::3] *= -1

    return seq
