"""MediaPipe Holistic wrapper that converts a single BGR frame to RawLandmarks."""
from __future__ import annotations

import threading
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np

from app.schemas.landmarks import RawLandmarks

_mp_holistic = mp.solutions.holistic

# MediaPipe Holistic is not thread-safe; use a thread-local instance.
_thread_local = threading.local()


def _get_holistic() -> _mp_holistic.Holistic:
    if not hasattr(_thread_local, "holistic"):
        _thread_local.holistic = _mp_holistic.Holistic(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True,
            enable_segmentation=False,
            refine_face_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
    return _thread_local.holistic


def extract_landmarks(bgr_frame: np.ndarray) -> RawLandmarks:
    """Run MediaPipe Holistic on a BGR frame and return RawLandmarks.

    Args:
        bgr_frame: OpenCV BGR image, shape (H, W, 3), uint8.

    Returns:
        RawLandmarks with numpy arrays for each detected component.
        Missing detections (e.g. hand not in frame) are None.
    """
    holistic = _get_holistic()
    rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
    rgb.flags.writeable = False
    results = holistic.process(rgb)
    rgb.flags.writeable = True

    raw = RawLandmarks()

    if results.pose_landmarks:
        raw.pose = np.array(
            [[lm.x, lm.y, lm.z, lm.visibility] for lm in results.pose_landmarks.landmark],
            dtype=np.float32,
        )  # (33, 4)

    if results.left_hand_landmarks:
        raw.left_hand = np.array(
            [[lm.x, lm.y, lm.z] for lm in results.left_hand_landmarks.landmark],
            dtype=np.float32,
        )  # (21, 3)

    if results.right_hand_landmarks:
        raw.right_hand = np.array(
            [[lm.x, lm.y, lm.z] for lm in results.right_hand_landmarks.landmark],
            dtype=np.float32,
        )  # (21, 3)

    if results.face_landmarks:
        raw.face = np.array(
            [[lm.x, lm.y, lm.z] for lm in results.face_landmarks.landmark],
            dtype=np.float32,
        )  # (468, 3)

    return raw


def close_thread_holistic() -> None:
    """Release MediaPipe resources for the current thread (call on thread exit)."""
    if hasattr(_thread_local, "holistic"):
        _thread_local.holistic.close()
        del _thread_local.holistic
