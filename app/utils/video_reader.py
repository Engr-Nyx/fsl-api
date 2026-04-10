"""OpenCV frame iterator with optional target-FPS downsampling."""
from __future__ import annotations

from pathlib import Path
from typing import Generator, Tuple

import cv2
import numpy as np


def iter_frames(
    video_path: Path,
    target_fps: float = 30.0,
) -> Generator[Tuple[int, np.ndarray], None, None]:
    """Yield (frame_index, bgr_frame) pairs from a video file.

    If the video's native FPS exceeds ``target_fps``, frames are uniformly
    sub-sampled so downstream processing works at a consistent rate.

    Args:
        video_path:  Path to the video file.
        target_fps:  Desired output frame rate.  Pass 0 to read every frame.

    Yields:
        (frame_index, bgr_frame) where frame_index is the index in the
        *output* sequence (not the source video frame number).
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")

    native_fps = cap.get(cv2.CAP_PROP_FPS) or target_fps
    step = max(1, round(native_fps / target_fps)) if target_fps > 0 else 1

    source_idx = 0
    output_idx = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if source_idx % step == 0:
                yield output_idx, frame
                output_idx += 1
            source_idx += 1
    finally:
        cap.release()
