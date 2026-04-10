"""Sliding window buffer that accumulates feature vectors and emits windows."""
from __future__ import annotations

from collections import deque
from typing import Optional

import numpy as np


class SlidingWindowBuffer:
    """Accumulates per-frame feature vectors and yields windows on stride boundaries.

    Args:
        window_size: Number of frames per inference window (T).
        stride:      Emit a window every ``stride`` frames once the buffer is full.
    """

    def __init__(self, window_size: int = 30, stride: int = 10) -> None:
        if stride > window_size:
            raise ValueError("stride must be <= window_size")
        self._window_size = window_size
        self._stride = stride
        self._buffer: deque[np.ndarray] = deque(maxlen=window_size)
        self._frame_count: int = 0

    # ── Public API ────────────────────────────────────────────────────────────

    def push(self, feature_vector: np.ndarray) -> Optional[np.ndarray]:
        """Add a feature vector.  Returns a (T, 468) window array when the stride
        boundary is reached and the buffer is full; returns None otherwise.
        """
        self._buffer.append(feature_vector.astype(np.float32))
        self._frame_count += 1

        if len(self._buffer) == self._window_size and self._frame_count % self._stride == 0:
            return np.stack(list(self._buffer))  # (T, 468)

        return None

    def reset(self) -> None:
        """Clear the buffer (call on session start or after a long pause)."""
        self._buffer.clear()
        self._frame_count = 0

    @property
    def frames_buffered(self) -> int:
        return len(self._buffer)

    @property
    def is_full(self) -> bool:
        return len(self._buffer) == self._window_size

    def extract_windows_from_sequence(self, sequence: np.ndarray) -> list[np.ndarray]:
        """Extract all strided windows from a pre-built (N, 468) sequence array.

        Used for offline video file processing where all frames are available
        up-front.  Does not modify the internal buffer state.
        """
        n = sequence.shape[0]
        windows: list[np.ndarray] = []

        if n < self._window_size:
            # Pad with zeros to reach window_size
            pad = np.zeros((self._window_size - n, sequence.shape[1]), dtype=np.float32)
            windows.append(np.concatenate([sequence, pad], axis=0))
            return windows

        for start in range(0, n - self._window_size + 1, self._stride):
            windows.append(sequence[start : start + self._window_size])

        return windows
