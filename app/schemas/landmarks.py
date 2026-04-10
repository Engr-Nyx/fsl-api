from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class RawLandmarks:
    """Holds raw MediaPipe landmark arrays for a single frame."""

    # Pose: shape [33, 4] (x, y, z, visibility)
    pose: Optional[np.ndarray] = None
    # Left hand: shape [21, 3] (x, y, z)
    left_hand: Optional[np.ndarray] = None
    # Right hand: shape [21, 3] (x, y, z)
    right_hand: Optional[np.ndarray] = None
    # Face (full 468 landmarks): shape [468, 3] (x, y, z)
    face: Optional[np.ndarray] = None

    @property
    def has_pose(self) -> bool:
        return self.pose is not None

    @property
    def has_any_hand(self) -> bool:
        return self.left_hand is not None or self.right_hand is not None

    @property
    def has_face(self) -> bool:
        return self.face is not None


@dataclass
class FeatureVector:
    """Flat normalised feature vector for a single frame.

    Layout (total 468 floats):
        [0:132]   — pose    (33 × 4)
        [132:195] — left hand  (21 × 3)
        [195:258] — right hand (21 × 3)
        [258:468] — face key landmarks (70 × 3)
    """

    POSE_DIM: int = field(default=132, init=False, repr=False)
    HAND_DIM: int = field(default=63, init=False, repr=False)
    FACE_DIM: int = field(default=210, init=False, repr=False)
    TOTAL_DIM: int = field(default=468, init=False, repr=False)

    data: np.ndarray = field(default_factory=lambda: np.zeros(468, dtype=np.float32))

    def as_tensor(self) -> "torch.Tensor":
        import torch
        return torch.from_numpy(self.data)

    @property
    def pose_slice(self) -> np.ndarray:
        return self.data[0:132]

    @property
    def left_hand_slice(self) -> np.ndarray:
        return self.data[132:195]

    @property
    def right_hand_slice(self) -> np.ndarray:
        return self.data[195:258]

    @property
    def face_slice(self) -> np.ndarray:
        return self.data[258:468]
