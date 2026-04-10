"""Canonical landmark index definitions shared by extraction and training."""
from __future__ import annotations

# MediaPipe Pose: all 33 landmarks used (x, y, z, visibility).
POSE_LANDMARK_COUNT = 33

# MediaPipe Hands: all 21 landmarks per hand used (x, y, z).
HAND_LANDMARK_COUNT = 21

# ─── 70 key MediaPipe Face Mesh landmarks for FSL facial grammar ───────────────
#
# Selection rationale:
#   Left eyebrow  (10) — brow raise/furrow signals WH-questions, negation
#   Right eyebrow (10) — same
#   Left eye       (9) — eye aperture encodes directional reference
#   Right eye      (9) — same
#   Outer mouth   (12) — lip shape for mouthing / mouth patterns
#   Inner mouth    (4) — mouth aperture (open/closed)
#   Nose           (6) — spatial anchor for head-tilt plane
#   Chin           (4) — head nod / shake arc
#   Cheeks         (6) — left/right reference anchors
#
FACE_KEY_INDICES: list[int] = [
    # Left eyebrow
    70, 63, 105, 66, 107, 55, 65, 52, 53, 46,
    # Right eyebrow
    336, 296, 334, 293, 300, 285, 295, 282, 283, 276,
    # Left eye
    33, 7, 163, 144, 145, 153, 154, 155, 133,
    # Right eye
    362, 382, 381, 380, 374, 373, 390, 249, 263,
    # Outer mouth (corners, top centre, bottom centre, lateral points)
    61, 37, 0, 267, 291, 314, 17, 84, 181, 91, 146, 375,
    # Inner mouth (corners + top/bottom midpoints)
    78, 14, 308, 324,
    # Nose tip, bridge, alae
    1, 2, 98, 327, 168, 5,
    # Chin and jaw
    152, 175, 199, 18,
    # Cheek anchors (left: 234, 93; right: 454, 323; forehead: 10, 338)
    234, 93, 454, 323, 10, 338,
]

assert len(FACE_KEY_INDICES) == 70, f"Expected 70 face indices, got {len(FACE_KEY_INDICES)}"

# ─── Feature vector layout constants ──────────────────────────────────────────
POSE_FEATURES = POSE_LANDMARK_COUNT * 4       # 132   (x, y, z, vis)
LEFT_HAND_FEATURES = HAND_LANDMARK_COUNT * 3  # 63    (x, y, z)
RIGHT_HAND_FEATURES = HAND_LANDMARK_COUNT * 3 # 63    (x, y, z)
FACE_FEATURES = len(FACE_KEY_INDICES) * 3     # 210   (x, y, z)
TOTAL_FEATURES = POSE_FEATURES + LEFT_HAND_FEATURES + RIGHT_HAND_FEATURES + FACE_FEATURES  # 468

POSE_SLICE = slice(0, 132)
LEFT_HAND_SLICE = slice(132, 195)
RIGHT_HAND_SLICE = slice(195, 258)
FACE_SLICE = slice(258, 468)

# MediaPipe Pose indices used for normalisation anchor (shoulders)
LEFT_SHOULDER_IDX = 11
RIGHT_SHOULDER_IDX = 12
