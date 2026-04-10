"""Offline dataset preprocessing: extract keypoint .npy files from raw videos.

Raw video layout expected:
    data/raw/
        <GLOSS_LABEL>/
            001.mp4
            002.mp4
            ...

Output layout (mirrors input):
    data/processed/
        <GLOSS_LABEL>/
            001.npy   ← shape (T, 468) float32

Also generates:
    data/processed/splits.json   ← {"001": "train", "002": "val", ...}

Usage:
    python scripts/extract_dataset_keypoints.py \
        --raw-dir data/raw \
        --out-dir data/processed \
        --train-ratio 0.8 \
        --val-ratio 0.1
        # remaining → test

Data collection tips for FSL:
  - Record 20-30 samples per sign minimum; 50+ is strongly preferred.
  - Vary: signer, lighting, background, camera angle, signing speed.
  - Each clip should contain exactly ONE sign, bounded by neutral hand position.
  - For non-manual signals (NMS): record eyebrow position, mouth patterns
    separately in annotation metadata (not encoded in keypoints automatically).
  - Reference vocabularies: Komisyon sa Wikang Filipino (KWF) FSL dictionary,
    SPED FSL curriculum materials.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict

import cv2
import numpy as np
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.extraction.feature_builder import build_feature_vector
from app.extraction.mediapipe_extractor import close_thread_holistic, extract_landmarks


def process_video(video_path: Path) -> np.ndarray:
    """Extract a (T, 468) feature array from a video file."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"Cannot open: {video_path}")

    features = []
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            raw = extract_landmarks(frame)
            fv = build_feature_vector(raw)
            features.append(fv.data)
    finally:
        cap.release()
        close_thread_holistic()

    if not features:
        raise ValueError(f"No frames extracted from {video_path}")

    return np.stack(features).astype(np.float32)  # (T, 468)


def main(args: argparse.Namespace) -> None:
    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    splits: Dict[str, str] = {}
    errors: list[str] = []

    gloss_dirs = [d for d in sorted(raw_dir.iterdir()) if d.is_dir()]
    print(f"Found {len(gloss_dirs)} gloss classes.")

    for gloss_dir in gloss_dirs:
        gloss = gloss_dir.name.upper()
        out_gloss_dir = out_dir / gloss
        out_gloss_dir.mkdir(exist_ok=True)

        video_paths = sorted(
            p for p in gloss_dir.iterdir()
            if p.suffix.lower() in {".mp4", ".mov", ".avi", ".webm"}
        )
        if not video_paths:
            print(f"  WARNING: No videos in {gloss_dir}")
            continue

        # Assign splits deterministically per sample
        random.shuffle(video_paths)
        n = len(video_paths)
        n_train = max(1, int(n * args.train_ratio))
        n_val = max(1, int(n * args.val_ratio))

        split_labels = (
            ["train"] * n_train
            + ["val"] * n_val
            + ["test"] * max(0, n - n_train - n_val)
        )

        for video_path, split_label in tqdm(
            zip(video_paths, split_labels), desc=gloss, total=len(video_paths)
        ):
            sample_id = video_path.stem
            npy_path = out_gloss_dir / f"{sample_id}.npy"

            if npy_path.exists():
                splits[sample_id] = split_label
                continue

            try:
                seq = process_video(video_path)
                np.save(npy_path, seq)
                splits[sample_id] = split_label
            except Exception as exc:
                errors.append(f"{video_path}: {exc}")
                print(f"  ERROR: {exc}")

    splits_path = out_dir / "splits.json"
    with open(splits_path, "w") as f:
        json.dump(splits, f, indent=2)
    print(f"\nSaved splits → {splits_path}")

    if errors:
        print(f"\n{len(errors)} errors:")
        for e in errors:
            print(f"  {e}")
    else:
        print("All videos processed successfully.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Extract FSL keypoint .npy dataset")
    p.add_argument("--raw-dir", default="data/raw")
    p.add_argument("--out-dir", default="data/processed")
    p.add_argument("--train-ratio", type=float, default=0.8)
    p.add_argument("--val-ratio", type=float, default=0.1)
    main(p.parse_args())
