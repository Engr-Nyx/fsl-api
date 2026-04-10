"""PyTorch Dataset for FSL keypoint sequences.

Expected data directory layout:
    data/processed/
        <gloss_label>/
            <sample_id>.npy   ← shape (T, 468) float32

Each .npy file is a variable-length sequence of feature vectors extracted by
``app/extraction/feature_builder.py``.  The Dataset pads or truncates to a
fixed ``max_seq_len`` and returns a boolean padding mask.

Dataset construction (offline preprocessing):
    Run ``scripts/extract_dataset_keypoints.py`` on raw video data first.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from app.model.vocabulary import SignVocabulary


class FSLKeypointDataset(Dataset):
    """One sample = one sign video → (feature_tensor, padding_mask, label).

    Args:
        data_dir:    Root of ``data/processed/``.
        vocabulary:  SignVocabulary for label encoding.
        max_seq_len: Pad/truncate all sequences to this length.
        split:       "train" | "val" | "test" — uses split_file if provided.
        split_file:  Optional JSON mapping sample IDs to split names.
        augment:     Whether to apply temporal augmentation (train split only).
    """

    def __init__(
        self,
        data_dir: Path,
        vocabulary: SignVocabulary,
        max_seq_len: int = 60,
        split: str = "train",
        split_file: Optional[Path] = None,
        augment: bool = False,
    ) -> None:
        self.data_dir = data_dir
        self.vocabulary = vocabulary
        self.max_seq_len = max_seq_len
        self.split = split
        self.augment = augment and (split == "train")

        self._samples: List[Tuple[Path, int]] = []  # (npy_path, class_idx)
        self._load_samples(split_file)

    def _load_samples(self, split_file: Optional[Path]) -> None:
        split_ids: Optional[Dict[str, str]] = None
        if split_file and split_file.exists():
            with open(split_file) as f:
                split_ids = json.load(f)

        for gloss_dir in sorted(self.data_dir.iterdir()):
            if not gloss_dir.is_dir():
                continue
            gloss = gloss_dir.name.upper()
            if not self.vocabulary.gloss_exists(gloss):
                continue
            class_idx = self.vocabulary.gloss_to_index(gloss)

            for npy_path in sorted(gloss_dir.glob("*.npy")):
                sample_id = npy_path.stem
                if split_ids is not None:
                    if split_ids.get(sample_id) != self.split:
                        continue
                self._samples.append((npy_path, class_idx))

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        npy_path, label = self._samples[idx]
        sequence: np.ndarray = np.load(npy_path).astype(np.float32)  # (T, 468)

        if self.augment:
            from training.augmentation import augment_sequence
            sequence = augment_sequence(sequence)

        # Truncate
        sequence = sequence[: self.max_seq_len]
        T = sequence.shape[0]

        # Pad
        padding_mask = torch.zeros(self.max_seq_len, dtype=torch.bool)
        if T < self.max_seq_len:
            pad = np.zeros((self.max_seq_len - T, sequence.shape[1]), dtype=np.float32)
            sequence = np.concatenate([sequence, pad], axis=0)
            padding_mask[T:] = True  # True = padded (ignored in attention)

        feature_tensor = torch.from_numpy(sequence)  # (max_seq_len, 468)
        return feature_tensor, padding_mask, label
