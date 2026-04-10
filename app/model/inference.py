"""Windowed inference: numpy feature window → SignPrediction."""
from __future__ import annotations

import time
from typing import Optional

import numpy as np
import torch

from app.model.architecture.multi_branch_transformer import FSLTransformer
from app.model.vocabulary import SignVocabulary
from app.schemas.inference import SignPrediction


def predict_window(
    model: FSLTransformer,
    feature_window: np.ndarray,
    vocabulary: SignVocabulary,
    device: torch.device,
    frame_index: int = 0,
) -> Optional[SignPrediction]:
    """Run a single inference pass on a T-frame feature window.

    Args:
        model:          Trained FSLTransformer in eval mode.
        feature_window: numpy array of shape (T, 468).
        vocabulary:     SignVocabulary for index → gloss mapping.
        device:         Torch device to run on.
        frame_index:    Index of the last frame in the window (for logging).

    Returns:
        SignPrediction if confidence >= threshold, else None.
    """
    if feature_window.ndim != 2 or feature_window.shape[1] != 468:
        raise ValueError(
            f"Expected feature_window shape (T, 468), got {feature_window.shape}"
        )

    tensor = torch.from_numpy(feature_window).unsqueeze(0).to(device)  # (1, T, 468)

    with torch.no_grad():
        logits = model(tensor)  # (1, num_classes)
        probs = torch.softmax(logits, dim=-1)
        confidence, class_idx = probs.max(dim=-1)

    gloss = vocabulary.index_to_gloss(class_idx.item())
    conf_val = confidence.item()

    if gloss in (SignVocabulary.BLANK, SignVocabulary.UNKNOWN):
        return None

    return SignPrediction(
        gloss=gloss,
        confidence=round(conf_val, 4),
        frame_index=frame_index,
    )


def batch_predict(
    model: FSLTransformer,
    windows: list[np.ndarray],
    vocabulary: SignVocabulary,
    device: torch.device,
) -> list[Optional[SignPrediction]]:
    """Batch inference for multiple windows (used in video file processing)."""
    if not windows:
        return []

    tensors = torch.from_numpy(np.stack(windows)).to(device)  # (N, T, 468)
    with torch.no_grad():
        logits = model(tensors)
        probs = torch.softmax(logits, dim=-1)
        confidences, class_indices = probs.max(dim=-1)

    results: list[Optional[SignPrediction]] = []
    for i, (conf, idx) in enumerate(zip(confidences.tolist(), class_indices.tolist())):
        gloss = vocabulary.index_to_gloss(idx)
        if gloss in (SignVocabulary.BLANK, SignVocabulary.UNKNOWN):
            results.append(None)
        else:
            results.append(SignPrediction(gloss=gloss, confidence=round(conf, 4), frame_index=i))

    return results
