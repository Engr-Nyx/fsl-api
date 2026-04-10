"""Model loading utilities: weights, device placement, warm-up."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Tuple

import torch

from app.config import Settings
from app.model.architecture.multi_branch_transformer import FSLTransformer
from app.model.vocabulary import SignVocabulary

logger = logging.getLogger(__name__)


def load_model_and_vocab(settings: Settings) -> Tuple[FSLTransformer, SignVocabulary]:
    """Load vocabulary then instantiate and load model weights.

    Falls back to the stub vocabulary and a randomly-initialised model when
    the weight file is not found (development / CI mode).
    """
    # 1. Load vocabulary
    vocab_path = settings.vocabulary_path
    if vocab_path.exists():
        vocabulary = SignVocabulary.from_file(vocab_path)
        logger.info("Loaded vocabulary: %d classes from %s", len(vocabulary), vocab_path)
    else:
        vocabulary = SignVocabulary.stub()
        logger.warning(
            "Vocabulary file not found at %s — using stub vocabulary (%d classes)",
            vocab_path,
            len(vocabulary),
        )

    # 2. Instantiate model
    model = FSLTransformer.base(num_classes=vocabulary.num_classes)

    # 3. Load weights
    weights_path = settings.model_weights_path
    if weights_path.exists():
        device = torch.device(settings.model_device)
        state_dict = torch.load(weights_path, map_location=device, weights_only=True)
        # Strip DataParallel / DDP prefix if present
        if any(k.startswith("module.") for k in state_dict):
            state_dict = {k.removeprefix("module."): v for k, v in state_dict.items()}
        model.load_state_dict(state_dict)
        logger.info("Loaded model weights from %s (device=%s)", weights_path, device)
    else:
        logger.warning(
            "Model weights not found at %s — running with random weights (inference will be meaningless)",
            weights_path,
        )
        device = torch.device("cpu")

    model.to(device)
    model.eval()

    # 4. Warm-up forward pass
    _warmup(model, device)

    return model, vocabulary


def _warmup(model: FSLTransformer, device: torch.device) -> None:
    dummy = torch.zeros(1, 30, 468, device=device)
    with torch.no_grad():
        model(dummy)
    logger.debug("Model warm-up complete")
