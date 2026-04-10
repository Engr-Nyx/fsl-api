"""Shared FastAPI dependency providers for model, vocabulary, and device."""
from __future__ import annotations

import logging
from typing import Optional

import torch

from app.config import get_settings

logger = logging.getLogger(__name__)

_model = None
_vocabulary = None
_device: Optional[torch.device] = None


def get_model():
    if _model is None:
        raise RuntimeError("Model has not been loaded. Call init_model() during app startup.")
    return _model


def get_vocabulary():
    if _vocabulary is None:
        raise RuntimeError("Vocabulary has not been loaded.")
    return _vocabulary


def get_device() -> torch.device:
    if _device is None:
        raise RuntimeError("Device has not been initialised.")
    return _device


def is_model_loaded() -> bool:
    return _model is not None


async def init_model() -> None:
    """Load model and vocabulary at application startup (called from lifespan)."""
    global _model, _vocabulary, _device

    settings = get_settings()
    _device = torch.device(settings.model_device)

    from app.model.loader import load_model_and_vocab
    _model, _vocabulary = load_model_and_vocab(settings)
    logger.info("Model and vocabulary loaded successfully on device=%s", _device)
