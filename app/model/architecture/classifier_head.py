"""Pooling and classification head for the FSL Transformer."""
from __future__ import annotations

import torch
import torch.nn as nn


class ClassifierHead(nn.Module):
    """Global average-pool over the time dimension then classify.

    Args:
        fused_dim:    Input dimension (3 × embed_dim after fusion).
        num_classes:  Output vocabulary size (number of sign classes).
        dropout:      Dropout before the final linear layer.
    """

    def __init__(self, fused_dim: int, num_classes: int, dropout: float = 0.3) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(fused_dim)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(fused_dim, num_classes)

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        """
        Args:
            x:            (B, T, fused_dim)
            padding_mask: (B, T) bool — True where frame is padding (excluded from mean).

        Returns:
            logits: (B, num_classes)
        """
        if padding_mask is not None:
            # Replace padded positions with 0 before averaging
            mask = (~padding_mask).unsqueeze(-1).float()  # (B, T, 1)
            x = x * mask
            pooled = x.sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        else:
            pooled = x.mean(dim=1)  # (B, fused_dim)

        pooled = self.norm(pooled)
        pooled = self.dropout(pooled)
        return self.classifier(pooled)  # (B, num_classes)
