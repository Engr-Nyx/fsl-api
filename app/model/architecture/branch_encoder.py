"""Per-modality temporal transformer encoder branch."""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, embed_dim: int, max_len: int = 512, dropout: float = 0.1) -> None:
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, embed_dim)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, embed_dim, 2, dtype=torch.float) * (-math.log(10000.0) / embed_dim)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, embed_dim)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, embed_dim)
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class BranchEncoder(nn.Module):
    """Projects a per-branch input to embed_dim then runs a temporal Transformer.

    Args:
        input_dim:   Number of input features per frame for this branch.
        embed_dim:   Hidden dimension (D) after projection.
        num_heads:   Number of attention heads (must divide embed_dim evenly).
        num_layers:  Number of TransformerEncoder layers.
        ff_dim:      Feed-forward expansion dimension inside each encoder layer.
        max_seq_len: Maximum supported sequence length (for positional encoding).
        dropout:     Dropout rate applied in pos-encoding and encoder layers.
    """

    def __init__(
        self,
        input_dim: int,
        embed_dim: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
        ff_dim: int = 256,
        max_seq_len: int = 128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, embed_dim),
            nn.LayerNorm(embed_dim),
        )
        self.pos_enc = SinusoidalPositionalEncoding(embed_dim, max_len=max_seq_len, dropout=dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,  # Pre-LN for training stability
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, x: torch.Tensor, src_key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        """
        Args:
            x:                     (B, T, input_dim)
            src_key_padding_mask:  (B, T) bool mask — True where frame is padding.

        Returns:
            (B, T, embed_dim)
        """
        x = self.input_proj(x)
        x = self.pos_enc(x)
        return self.transformer(x, src_key_padding_mask=src_key_padding_mask)
