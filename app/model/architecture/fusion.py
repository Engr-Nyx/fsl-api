"""Cross-attention fusion: hands query against pose + face context."""
from __future__ import annotations

import torch
import torch.nn as nn


class FusionLayer(nn.Module):
    """Fuses three branch embeddings via cross-attention.

    The hand branch acts as the *query* (primary lexical signal) while pose
    and face are concatenated along the sequence dimension to form *keys* and
    *values*.  Residual connection + LayerNorm applied after attention.

    Args:
        embed_dim:  Shared embedding dimension for all three branches (D).
        num_heads:  Number of attention heads.
        dropout:    Dropout on the attention output.
    """

    def __init__(self, embed_dim: int = 128, num_heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm_hand = nn.LayerNorm(embed_dim)
        self.norm_pose = nn.LayerNorm(embed_dim)
        self.norm_face = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        hand_feat: torch.Tensor,
        pose_feat: torch.Tensor,
        face_feat: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            hand_feat: (B, T, D)
            pose_feat: (B, T, D)
            face_feat: (B, T, D)

        Returns:
            fused: (B, T, 3*D)  — concat of [attended_hand, pose, face]
        """
        # Context = pose and face embeddings concatenated along seq dim → (B, 2T, D)
        context = torch.cat([pose_feat, face_feat], dim=1)

        attended, _ = self.cross_attn(
            query=self.norm_hand(hand_feat),
            key=context,
            value=context,
        )
        attended_hand = hand_feat + self.dropout(attended)

        return torch.cat(
            [attended_hand, self.norm_pose(pose_feat), self.norm_face(face_feat)],
            dim=-1,
        )  # (B, T, 3*D)
