"""Top-level FSL Multi-Branch Spatial-Temporal Transformer model."""
from __future__ import annotations

import torch
import torch.nn as nn

from app.extraction.landmark_indices import (
    FACE_SLICE,
    LEFT_HAND_SLICE,
    POSE_SLICE,
    RIGHT_HAND_SLICE,
)
from app.model.architecture.branch_encoder import BranchEncoder
from app.model.architecture.classifier_head import ClassifierHead
from app.model.architecture.fusion import FusionLayer


class FSLTransformer(nn.Module):
    """Multi-branch Spatial-Temporal Transformer for Filipino Sign Language recognition.

    Three parallel branch encoders process:
      - Pose branch:  body pose landmarks          (132 features)
      - Hand branch:  both hands concatenated       (126 features)
      - Face branch:  70 key facial landmarks       (210 features)

    A cross-attention fusion layer (hands query, pose+face as context) merges
    the branches.  Global average pooling then feeds an MLP classifier head.

    Args:
        num_classes:    Vocabulary size (number of distinct sign classes).
        embed_dim:      Per-branch embedding dimension (D). Fused dim = 3*D.
        num_heads:      Attention heads (shared across encoders and fusion).
        encoder_layers: Number of TransformerEncoder layers per branch.
        ff_dim:         Feed-forward dim inside each encoder layer.
        max_seq_len:    Maximum frame sequence length.
        dropout:        Dropout rate.
    """

    POSE_INPUT_DIM = 132    # 33 landmarks × 4
    HAND_INPUT_DIM = 126    # (21 + 21) landmarks × 3
    FACE_INPUT_DIM = 210    # 70 key landmarks × 3

    def __init__(
        self,
        num_classes: int,
        embed_dim: int = 128,
        num_heads: int = 4,
        encoder_layers: int = 2,
        ff_dim: int = 256,
        max_seq_len: int = 128,
        dropout: float = 0.1,
        head_dropout: float = 0.3,
    ) -> None:
        super().__init__()

        shared_enc_kwargs = dict(
            embed_dim=embed_dim,
            num_heads=num_heads,
            num_layers=encoder_layers,
            ff_dim=ff_dim,
            max_seq_len=max_seq_len,
            dropout=dropout,
        )

        self.pose_encoder = BranchEncoder(input_dim=self.POSE_INPUT_DIM, **shared_enc_kwargs)
        self.hand_encoder = BranchEncoder(input_dim=self.HAND_INPUT_DIM, **shared_enc_kwargs)
        self.face_encoder = BranchEncoder(input_dim=self.FACE_INPUT_DIM, **shared_enc_kwargs)

        self.fusion = FusionLayer(embed_dim=embed_dim, num_heads=num_heads, dropout=dropout)
        self.head = ClassifierHead(
            fused_dim=embed_dim * 3,
            num_classes=num_classes,
            dropout=head_dropout,
        )

    def forward(
        self,
        x: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            x:            (B, T, 468) — concatenated feature vectors.
            padding_mask: (B, T) bool — True where frame is padding.

        Returns:
            logits: (B, num_classes)
        """
        # Split feature vector into modality branches
        pose_x = x[:, :, POSE_SLICE]               # (B, T, 132)
        hand_x = x[:, :, LEFT_HAND_SLICE.start : RIGHT_HAND_SLICE.stop]  # (B, T, 126)
        face_x = x[:, :, FACE_SLICE]               # (B, T, 210)

        # Per-branch temporal encoding
        pose_feat = self.pose_encoder(pose_x, src_key_padding_mask=padding_mask)
        hand_feat = self.hand_encoder(hand_x, src_key_padding_mask=padding_mask)
        face_feat = self.face_encoder(face_x, src_key_padding_mask=padding_mask)

        # Cross-attention fusion: hands attend to pose + face
        fused = self.fusion(hand_feat, pose_feat, face_feat)  # (B, T, 3*D)

        # Pool and classify
        return self.head(fused, padding_mask=padding_mask)

    # ── Convenience factories ──────────────────────────────────────────────────

    @classmethod
    def small(cls, num_classes: int) -> "FSLTransformer":
        """~3M param model suitable for CPU inference / development."""
        return cls(
            num_classes=num_classes,
            embed_dim=64,
            num_heads=4,
            encoder_layers=2,
            ff_dim=128,
        )

    @classmethod
    def base(cls, num_classes: int) -> "FSLTransformer":
        """~12M param model for GPU training (recommended)."""
        return cls(
            num_classes=num_classes,
            embed_dim=128,
            num_heads=4,
            encoder_layers=3,
            ff_dim=256,
        )

    @classmethod
    def large(cls, num_classes: int) -> "FSLTransformer":
        """~48M param model for high-accuracy production training."""
        return cls(
            num_classes=num_classes,
            embed_dim=256,
            num_heads=8,
            encoder_layers=4,
            ff_dim=512,
        )
