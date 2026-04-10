"""Training loop for the FSL Multi-Branch Transformer.

Usage:
    python -m training.train \
        --data-dir data/processed \
        --vocab-path models/weights/vocabulary.json \
        --output-dir models/weights \
        --epochs 100 \
        --batch-size 32 \
        --device cuda

Dataset preparation:
    Run scripts/extract_dataset_keypoints.py first to populate data/processed/.
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from app.model.architecture.multi_branch_transformer import FSLTransformer
from app.model.vocabulary import SignVocabulary
from training.dataset import FSLKeypointDataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def train(args: argparse.Namespace) -> None:
    device = torch.device(args.device)

    # ── Vocabulary ────────────────────────────────────────────────────────────
    vocab = SignVocabulary.from_file(Path(args.vocab_path))
    logger.info("Vocabulary: %d classes", vocab.num_classes)

    # ── Datasets ─────────────────────────────────────────────────────────────
    data_dir = Path(args.data_dir)
    split_file = Path(args.split_file) if args.split_file else None

    train_ds = FSLKeypointDataset(
        data_dir, vocab, max_seq_len=args.max_seq_len,
        split="train", split_file=split_file, augment=True,
    )
    val_ds = FSLKeypointDataset(
        data_dir, vocab, max_seq_len=args.max_seq_len,
        split="val", split_file=split_file, augment=False,
    )
    logger.info("Train: %d samples | Val: %d samples", len(train_ds), len(val_ds))

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=device.type == "cuda",
    )

    # ── Model ─────────────────────────────────────────────────────────────────
    model = FSLTransformer.base(num_classes=vocab.num_classes).to(device)
    logger.info(
        "Model parameters: %s",
        f"{sum(p.numel() for p in model.parameters() if p.requires_grad):,}",
    )

    # ── Optimiser & scheduler ─────────────────────────────────────────────────
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    # ── Training loop ─────────────────────────────────────────────────────────
    best_val_acc = 0.0
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        t0 = time.time()

        for features, mask, labels in train_loader:
            features = features.to(device)
            mask = mask.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            logits = model(features, padding_mask=mask)
            loss = criterion(logits, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item()

        scheduler.step()
        avg_train_loss = train_loss / len(train_loader)

        # ── Validation ────────────────────────────────────────────────────────
        val_acc = _evaluate(model, val_loader, device)
        elapsed = time.time() - t0
        logger.info(
            "Epoch %3d/%d | loss=%.4f | val_acc=%.2f%% | lr=%.2e | %.1fs",
            epoch, args.epochs, avg_train_loss, val_acc * 100,
            optimizer.param_groups[0]["lr"], elapsed,
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            ckpt_path = output_dir / "fsl_transformer_v1.pt"
            torch.save(model.state_dict(), ckpt_path)
            logger.info("  ✓ New best — saved to %s", ckpt_path)

    logger.info("Training complete. Best val accuracy: %.2f%%", best_val_acc * 100)


def _evaluate(model: FSLTransformer, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for features, mask, labels in loader:
            features, mask, labels = features.to(device), mask.to(device), labels.to(device)
            logits = model(features, padding_mask=mask)
            preds = logits.argmax(dim=-1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return correct / total if total > 0 else 0.0


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train FSL Transformer")
    p.add_argument("--data-dir", default="data/processed")
    p.add_argument("--vocab-path", default="models/weights/vocabulary.json")
    p.add_argument("--split-file", default=None, help="JSON split file (optional)")
    p.add_argument("--output-dir", default="models/weights")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--max-seq-len", type=int, default=60)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


if __name__ == "__main__":
    train(_parse_args())
