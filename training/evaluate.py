"""Standalone evaluation: per-class accuracy and confusion matrix.

Usage:
    python -m training.evaluate \
        --data-dir data/processed \
        --vocab-path models/weights/vocabulary.json \
        --weights models/weights/fsl_transformer_v1.pt \
        --split test
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader

from app.model.architecture.multi_branch_transformer import FSLTransformer
from app.model.vocabulary import SignVocabulary
from training.dataset import FSLKeypointDataset


def evaluate(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    vocab = SignVocabulary.from_file(Path(args.vocab_path))

    dataset = FSLKeypointDataset(
        Path(args.data_dir),
        vocab,
        max_seq_len=args.max_seq_len,
        split=args.split,
        split_file=Path(args.split_file) if args.split_file else None,
        augment=False,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=2)

    model = FSLTransformer.base(num_classes=vocab.num_classes).to(device)
    state_dict = torch.load(args.weights, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()

    all_preds: list[int] = []
    all_labels: list[int] = []

    with torch.no_grad():
        for features, mask, labels in loader:
            features, mask = features.to(device), mask.to(device)
            logits = model(features, padding_mask=mask)
            preds = logits.argmax(dim=-1).cpu().tolist()
            all_preds.extend(preds)
            all_labels.extend(labels.tolist())

    label_names = [vocab.index_to_gloss(i) for i in range(vocab.num_classes)]

    print("\n── Classification Report ───────────────────────────────────────")
    print(classification_report(all_labels, all_preds, target_names=label_names, zero_division=0))

    print("── Top-5 Confused Pairs ────────────────────────────────────────")
    cm = confusion_matrix(all_labels, all_preds)
    np.fill_diagonal(cm, 0)
    flat = cm.flatten()
    top5 = np.argsort(flat)[::-1][:5]
    for rank, flat_idx in enumerate(top5, 1):
        true_idx, pred_idx = divmod(flat_idx, vocab.num_classes)
        true_gloss = vocab.index_to_gloss(true_idx)
        pred_gloss = vocab.index_to_gloss(pred_idx)
        count = cm[true_idx, pred_idx]
        print(f"  {rank}. TRUE={true_gloss} → PRED={pred_gloss}  ({count} times)")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate FSL Transformer")
    p.add_argument("--data-dir", default="data/processed")
    p.add_argument("--vocab-path", default="models/weights/vocabulary.json")
    p.add_argument("--weights", default="models/weights/fsl_transformer_v1.pt")
    p.add_argument("--split-file", default=None)
    p.add_argument("--split", default="test")
    p.add_argument("--max-seq-len", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


if __name__ == "__main__":
    evaluate(_parse_args())
