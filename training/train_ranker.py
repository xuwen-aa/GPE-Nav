"""
training/train_ranker.py — Module 6.4: CLI Training Entry Point
=================================================================

Minimal command-line interface for training the frontier ranker.

Usage:
    python -m training.train_ranker \\
        --samples outputs/samples/train_samples.pkl \\
        --epochs 5 --lr 1e-3 --device auto

Does NOT generate labels — only reads existing TrainingSample files.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

import torch.utils.data

# Project-root guard: needed when run as `python -m training.train_ranker`.
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from core.types import TrainingSample  # noqa: E402
from models.frontier_ranker import (  # noqa: E402
    GoalConditionedFrontierRanker,
)
from training.sample_io import (  # noqa: E402
    load_samples_pickle,
    save_training_metrics,
)
from training.dataset import (  # noqa: E402
    FrontierRankingDataset,
    single_sample_collate,
)
from training.trainer import (  # noqa: E402
    FrontierRankerTrainer,
    TrainerConfig,
)


def _parse_args(argv: List[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train GPE-Nav frontier ranker"
    )
    parser.add_argument(
        "--samples", type=str, required=True,
        help="Path to pickle file of List[TrainingSample].",
    )
    parser.add_argument(
        "--epochs", type=int, default=5,
    )
    parser.add_argument(
        "--lr", type=float, default=1e-3,
    )
    parser.add_argument(
        "--weight-decay", type=float, default=1e-5,
    )
    parser.add_argument(
        "--loss-type", type=str, default="listmle",
        choices=["listmle", "soft_ce", "hybrid"],
    )
    parser.add_argument(
        "--device", type=str, default="auto",
    )
    parser.add_argument(
        "--checkpoint-dir", type=str, default="outputs/checkpoints",
    )
    parser.add_argument(
        "--val-samples", type=str, default=None,
        help="Optional path to validation samples pickle.",
    )
    parser.add_argument(
        "--save-best-by", type=str, default="val_acc",
        choices=["train_loss", "val_loss", "val_acc"],
        help="Metric for selecting best checkpoint.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = _parse_args(argv or sys.argv[1:])

    # 1.  Load samples
    samples_path = Path(args.samples)
    if not samples_path.is_file():
        print(f"Error: samples file not found: {samples_path}", file=sys.stderr)
        sys.exit(1)
    print(f"Loading samples from {samples_path} ...")
    samples: List[TrainingSample] = load_samples_pickle(samples_path)
    print(f"  loaded {len(samples)} samples")

    # 2.  Dataset + DataLoader
    dataset = FrontierRankingDataset(samples)
    print(f"  dataset size: {len(dataset)} (after filtering)")
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=1,
        shuffle=True,
        collate_fn=single_sample_collate,
    )

    # 2b.  Validation dataset (optional)
    val_loader = None
    if args.val_samples:
        val_path = Path(args.val_samples)
        if not val_path.is_file():
            print(f"Error: val samples file not found: {val_path}", file=sys.stderr)
            sys.exit(1)
        print(f"Loading val samples from {val_path} ...")
        val_samples: List[TrainingSample] = load_samples_pickle(val_path)
        print(f"  val samples: {len(val_samples)}")
        val_dataset = FrontierRankingDataset(val_samples)
        val_loader = torch.utils.data.DataLoader(
            val_dataset,
            batch_size=1,
            shuffle=False,
            collate_fn=single_sample_collate,
        )

    # 3.  Model
    model = GoalConditionedFrontierRanker()
    print(f"  model params: {sum(p.numel() for p in model.parameters()):,}")

    # 4.  Trainer
    trainer_cfg = TrainerConfig(
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        loss_type=args.loss_type,
        device=args.device,
        checkpoint_dir=args.checkpoint_dir,
    )
    trainer = FrontierRankerTrainer(model, config=trainer_cfg)
    print(f"  device: {trainer.device}")

    # 5.  Train
    print(f"\nTraining for {args.epochs} epoch(s) ...")
    result = trainer.fit(loader, val_loader=val_loader,
                         save_best_by=args.save_best_by)
    print(f"  best train loss: {result['best_train_loss']:.6f}")
    if result.get("best_val_acc_at_1") is not None:
        print(f"  best val acc@1: {result['best_val_acc_at_1']:.4f}")

    # 6.  Save metrics
    metrics_path = Path(args.checkpoint_dir) / "metrics.json"
    save_training_metrics(result, metrics_path)
    print(f"  metrics saved to {metrics_path}")
    print("Done.")


if __name__ == "__main__":
    main()
