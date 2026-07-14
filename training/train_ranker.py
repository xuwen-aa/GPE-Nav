"""
training/train_ranker.py — Module 6.4: CLI Training Entry Point
=================================================================

Command-line interface for training the GPE-Nav frontier ranker.

Reads existing TrainingSample pickle files and trains
GoalConditionedFrontierRanker.

Supports:
- train samples
- optional validation samples
- best checkpoint selection
- model capacity parameters
- dropout / weight decay / loss weights for regularized training
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

import torch.utils.data

# Project-root guard
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from core.types import TrainingSample  # noqa: E402
from models.frontier_ranker import (  # noqa: E402
    GoalConditionedFrontierRanker,
    FrontierRankerConfig,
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

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------
    parser.add_argument(
        "--samples",
        type=str,
        required=True,
        help="Path to pickle file of List[TrainingSample].",
    )
    parser.add_argument(
        "--val-samples",
        type=str,
        default=None,
        help="Optional path to validation samples pickle.",
    )

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument(
        "--loss-type",
        type=str,
        default="listmle",
        choices=["listmle", "soft_ce", "hybrid"],
    )
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default="outputs/checkpoints",
    )
    parser.add_argument(
        "--save-best-by",
        type=str,
        default="val_acc",
        choices=["train_loss", "val_loss", "val_acc"],
        help="Metric for selecting best checkpoint.",
    )

    # ------------------------------------------------------------------
    # Regularization / optimization
    # ------------------------------------------------------------------
    parser.add_argument("--grad-clip-norm", type=float, default=5.0)
    parser.add_argument("--soft-ce-weight", type=float, default=1.0)
    parser.add_argument("--listmle-weight", type=float, default=1.0)
    parser.add_argument("--log-interval", type=int, default=10)

    # ------------------------------------------------------------------
    # Model capacity
    # ------------------------------------------------------------------
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--goal-dim", type=int, default=128)
    parser.add_argument("--num-gnn-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.0)

    return parser.parse_args(argv)


def _load_dataset(path: Path, name: str) -> FrontierRankingDataset:
    if not path.is_file():
        print(f"Error: {name} samples file not found: {path}", file=sys.stderr)
        sys.exit(1)

    print(f"Loading {name} samples from {path} ...")
    samples: List[TrainingSample] = load_samples_pickle(path)
    print(f"  loaded {len(samples)} raw {name} samples")

    dataset = FrontierRankingDataset(samples)
    print(f"  {name} dataset size: {len(dataset)} after filtering")

    if len(dataset) == 0:
        print(f"Error: {name} dataset is empty after filtering.", file=sys.stderr)
        sys.exit(1)

    return dataset


def main(argv: Optional[List[str]] = None) -> None:
    args = _parse_args(argv or sys.argv[1:])

    # ------------------------------------------------------------------
    # 1. Load train data
    # ------------------------------------------------------------------
    train_dataset = _load_dataset(Path(args.samples), "train")

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=1,
        shuffle=True,
        collate_fn=single_sample_collate,
    )

    # ------------------------------------------------------------------
    # 2. Load validation data
    # ------------------------------------------------------------------
    val_loader = None
    if args.val_samples:
        val_dataset = _load_dataset(Path(args.val_samples), "val")
        val_loader = torch.utils.data.DataLoader(
            val_dataset,
            batch_size=1,
            shuffle=False,
            collate_fn=single_sample_collate,
        )

    # ------------------------------------------------------------------
    # 3. Model
    # ------------------------------------------------------------------
    model_cfg = FrontierRankerConfig(
        hidden_dim=args.hidden_dim,
        goal_dim=args.goal_dim,
        num_gnn_layers=args.num_gnn_layers,
        dropout=args.dropout,
    )
    model = GoalConditionedFrontierRanker(model_cfg)

    num_params = sum(p.numel() for p in model.parameters())

    print("\nModel config:")
    print(f"  hidden_dim:      {args.hidden_dim}")
    print(f"  goal_dim:        {args.goal_dim}")
    print(f"  num_gnn_layers:  {args.num_gnn_layers}")
    print(f"  dropout:         {args.dropout}")
    print(f"  model params:    {num_params:,}")

    # ------------------------------------------------------------------
    # 4. Trainer
    # ------------------------------------------------------------------
    trainer_cfg = TrainerConfig(
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        grad_clip_norm=args.grad_clip_norm,
        loss_type=args.loss_type,
        soft_ce_weight=args.soft_ce_weight,
        listmle_weight=args.listmle_weight,
        device=args.device,
        checkpoint_dir=args.checkpoint_dir,
        log_interval=args.log_interval,
    )

    trainer = FrontierRankerTrainer(model, config=trainer_cfg)

    print("\nTraining config:")
    print(f"  epochs:          {args.epochs}")
    print(f"  lr:              {args.lr}")
    print(f"  weight_decay:    {args.weight_decay}")
    print(f"  loss_type:       {args.loss_type}")
    print(f"  soft_ce_weight:  {args.soft_ce_weight}")
    print(f"  listmle_weight:  {args.listmle_weight}")
    print(f"  grad_clip_norm:  {args.grad_clip_norm}")
    print(f"  save_best_by:    {args.save_best_by}")
    print(f"  checkpoint_dir:  {args.checkpoint_dir}")
    print(f"  device:          {trainer.device}")

    # ------------------------------------------------------------------
    # 5. Train
    # ------------------------------------------------------------------
    print(f"\nTraining for {args.epochs} epoch(s) ...")
    result = trainer.fit(
        train_loader,
        val_loader=val_loader,
        save_best_by=args.save_best_by,
    )

    print(f"  best train loss: {result['best_train_loss']:.6f}")
    if result.get("best_val_acc_at_1") is not None:
        print(f"  best val acc@1: {result['best_val_acc_at_1']:.4f}")

    # ------------------------------------------------------------------
    # 6. Save metrics
    # ------------------------------------------------------------------
    metrics_path = Path(args.checkpoint_dir) / "metrics.json"
    save_training_metrics(result, metrics_path)

    # Also save a copy of the CLI/model config for reproducibility.
    run_config_path = Path(args.checkpoint_dir) / "run_config.json"
    run_config_path.parent.mkdir(parents=True, exist_ok=True)
    with open(run_config_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "samples": args.samples,
                "val_samples": args.val_samples,
                "epochs": args.epochs,
                "lr": args.lr,
                "weight_decay": args.weight_decay,
                "loss_type": args.loss_type,
                "soft_ce_weight": args.soft_ce_weight,
                "listmle_weight": args.listmle_weight,
                "grad_clip_norm": args.grad_clip_norm,
                "device": args.device,
                "save_best_by": args.save_best_by,
                "hidden_dim": args.hidden_dim,
                "goal_dim": args.goal_dim,
                "num_gnn_layers": args.num_gnn_layers,
                "dropout": args.dropout,
                "checkpoint_dir": args.checkpoint_dir,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    print(f"  metrics saved to {metrics_path}")
    print(f"  run config saved to {run_config_path}")
    print("Done.")


if __name__ == "__main__":
    main()
