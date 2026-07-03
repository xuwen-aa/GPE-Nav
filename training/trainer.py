"""
training/trainer.py — Module 6.3: Frontier Ranker Trainer
===========================================================

Trains ``GoalConditionedFrontierRanker`` on ``List[TrainingSample]``.

Uses batch_size=1 (variable graph sizes).  Supports three loss modes:
listmle, soft_ce, hybrid.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.optim as optim

from core.types import TrainingSample
from models.frontier_ranker import (
    FrontierRankerConfig,
    GoalConditionedFrontierRanker,
)
from models.graph_tensor import GraphTensorBuilder
from models.ranking_losses import (
    listmle_loss,
    soft_label_cross_entropy,
)


# =============================================================================
# Configuration
# =============================================================================


@dataclass
class TrainerConfig:
    """Configuration for FrontierRankerTrainer.

    Attributes:
        lr: Learning rate for AdamW.
        weight_decay: Weight decay for AdamW.
        epochs: Number of training epochs.
        grad_clip_norm: Max gradient norm (clipped if exceeded).
        loss_type: "listmle" | "soft_ce" | "hybrid".
        soft_ce_weight: Weight of soft-CE term in hybrid mode.
        listmle_weight: Weight of ListMLE term in hybrid mode.
        device: "auto" | "cuda" | "cpu".
        checkpoint_dir: Directory for saved checkpoints.
        log_interval: Print loss every N steps (0 = silent).
    """

    lr: float = 1e-3
    weight_decay: float = 1e-5
    epochs: int = 5
    grad_clip_norm: float = 5.0
    loss_type: str = "listmle"
    soft_ce_weight: float = 1.0
    listmle_weight: float = 1.0
    device: str = "auto"
    checkpoint_dir: str = "outputs/checkpoints"
    log_interval: int = 10


# =============================================================================
# Device helper
# =============================================================================


def resolve_device(device: str) -> torch.device:
    """Resolve a device string to a ``torch.device``.

    Args:
        device: "auto" → cuda if available else cpu.
                "cuda" → cuda or RuntimeError.
                "cpu"  → cpu.

    Raises:
        RuntimeError: If ``device="cuda"`` but CUDA is unavailable.
    """
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("device='cuda' but CUDA is not available")
        return torch.device("cuda")
    if device == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unknown device: {device!r}")


# =============================================================================
# Trainer
# =============================================================================


class FrontierRankerTrainer:
    """Trains a GoalConditionedFrontierRanker on TrainingSamples."""

    def __init__(
        self,
        model: GoalConditionedFrontierRanker,
        graph_builder: Optional[GraphTensorBuilder] = None,
        config: Optional[TrainerConfig] = None,
    ) -> None:
        self.config = config or TrainerConfig()
        self.device = resolve_device(self.config.device)

        self.model = model.to(self.device)
        self.graph_builder = graph_builder or GraphTensorBuilder()

        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=self.config.lr,
            weight_decay=self.config.weight_decay,
        )

        self._step = 0

    # -----------------------------------------------------------------
    # Sample → model inputs
    # -----------------------------------------------------------------

    def sample_to_model_inputs(
        self, sample: TrainingSample
    ) -> Tuple[Any, str, List[int], torch.Tensor]:
        """Convert a TrainingSample to (graph_tensor, category, ranking, soft).

        Returns:
            graph_tensor: GraphTensor moved to trainer device.
            target_category: str.
            ranking_indices: List[int] in frontier_ids order.
            soft_labels: (K,) float32 tensor on device.
        """
        # Build frontier_id → position mapping
        frontier_id_to_pos = {
            fid: i for i, fid in enumerate(sample.frontier_ids)
        }

        # Convert ranking (frontier ids) → index list
        ranking_indices: List[int] = []
        for fid in sample.ranking:
            if fid not in frontier_id_to_pos:
                raise KeyError(
                    f"ranking frontier_id '{fid}' not in frontier_ids "
                    f"for sample {sample.decision_id}/{sample.episode_id}"
                )
            ranking_indices.append(frontier_id_to_pos[fid])

        if len(ranking_indices) != len(sample.frontier_ids):
            raise ValueError(
                f"ranking length {len(ranking_indices)} != "
                f"frontier_ids length {len(sample.frontier_ids)}"
            )

        # Soft labels → tensor in frontier_ids order
        soft_list: List[float] = []
        for fid in sample.frontier_ids:
            if fid not in sample.soft_label:
                raise KeyError(
                    f"frontier_id '{fid}' missing from soft_label dict"
                )
            soft_list.append(float(sample.soft_label[fid]))

        soft_tensor = torch.tensor(soft_list, dtype=torch.float32,
                                   device=self.device)

        # Graph tensor
        gt = self.graph_builder.build(
            sample.graph, sample.frontier_ids
        )
        # Move tensor fields to device (keep str/list fields unchanged)
        from models.graph_tensor import GraphTensor

        graph_tensor = GraphTensor(
            node_features=gt.node_features.to(self.device),
            edge_index=gt.edge_index.to(self.device),
            node_ids=gt.node_ids,
            node_id_to_index=gt.node_id_to_index,
            frontier_indices=gt.frontier_indices.to(self.device),
        )

        return (
            graph_tensor,
            sample.target_category,
            ranking_indices,
            soft_tensor,
        )

    # -----------------------------------------------------------------
    # Loss
    # -----------------------------------------------------------------

    def compute_loss(
        self,
        scores: torch.Tensor,
        ranking_indices: List[int],
        soft_labels: torch.Tensor,
    ) -> torch.Tensor:
        """Dispatch to the configured loss function(s)."""
        lt = self.config.loss_type
        cfg = self.config

        if lt == "listmle":
            return listmle_loss(scores, ranking_indices)
        elif lt == "soft_ce":
            return soft_label_cross_entropy(scores, soft_labels)
        elif lt == "hybrid":
            return (
                cfg.listmle_weight * listmle_loss(scores, ranking_indices)
                + cfg.soft_ce_weight
                * soft_label_cross_entropy(scores, soft_labels)
            )
        else:
            raise ValueError(f"Unknown loss_type: {lt!r}")

    # -----------------------------------------------------------------
    # Training & evaluation loops
    # -----------------------------------------------------------------

    def train_one_epoch(
        self,
        dataloader: torch.utils.data.DataLoader,
        epoch_index: int,
    ) -> Dict[str, Any]:
        """Run one training epoch.  Returns summary metrics."""
        self.model.train()
        total_loss = 0.0
        num_steps = 0

        for batch_idx, sample in enumerate(dataloader):
            # single_sample_collate returns a TrainingSample directly
            graph_tensor, target_cat, ranking_idx, soft_lbl = (
                self.sample_to_model_inputs(sample)
            )

            scores = self.model(graph_tensor, target_cat)
            loss = self.compute_loss(scores, ranking_idx, soft_lbl)

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(
                self.model.parameters(), self.config.grad_clip_norm
            )
            self.optimizer.step()

            total_loss += float(loss.item())
            num_steps += 1
            self._step += 1

            if (
                self.config.log_interval > 0
                and (batch_idx + 1) % self.config.log_interval == 0
            ):
                print(
                    f"  epoch {epoch_index:3d}  "
                    f"step {batch_idx + 1:5d}  "
                    f"loss {float(loss.item()):.6f}"
                )

        return {
            "epoch": epoch_index,
            "num_steps": num_steps,
            "avg_loss": total_loss / max(num_steps, 1),
        }

    def evaluate(
        self,
        dataloader: torch.utils.data.DataLoader,
    ) -> Dict[str, Any]:
        """Evaluate on a validation set.  Returns avg loss + Rank Acc@1."""
        self.model.eval()
        total_loss = 0.0
        num_steps = 0
        num_correct = 0

        with torch.no_grad():
            for sample in dataloader:
                graph_tensor, target_cat, ranking_idx, soft_lbl = (
                    self.sample_to_model_inputs(sample)
                )
                scores = self.model(graph_tensor, target_cat)
                loss = self.compute_loss(scores, ranking_idx, soft_lbl)
                total_loss += float(loss.item())
                num_steps += 1

                # Rank Acc@1: argmax(scores) == ground-truth best frontier
                if scores.numel() > 0:
                    pred_top = int(torch.argmax(scores).item())
                    gt_top = ranking_idx[0] if ranking_idx else 0
                    if pred_top == gt_top:
                        num_correct += 1

        acc_at_1 = num_correct / max(num_steps, 1)
        return {
            "avg_loss": total_loss / max(num_steps, 1),
            "num_steps": num_steps,
            "acc_at_1": acc_at_1,
        }

    # -----------------------------------------------------------------
    # Full training
    # -----------------------------------------------------------------

    def fit(
        self,
        train_loader: torch.utils.data.DataLoader,
        val_loader: Optional[torch.utils.data.DataLoader] = None,
        save_best_by: str = "val_acc",
    ) -> Dict[str, Any]:
        """Run full training loop.  Returns one metric dict per epoch."""
        # Fallback: if no val, can't use val_* for best selection
        if val_loader is None and save_best_by in ("val_acc", "val_loss"):
            save_best_by = "train_loss"

        all_metrics: List[Dict[str, Any]] = []
        best_score: Optional[float] = None
        ckpt_dir = Path(self.config.checkpoint_dir)

        for epoch in range(self.config.epochs):
            train_metrics = self.train_one_epoch(train_loader, epoch)

            # --- Validation ---
            val_metrics = None
            if val_loader is not None:
                val_metrics = self.evaluate(val_loader)

            # --- One dict per epoch (aligned for Figure 4) ---
            epoch_record: Dict[str, Any] = {
                "epoch": epoch,
                "train_loss": train_metrics["avg_loss"],
                "train_num_steps": train_metrics["num_steps"],
                "val_loss": (
                    val_metrics["avg_loss"] if val_metrics else None
                ),
                "val_acc_at_1": (
                    val_metrics["acc_at_1"] if val_metrics else None
                ),
                "val_num_steps": (
                    val_metrics["num_steps"] if val_metrics else None
                ),
            }
            all_metrics.append(epoch_record)

            # --- Best checkpoint ---
            if save_best_by == "val_acc":
                current = val_metrics["acc_at_1"]
            elif save_best_by == "val_loss":
                current = val_metrics["avg_loss"]
            else:
                current = train_metrics["avg_loss"]

            is_acc = save_best_by in ("val_acc",)
            is_better = (
                best_score is None
                or (is_acc and current > best_score)
                or (not is_acc and current < best_score)
            )
            if is_better:
                best_score = current
                self.save_checkpoint(
                    ckpt_dir / "frontier_ranker_best.pt",
                    extra={"epoch": epoch, save_best_by: float(current)},
                )

        # Save final checkpoint
        self.save_checkpoint(ckpt_dir / "frontier_ranker_last.pt")

        return {
            "epochs": self.config.epochs,
            "best_train_loss": min(
                m["train_loss"] for m in all_metrics
            ),
            "best_val_acc_at_1": (
                max(
                    m["val_acc_at_1"]
                    for m in all_metrics
                    if m["val_acc_at_1"] is not None
                )
                if val_loader is not None
                else None
            ),
            "metrics": all_metrics,
        }

    # -----------------------------------------------------------------
    # Checkpoint
    # -----------------------------------------------------------------

    def save_checkpoint(
        self,
        path: str | Path,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Save model state_dict + config to *path*."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint = {
            "model_state_dict": self.model.state_dict(),
            "config": dataclasses.asdict(self.config),
            "extra": extra or {},
        }
        torch.save(checkpoint, str(path))
