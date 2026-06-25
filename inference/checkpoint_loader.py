"""
inference/checkpoint_loader.py — Module 7.1: Checkpoint Loading
=================================================================

Loads a trained ``GoalConditionedFrontierRanker`` from a ``.pt`` file.
Reuses ``training.trainer.resolve_device`` for device resolution.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import torch

from models.frontier_ranker import (
    GoalConditionedFrontierRanker,
)
from training.trainer import resolve_device


# =============================================================================
# Configuration
# =============================================================================


@dataclass
class CheckpointLoadConfig:
    """Configuration for checkpoint loading.

    Attributes:
        checkpoint_path: Path to the ``.pt`` checkpoint file.
        device: "auto" | "cuda" | "cpu".
        strict: Passed to ``model.load_state_dict(..., strict=...)``.
    """

    checkpoint_path: str
    device: str = "auto"
    strict: bool = True


# =============================================================================
# Public API
# =============================================================================


def load_frontier_ranker_from_checkpoint(
    config: CheckpointLoadConfig,
) -> GoalConditionedFrontierRanker:
    """Load a trained frontier ranker from a checkpoint file.

    Args:
        config: Checkpoint loading configuration.

    Returns:
        Model in eval mode on the resolved device.

    Raises:
        FileNotFoundError: If *checkpoint_path* does not exist.
        KeyError: If the checkpoint dict lacks ``model_state_dict``.
    """
    ckpt_path = Path(config.checkpoint_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {ckpt_path}"
        )

    device = resolve_device(config.device)
    checkpoint: Dict[str, Any] = torch.load(
        str(ckpt_path), map_location=device,
    )

    if "model_state_dict" not in checkpoint:
        raise KeyError(
            "Checkpoint dict is missing 'model_state_dict'. "
            f"Keys found: {list(checkpoint.keys())}"
        )

    model = GoalConditionedFrontierRanker()
    model.load_state_dict(
        checkpoint["model_state_dict"], strict=config.strict
    )
    model.to(device)
    model.eval()

    return model
