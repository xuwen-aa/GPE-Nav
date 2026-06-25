"""
training/dataset.py — Module 6.2: Training Dataset
====================================================

Wraps a ``List[TrainingSample]`` in a torch ``Dataset`` for training
the frontier ranker.  Because graph sizes vary, the DataLoader uses
``batch_size=1`` with ``single_sample_collate``.

No tensor construction inside ``__getitem__`` — that happens in the
trainer's ``sample_to_model_inputs``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import torch.utils.data

from core.types import TrainingSample


# =============================================================================
# Configuration
# =============================================================================


@dataclass
class TrainingDatasetConfig:
    """Configuration for FrontierRankingDataset.

    Attributes:
        skip_invalid: Drop samples whose frontier count < min_frontiers.
        min_frontiers: Minimum active frontier count for a valid sample.
    """

    skip_invalid: bool = True
    min_frontiers: int = 2


# =============================================================================
# Dataset
# =============================================================================


class FrontierRankingDataset(torch.utils.data.Dataset):
    """Maps index → TrainingSample (no tensor construction)."""

    def __init__(
        self,
        samples: List[TrainingSample],
        config: Optional[TrainingDatasetConfig] = None,
    ) -> None:
        cfg = config or TrainingDatasetConfig()
        if cfg.skip_invalid:
            self._samples = [
                s for s in samples
                if len(s.frontier_ids) >= cfg.min_frontiers
            ]
        else:
            self._samples = list(samples)

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, idx: int) -> TrainingSample:
        return self._samples[idx]


# =============================================================================
# Collate
# =============================================================================


def single_sample_collate(
    batch: List[TrainingSample],
) -> TrainingSample:
    """Collate function for batch_size=1 DataLoader.

    Raises:
        ValueError: If *batch* length is not 1.
    """
    if len(batch) != 1:
        raise ValueError(
            f"single_sample_collate only supports batch_size=1, "
            f"got {len(batch)}"
        )
    return batch[0]
