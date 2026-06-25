"""
models/goal_encoder.py — Module 5.2: Goal Category Encoder
============================================================

Encodes a target object category string into a fixed-dimensional embedding
using a deterministic hash → nn.Embedding lookup.

No randomisation; ``hashlib.md5`` guarantees cross-process stability.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import List, Optional, Union

import torch
import torch.nn as nn


@dataclass
class GoalEncoderConfig:
    """Configuration for HashGoalEncoder.

    Attributes:
        num_buckets: Number of hash buckets (embedding vocabulary size).
        embedding_dim: Output embedding dimension.
    """

    num_buckets: int = 1024
    embedding_dim: int = 128


class HashGoalEncoder(nn.Module):
    """Deterministic hash-based goal category encoder.

    Input: a target-category string (or list thereof).
    Output: embedding tensor of shape ``(embedding_dim,)`` or
            ``(B, embedding_dim)``.
    """

    def __init__(self, config: Optional[GoalEncoderConfig] = None) -> None:
        super().__init__()
        cfg = config or GoalEncoderConfig()
        self.num_buckets = cfg.num_buckets
        self.embedding_dim = cfg.embedding_dim
        self.embedding = nn.Embedding(cfg.num_buckets, cfg.embedding_dim)

    # -----------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------

    def forward(
        self,
        target_category: Union[str, List[str]],
    ) -> torch.Tensor:
        """Encode one or more target categories.

        Args:
            target_category: A single string or a list of strings.

        Returns:
            ``(D,)`` tensor for a single string;
            ``(B, D)`` tensor for a list.
        """
        if isinstance(target_category, str):
            bucket = self._hash_to_bucket(target_category)
            idx = torch.tensor([bucket], dtype=torch.long,
                               device=self.embedding.weight.device)
            return self.embedding(idx).squeeze(0)  # (D,)
        else:
            buckets = [self._hash_to_bucket(c) for c in target_category]
            idx = torch.tensor(buckets, dtype=torch.long,
                               device=self.embedding.weight.device)
            return self.embedding(idx)  # (B, D)

    # -----------------------------------------------------------------
    # Internal
    # -----------------------------------------------------------------

    def _hash_to_bucket(self, category: str) -> int:
        """MD5 hash → integer bucket index (deterministic)."""
        h = hashlib.md5(category.lower().encode())
        return int(h.hexdigest(), 16) % self.num_buckets
