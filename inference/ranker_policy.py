"""
inference/ranker_policy.py — Module 7.2: Frontier Selection Policy
====================================================================

Wraps a trained ``GoalConditionedFrontierRanker`` and produces a
``FrontierSelection`` given the current graph + candidate frontiers.

No oracle information, no planner, no environment access.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import torch

from core.types import DecisionGraph
from models.frontier_ranker import GoalConditionedFrontierRanker
from models.graph_tensor import GraphTensorBuilder, GraphTensor
from training.trainer import resolve_device


# =============================================================================
# Output type
# =============================================================================


@dataclass
class FrontierSelection:
    """Result of one frontier selection decision.

    Attributes:
        selected_frontier_id: The chosen frontier (or None if none available).
        scores: ``{frontier_id: predicted_value}`` mapping.
        reason: Human-readable tag ("no_frontiers", "max_score", "empty_graph").
    """

    selected_frontier_id: Optional[str]
    scores: Dict[str, float]
    reason: str


# =============================================================================
# Configuration
# =============================================================================


@dataclass
class RankerPolicyConfig:
    """Configuration for RankerPolicy.

    Attributes:
        device: "auto" | "cuda" | "cpu".
        allow_empty: If True, return ``selected_frontier_id=None`` when
            ``frontier_ids`` is empty.  If False, raise ValueError.
    """

    device: str = "auto"
    allow_empty: bool = True


# =============================================================================
# RankerPolicy
# =============================================================================


class RankerPolicy:
    """Online frontier scoring policy.

    Wraps a trained model and provides ``select_frontier()`` for use
    inside the agent main loop.
    """

    def __init__(
        self,
        model: GoalConditionedFrontierRanker,
        graph_builder: Optional[GraphTensorBuilder] = None,
        config: Optional[RankerPolicyConfig] = None,
    ) -> None:
        self.config = config or RankerPolicyConfig()
        self.device = resolve_device(self.config.device)
        self.model = model.to(self.device)
        self.model.eval()
        self.graph_builder = graph_builder or GraphTensorBuilder()

    # -----------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------

    def select_frontier(
        self,
        graph: DecisionGraph,
        frontier_ids: List[str],
        target_category: str,
    ) -> FrontierSelection:
        """Score frontiers and select argmax.

        Args:
            graph: Current online decision graph G_t.
            frontier_ids: Active candidate frontier ids F_t.
            target_category: Object goal category string.

        Returns:
            FrontierSelection with the chosen id and per-frontier scores.

        Raises:
            ValueError: If *frontier_ids* is empty and ``allow_empty=False``.
        """
        if not frontier_ids:
            if not self.config.allow_empty:
                raise ValueError(
                    "No active frontiers available for selection"
                )
            return FrontierSelection(
                selected_frontier_id=None,
                scores={},
                reason="no_frontiers",
            )

        # Build graph tensor
        gt = self.graph_builder.build(graph, frontier_ids)
        # Move tensors to device
        gt = GraphTensor(
            node_features=gt.node_features.to(self.device),
            edge_index=gt.edge_index.to(self.device),
            node_ids=gt.node_ids,
            node_id_to_index=gt.node_id_to_index,
            frontier_indices=gt.frontier_indices.to(self.device),
        )

        with torch.no_grad():
            scores_tensor: torch.Tensor = self.model(gt, target_category)

        # Build {frontier_id: score} and pick argmax (tie-break: earlier index)
        scores_dict: Dict[str, float] = {}
        best_id: Optional[str] = None
        best_score = float("-inf")

        for i, fid in enumerate(frontier_ids):
            s = float(scores_tensor[i].item())
            scores_dict[fid] = s
            if s > best_score:
                best_score = s
                best_id = fid

        return FrontierSelection(
            selected_frontier_id=best_id,
            scores=scores_dict,
            reason="max_score",
        )
