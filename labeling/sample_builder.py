"""
labeling/sample_builder.py — Module 4.4: TrainingSample Builder
=================================================================

Converts a DecisionState + list of FrontierRolloutResult → TrainingSample.

Only uses ``core.types.TrainingSample`` — does NOT redefine or modify
that dataclass.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

from core.types import DecisionState, FrontierFeatures, TrainingSample
from labeling.oracle_labeler import FrontierRolloutResult
from labeling.progress_metrics import ProgressMetrics
from labeling.utility import (
    UtilityConfig,
    compute_utilities,
    utilities_to_ranking,
    utilities_to_soft_labels,
)


# =============================================================================
# Configuration
# =============================================================================


@dataclass
class SampleBuilderConfig:
    """Configuration for TrainingSampleBuilder.

    Attributes:
        min_frontiers_for_ranking: States with fewer active frontiers are
            skipped (listwise loss requires K ≥ 2).
    """

    min_frontiers_for_ranking: int = 2


# =============================================================================
# TrainingSampleBuilder
# =============================================================================


class TrainingSampleBuilder:
    """Builds a ``TrainingSample`` from a decision state and rollout results."""

    def __init__(self, config: Optional[SampleBuilderConfig] = None) -> None:
        self.config = config or SampleBuilderConfig()

    # -----------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------

    def build_sample(
        self,
        state: DecisionState,
        rollout_results: List[FrontierRolloutResult],
        utility_config: Optional[UtilityConfig] = None,
    ) -> Optional[TrainingSample]:
        """Construct a ``TrainingSample`` (or None if the state is invalid).

        Args:
            state: The DecisionState snapshot (s_t).
            rollout_results: One FrontierRolloutResult per candidate frontier.
            utility_config: Optional utility weights config.

        Returns:
            TrainingSample if |F_t| ≥ 2, else None.
        """
        active_frontiers = state.active_frontiers()
        if len(active_frontiers) < self.config.min_frontiers_for_ranking:
            return None

        # Map frontier_id → FrontierRolloutResult for quick lookup
        result_map: Dict[str, FrontierRolloutResult] = {
            r.frontier_id: r for r in rollout_results
        }

        # Gather metrics in frontier-id order
        frontier_ids: List[str] = []
        metrics_list: List[ProgressMetrics] = []

        for f in active_frontiers:
            fid = f.frontier_id
            frontier_ids.append(fid)
            if fid in result_map:
                metrics_list.append(result_map[fid].metrics)
            else:
                # Frontier was not rolled out — default pessimistic metrics
                metrics_list.append(
                    ProgressMetrics(
                        delta_area=0, delta_frontiers=0,
                        i_goal=False, cost=0.0, i_low=True,
                    )
                )

        # Compute utilities
        ucfg = utility_config or UtilityConfig()
        u_arr = compute_utilities(metrics_list, ucfg)

        # Ranking: frontier_ids sorted by descending utility
        ranking_indices = utilities_to_ranking(u_arr)
        ranking = [frontier_ids[i] for i in ranking_indices]

        # Soft labels
        soft_arr = utilities_to_soft_labels(u_arr, ucfg.softmax_temperature)
        soft_label = {
            frontier_ids[i]: float(soft_arr[i])
            for i in range(len(frontier_ids))
        }

        # Per-frontier utility & low-utility maps
        utilities_map: Dict[str, float] = {
            frontier_ids[i]: float(u_arr[i])
            for i in range(len(frontier_ids))
        }
        low_utility_flags: Dict[str, bool] = {
            frontier_ids[i]: bool(metrics_list[i].i_low)
            for i in range(len(frontier_ids))
        }

        return TrainingSample(
            graph=state.graph.clone(),
            frontier_ids=list(frontier_ids),
            target_category=state.target_category,
            ranking=ranking,
            soft_label=soft_label,
            utilities=utilities_map,
            low_utility_flags=low_utility_flags,
            scene_name=state.scene_name,
            episode_id=state.episode_id,
            decision_id=state.decision_id,
            step_index=state.step_index,
            config_hash="",
            code_version="",
        )
