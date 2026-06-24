"""
labeling/progress_metrics.py — Module 4.1: Progress Metrics
=============================================================

Computes observable progress signals from before/after occupancy and
frontier snapshots.  These signals are the basis for U(f_k) in utility.py.

All functions are pure (no side-effects on inputs) and deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from core.types import CellState, FrontierFeatures, FrontierStatus, OccupancyMap


# =============================================================================
# Data structures
# =============================================================================


@dataclass
class ProgressMetrics:
    """Aggregated progress signals from one counterfactual rollout.

    Attributes:
        delta_area: Net new non-UNKNOWN cells (occupancy-grid cells).
        delta_frontiers: Net change in ACTIVE frontier count (≥ 0).
        i_goal: Whether the target object became visible.
        cost: Number of low-level actions consumed by the rollout.
        i_low: Low-utility flag (Module 3 rule applied to these signals).
    """

    delta_area: int
    delta_frontiers: int
    i_goal: bool
    cost: float
    i_low: bool


@dataclass
class ProgressMetricConfig:
    """Threshold for the low-utility predicate inside progress metrics."""

    tau_area: int = 50


# =============================================================================
# Public API
# =============================================================================


def compute_delta_area(before: OccupancyMap, after: OccupancyMap) -> int:
    """Count cells that transitioned from UNKNOWN → non-UNKNOWN.

    Formula:  |M_after \\ M_before|  in occupancy cells.
    """
    before_unknown = before.grid == CellState.UNKNOWN.value
    after_known = after.grid != CellState.UNKNOWN.value
    return int(np.count_nonzero(before_unknown & after_known))


def compute_delta_frontiers(
    before_frontiers: List[FrontierFeatures],
    after_frontiers: List[FrontierFeatures],
) -> int:
    """Net change in ACTIVE frontier count (floor at 0)."""
    before_active = sum(
        1 for f in before_frontiers if f.status == FrontierStatus.ACTIVE
    )
    after_active = sum(
        1 for f in after_frontiers if f.status == FrontierStatus.ACTIVE
    )
    delta = after_active - before_active
    return max(0, delta)


def compute_i_low(
    delta_area: int,
    delta_frontiers: int,
    i_goal: bool,
    tau_area: int,
) -> bool:
    """Observable low-utility rule (Module 3).

        I_low = 1  iff  Delta_A < tau_area  AND  Delta_F == 0  AND  not I_goal
    """
    return delta_area < tau_area and delta_frontiers == 0 and not i_goal


def build_progress_metrics(
    before_occupancy: OccupancyMap,
    after_occupancy: OccupancyMap,
    before_frontiers: List[FrontierFeatures],
    after_frontiers: List[FrontierFeatures],
    i_goal: bool,
    cost: float,
    config: Optional[ProgressMetricConfig] = None,
) -> ProgressMetrics:
    """Compute all progress signals from two snapshots.

    Args:
        before_occupancy: Occupancy map before the rollout.
        after_occupancy: Occupancy map after the rollout.
        before_frontiers: Frontier list before the rollout.
        after_frontiers: Frontier list after the rollout.
        i_goal: Target visibility flag (from success_criterion.target_visible).
        cost: Low-level action count consumed.
        config: Optional threshold config (default tau_area=50).

    Returns:
        ProgressMetrics with all fields populated.
    """
    cfg = config or ProgressMetricConfig()
    delta_area = compute_delta_area(before_occupancy, after_occupancy)
    delta_frontiers = compute_delta_frontiers(before_frontiers, after_frontiers)
    i_low = compute_i_low(delta_area, delta_frontiers, i_goal, cfg.tau_area)
    return ProgressMetrics(
        delta_area=delta_area,
        delta_frontiers=delta_frontiers,
        i_goal=i_goal,
        cost=float(cost),
        i_low=i_low,
    )
