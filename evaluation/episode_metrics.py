"""
evaluation/episode_metrics.py — Module 7.3: Episode-Level Metrics
====================================================================

Data structures and helpers for recording and summarising per-episode
ObjectNav outcomes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np

from core.types import Pose


# =============================================================================
# Data structures
# =============================================================================


@dataclass
class EpisodeMetrics:
    """Per-episode evaluation record.

    Attributes:
        scene_name: AI2-THOR scene identifier.
        episode_id: Episode identifier string.
        target_category: Object goal category.
        success: Whether the episode met the success criterion.
        spl: Success weighted by (optimal_path_length / actual_path_length).
            Set to 0.0 when no oracle path is available (standalone eval v1).
        steps: Total low-level actions taken.
        path_length: Total distance travelled (metres).
        failed_actions: Number of planner / execution failures.
        stop_reason: "success" | "max_steps" | "no_frontiers" | "planner_failure".
        selected_frontiers: Ordered list of frontier ids selected.
        score_history: Per-decision {(frontier_id: predicted_value)} records.
    """

    scene_name: str = ""
    episode_id: str = ""
    target_category: str = ""
    success: bool = False
    spl: float = 0.0
    steps: int = 0
    path_length: float = 0.0
    failed_actions: int = 0
    stop_reason: str = ""
    selected_frontiers: List[str] = field(default_factory=list)
    score_history: List[Dict[str, float]] = field(default_factory=list)


# =============================================================================
# Geometry helpers
# =============================================================================


def pose_distance_2d(a: Pose, b: Pose) -> float:
    """Euclidean distance in the x-z plane (metres)."""
    return float(np.hypot(a.x - b.x, a.z - b.z))


def update_path_length(prev_pose: Pose, cur_pose: Pose) -> float:
    """Return the x-z distance between two consecutive poses."""
    return pose_distance_2d(prev_pose, cur_pose)


# =============================================================================
# Aggregation
# =============================================================================


def summarize_episodes(
    metrics: List[EpisodeMetrics],
) -> Dict[str, float]:
    """Aggregate a list of per-episode metrics into summary statistics.

    Args:
        metrics: List of EpisodeMetrics (may be empty).

    Returns:
        Dict with ``num_episodes``, ``success_rate``, ``avg_spl``,
        ``avg_steps``, ``avg_path_length``, ``avg_failed_actions``.
        All-zero when the list is empty.
    """
    N = len(metrics)
    if N == 0:
        return {
            "num_episodes": 0,
            "success_rate": 0.0,
            "avg_spl": 0.0,
            "avg_steps": 0.0,
            "avg_path_length": 0.0,
            "avg_failed_actions": 0.0,
        }

    successes = sum(1 for m in metrics if m.success)
    return {
        "num_episodes": N,
        "success_rate": successes / N,
        "avg_spl": sum(m.spl for m in metrics) / N,
        "avg_steps": sum(m.steps for m in metrics) / N,
        "avg_path_length": sum(m.path_length for m in metrics) / N,
        "avg_failed_actions": sum(m.failed_actions for m in metrics) / N,
    }
