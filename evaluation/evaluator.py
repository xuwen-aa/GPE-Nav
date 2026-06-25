"""
evaluation/evaluator.py — Module 7.4: Multi-Episode Evaluator
===============================================================

Runs an ``GPENavOnlineAgent`` over a list of ``EpisodeSpec`` entries
and produces aggregate results + JSON export.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

from evaluation.episode_metrics import (
    EpisodeMetrics,
    summarize_episodes,
)
from inference.online_agent import GPENavOnlineAgent


# =============================================================================
# Episode specification
# =============================================================================


@dataclass
class EpisodeSpec:
    """Lightweight descriptor for one evaluation episode.

    Attributes:
        scene_name: AI2-THOR scene to load.
        episode_id: Unique episode identifier.
        target_category: Object goal category string.
    """

    scene_name: str
    episode_id: str
    target_category: str


# =============================================================================
# Evaluator
# =============================================================================


class GPENavEvaluator:
    """Runs an agent over multiple episodes and collects results."""

    def __init__(self, agent: GPENavOnlineAgent) -> None:
        self.agent = agent

    # -----------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------

    def evaluate(
        self,
        episodes: List[EpisodeSpec],
    ) -> Dict[str, Any]:
        """Run evaluation over *episodes*.

        Args:
            episodes: List of episode descriptors.

        Returns:
            Dict with ``summary`` (aggregate stats) and ``episodes``
            (list of per-episode dicts).
        """
        metrics: List[EpisodeMetrics] = []
        for spec in episodes:
            m = self.agent.run_episode(
                scene_name=spec.scene_name,
                episode_id=spec.episode_id,
                target_category=spec.target_category,
            )
            metrics.append(m)

        return {
            "summary": summarize_episodes(metrics),
            "episodes": [dataclasses.asdict(m) for m in metrics],
        }


# =============================================================================
# Persistence
# =============================================================================


def save_evaluation_results(
    results: Dict[str, Any],
    path: str | Path,
) -> None:
    """Save evaluation results as human-readable JSON.

    Parent directories are created automatically.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
