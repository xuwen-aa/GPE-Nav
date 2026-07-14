"""
perception/frontier_prefilter.py — Module 1.4: Frontier Prefilter
===================================================================

Deterministic frontier prefiltering that selects at most K_max candidates
using only online-observable information.

Sorting rule (deterministic total order):
  1.  scale         – larger is better  (descending)
  2.  distance      – closer is better  (ascending)
  3.  frontier_id   – lexicographic tie-breaker (ascending)

Design constraints:
  - Must be deterministic (same inputs → same outputs every time).
  - Must be shared by labeling/rollout.py and inference/agent.py.
  - No target category, target position, oracle shortest path, or
    reachable positions.
  - numpy + stdlib only.
  - No AllenAct imports.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from core.types import FrontierFeatures, Pose


# =============================================================================
# Configuration
# =============================================================================


@dataclass
class FrontierPrefilterConfig:
    """Configuration for FrontierPrefilter.

    Attributes:
        k_max: Maximum number of frontiers to retain after prefiltering.
    """

    k_max: int = 10


# =============================================================================
# FrontierPrefilter
# =============================================================================


class FrontierPrefilter:
    """Implements PerceptionInterface.prefilter_frontiers.

    Deterministically reduces a candidate frontier list to at most k_max
    entries using a fixed prioritisation scheme.
    """

    def __init__(self, config: Optional[FrontierPrefilterConfig] = None) -> None:
        self.config = config or FrontierPrefilterConfig()
        self.last_debug = {
            "input_count": 0,
            "kept_count": 0,
            "truncated_count": 0,
            "k_max": int(self.config.k_max),
        }

    # -------------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------------

    def prefilter_frontiers(
        self,
        frontiers: List[FrontierFeatures],
        pose: Pose,
        k_max: int,
    ) -> List[FrontierFeatures]:
        """Deterministically keep at most k_max frontiers.

        Sorting keys (applied sequentially for a total order):
          1. scale          desc  (larger frontiers first)
          2. distance       asc   (closer frontiers first)
          3. frontier_id    asc   (lexicographic tie-breaker)

        Args:
            frontiers: Candidate frontiers (e.g. from FrontierDetector).
            pose: Current agent pose (for distance computation).
            k_max: Maximum number of frontiers to keep.  Overrides
                   config.k_max when provided.

        Returns:
            List of at most k_max FrontierFeatures, sorted by priority.
        """
        input_count = len(frontiers) if frontiers else 0
        if not frontiers or k_max <= 0:
            self.last_debug = {
                "input_count": int(input_count),
                "kept_count": 0,
                "truncated_count": int(input_count),
                "k_max": int(k_max),
            }
            return []

        k = min(k_max, len(frontiers))

        # Build sort key tuples. The prefilter does not reject candidates for
        # geometry, reachability, semantic content, or blocked-cell proximity;
        # it only imposes a deterministic top-k order.
        scored: List[FrontierFeatures] = sorted(
            frontiers,
            key=lambda f: self._sort_key(f, pose),
        )
        kept = scored[:k]
        self.last_debug = {
            "input_count": int(len(frontiers)),
            "kept_count": int(len(kept)),
            "truncated_count": int(max(0, len(frontiers) - len(kept))),
            "k_max": int(k_max),
        }
        return kept

    def get_last_debug(self) -> dict:
        """Return diagnostics from the most recent prefilter call."""
        return dict(self.last_debug)

    # -------------------------------------------------------------------------
    # Internal helpers
    # -------------------------------------------------------------------------

    @staticmethod
    def _sort_key(f: FrontierFeatures, pose: Pose):
        """Return a sort-key tuple that implements the total ordering.

        Python sorts tuples lexicographically.  We want:
          - scale     DESC  → negate
          - distance  ASC   → keep sign
          - id        ASC   → keep sign
        """
        dx = float(f.position[0]) - pose.x
        dz = float(f.position[2]) - pose.z
        distance = math.sqrt(dx * dx + dz * dz)

        return (-f.scale, distance, f.frontier_id)
