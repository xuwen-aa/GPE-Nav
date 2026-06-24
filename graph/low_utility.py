"""
graph/low_utility.py — Module 3: Low-Utility Region Modeling
==============================================================

Implements the observable low-utility rule (no oracle information):

    I_low(f_k) = 1  iff
        Delta_A < tau_area  AND  Delta_F == 0  AND  I_goal == False

When a frontier exploration is marked low-utility:
  - A ``LowUtilityNode`` is added to the graph.
  - A ``FailEdge`` links the source decision node to the low-utility node.

Design constraints:
  - No AllenAct / ai2thor / torch imports.
  - No planner calls, no target position, no oracle shortest path.
  - numpy + stdlib only.
  - Deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from core.types import (
    DecisionGraph,
    FailEdge,
    LowUtilityNode,
    Pose,
)


# =============================================================================
# Configuration
# =============================================================================


@dataclass
class LowUtilityConfig:
    """Configuration for LowUtilityManager.

    Attributes:
        tau_area: Delta_A threshold (in occupancy cells).  If the number of
            newly-observed cells is below this value, the exploration may be
            low-utility.
        delta_frontiers_eq: Required Delta_F value for low-utility (typically 0).
        require_i_goal_false: If True, I_goal must be False for low-utility.
            Corresponds to ``1[I_goal(f_k) = 0]`` in the method doc.
        fail_edge_weight: Weight assigned to FailEdge entries.
    """

    tau_area: int = 50
    delta_frontiers_eq: int = 0
    require_i_goal_false: bool = True
    fail_edge_weight: float = 1.0


# =============================================================================
# LowUtilityManager
# =============================================================================


class LowUtilityManager:
    """Observable low-utility detector and graph writer.

    Provides both the predicate ``is_low_utility()`` and the graph-mutating
    ``mark_low_utility()``.  The latter is called by ``GraphUpdater`` to
    fulfil ``GraphInterface.mark_low_utility()``.
    """

    def __init__(self, config: Optional[LowUtilityConfig] = None) -> None:
        self.config = config or LowUtilityConfig()

    # -----------------------------------------------------------------
    # Predicate
    # -----------------------------------------------------------------

    def is_low_utility(
        self,
        delta_area: int,
        delta_frontiers: int,
        i_goal: bool,
        tau_area_override: Optional[int] = None,
    ) -> bool:
        """Return True if the progress signals indicate low utility.

        Args:
            delta_area: Delta_A(f_k), in occupancy cells.
            delta_frontiers: Delta_F(f_k), newly revealed frontier count.
            i_goal: I_goal(f_k), whether the target was observed.
            tau_area_override: If given, temporarily overrides
                ``config.tau_area`` for this call.  Used by ``GraphUpdater``
                when the interface passes an explicit ``tau_area``.

        Returns:
            True when all three conditions for low utility are met.
        """
        cfg = self.config
        tau = tau_area_override if tau_area_override is not None else cfg.tau_area

        if delta_area >= tau:
            return False
        if delta_frontiers != cfg.delta_frontiers_eq:
            return False
        if cfg.require_i_goal_false and i_goal:
            return False
        return True

    # -----------------------------------------------------------------
    # ID generator
    # -----------------------------------------------------------------

    @staticmethod
    def make_low_utility_node_id(source_decision_id: str, step_index: int) -> str:
        """Generate a deterministic low-utility node id."""
        return f"low_{source_decision_id}_{step_index:06d}"

    # -----------------------------------------------------------------
    # Graph writers
    # -----------------------------------------------------------------

    def add_low_utility_node(
        self,
        graph: DecisionGraph,
        source_decision_id: str,
        step_index: int,
    ) -> str:
        """Create and insert a ``LowUtilityNode``; return its id.

        Raises:
            ValueError: If *source_decision_id* is not in the graph.
        """
        if source_decision_id not in graph.decision_nodes:
            raise ValueError(
                f"source_decision_id '{source_decision_id}' not found "
                f"in graph.decision_nodes"
            )

        node_id = self.make_low_utility_node_id(source_decision_id, step_index)

        # Idempotent: do not duplicate
        if node_id in graph.low_utility_nodes:
            return node_id

        dec_node = graph.decision_nodes[source_decision_id]
        pose: Pose = dec_node.pose
        position = np.array([pose.x, pose.y, pose.z], dtype=np.float32)

        low_node = LowUtilityNode(
            node_id=node_id,
            position=position,
            source_decision_id=source_decision_id,
            marked_step=step_index,
        )
        graph.low_utility_nodes[node_id] = low_node
        return node_id

    def add_fail_edge(
        self,
        graph: DecisionGraph,
        source_decision_id: str,
        low_utility_id: str,
    ) -> None:
        """Add a ``FailEdge`` from the source decision to the low-utility node.

        Existing edges with the same (source, low_utility) pair are not
        duplicated.
        """
        for e in graph.fail_edges:
            if (
                e.source_decision_id == source_decision_id
                and e.low_utility_id == low_utility_id
            ):
                return  # already exists

        graph.fail_edges.append(
            FailEdge(
                source_decision_id=source_decision_id,
                low_utility_id=low_utility_id,
                weight=float(self.config.fail_edge_weight),
            )
        )

    # -----------------------------------------------------------------
    # High-level entry point (matches GraphInterface contract shape)
    # -----------------------------------------------------------------

    def mark_low_utility(
        self,
        graph: DecisionGraph,
        source_decision_id: str,
        delta_area: int,
        delta_frontiers: int,
        i_goal: bool,
        step_index: int,
        tau_area_override: Optional[int] = None,
    ) -> DecisionGraph:
        """Evaluate the low-utility rule and, if triggered, write to the graph.

        Args:
            graph: The current Online Decision Graph (mutated in-place).
            source_decision_id: The decision node whose frontier selection
                led to this exploration outcome.
            delta_area: Delta_A(f_k).
            delta_frontiers: Delta_F(f_k).
            i_goal: I_goal(f_k).
            step_index: Current low-level step index (for node id generation).
            tau_area_override: Optional override for ``config.tau_area``.
                When ``GraphUpdater.mark_low_utility()`` receives an explicit
                ``tau_area`` from the interface, it passes it here.

        Returns:
            The mutated graph (same object).
        """
        if not self.is_low_utility(
            delta_area, delta_frontiers, i_goal, tau_area_override
        ):
            graph.metadata["last_low_utility_detected"] = False
            graph.metadata["last_low_utility_id"] = None
            graph.metadata["last_low_utility_step"] = step_index
            graph.metadata["num_low_utility_nodes"] = len(
                graph.low_utility_nodes
            )
            graph.metadata["num_fail_edges"] = len(graph.fail_edges)
            return graph

        # Low-utility detected — create node + fail edge
        low_id = self.add_low_utility_node(
            graph, source_decision_id, step_index
        )
        self.add_fail_edge(graph, source_decision_id, low_id)

        # Metadata
        graph.metadata["last_low_utility_detected"] = True
        graph.metadata["last_low_utility_id"] = low_id
        graph.metadata["last_low_utility_step"] = step_index
        graph.metadata["num_low_utility_nodes"] = len(graph.low_utility_nodes)
        graph.metadata["num_fail_edges"] = len(graph.fail_edges)

        return graph
