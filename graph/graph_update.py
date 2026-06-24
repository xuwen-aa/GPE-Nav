"""
graph/graph_update.py — Module 2: Graph Update Orchestrator
=============================================================

Implements ``GraphInterface.update_graph()`` by composing
DecisionGraphManager operations into a single update step.

This is the entry point that both labeling/rollout.py and
inference/agent.py call.  It is deterministic and stateless beyond
the graph it mutates.

Module 3's ``mark_low_utility()`` delegates to ``LowUtilityManager``.
"""

from __future__ import annotations

from typing import List, Optional

from core.types import (
    DecisionGraph,
    FrontierFeatures,
    Observation,
    Pose,
)
from graph.decision_graph import DecisionGraphConfig, DecisionGraphManager
from graph.low_utility import LowUtilityConfig, LowUtilityManager


class GraphUpdater:
    """Orchestrates ``update_graph()`` and ``mark_low_utility()``.

    Wraps ``DecisionGraphManager`` for Module 2 operations and
    ``LowUtilityManager`` for Module 3 operations.  This class fulfills
    the full ``GraphInterface``.
    """

    def __init__(
        self,
        config: Optional[DecisionGraphConfig] = None,
        low_utility_config: Optional[LowUtilityConfig] = None,
    ) -> None:
        self.manager = DecisionGraphManager(config)
        self.low_utility_manager = LowUtilityManager(low_utility_config)

    # -----------------------------------------------------------------
    # GraphInterface.update_graph
    # -----------------------------------------------------------------

    def update_graph(
        self,
        graph: DecisionGraph,
        obs: Observation,
        pose: Pose,
        frontiers: List[FrontierFeatures],
        step_index: int,
    ) -> DecisionGraph:
        """Run one full graph update step.

        Order of operations:
          1. Create decision node if the distance threshold is met.
          2. Identify the current decision node id.
          3. Update frontier nodes (match / insert / expire).
          4. Set ``num_new_frontiers`` on the current decision node.
          5. Add affiliation edges.
          6. Add spatial edges.
          7. Refresh metadata counters.
        """
        # 0.  Capture scene name from observation metadata (best-effort)
        self._capture_scene_name(graph, obs)

        # 1.  Decision node — create or reuse
        if self.manager.should_add_decision_node(graph, pose):
            dec_id = self.manager.add_decision_node(graph, obs, pose, step_index)
        else:
            dec_id = graph.metadata.get("last_decision_node_id", "")
            # Safety: if metadata is missing, force creation
            if not dec_id or dec_id not in graph.decision_nodes:
                dec_id = self.manager.add_decision_node(
                    graph, obs, pose, step_index
                )

        # 2.  Frontier nodes
        active_ids = self.manager.update_frontier_nodes(
            graph, frontiers, step_index, dec_id
        )

        # 3.  num_new_frontiers
        new_count = graph.metadata.pop("_new_frontier_count", 0)
        if dec_id in graph.decision_nodes:
            graph.decision_nodes[dec_id].num_new_frontiers = new_count

        # 4.  Affiliation edges
        self.manager.add_affiliation_edges(graph, dec_id, active_ids)

        # 5.  Spatial edges
        self.manager.add_spatial_edges(graph)

        # 6.  Metadata counters
        graph.metadata["graph_update_step"] = step_index
        graph.metadata["num_decision_nodes"] = len(graph.decision_nodes)
        graph.metadata["num_frontier_nodes"] = len(graph.frontier_nodes)
        graph.metadata["num_active_frontiers"] = len(graph.active_frontiers())

        return graph

    # -----------------------------------------------------------------
    # Module 3 — delegates to LowUtilityManager
    # -----------------------------------------------------------------

    def mark_low_utility(
        self,
        graph: DecisionGraph,
        source_decision_id: str,
        delta_area: int,
        delta_frontiers: int,
        i_goal: bool,
        tau_area: int,
        step_index: int,
    ) -> DecisionGraph:
        """Evaluate low-utility rule and mutate the graph if triggered.

        The explicit *tau_area* from ``GraphInterface`` is forwarded as an
        override so that the caller controls the threshold, not just the
        config file.
        """
        return self.low_utility_manager.mark_low_utility(
            graph=graph,
            source_decision_id=source_decision_id,
            delta_area=delta_area,
            delta_frontiers=delta_frontiers,
            i_goal=i_goal,
            step_index=step_index,
            tau_area_override=tau_area,
        )

    # -----------------------------------------------------------------
    # Internal helpers
    # -----------------------------------------------------------------

    @staticmethod
    def _capture_scene_name(graph: DecisionGraph, obs: Observation) -> None:
        """Best-effort: copy sceneName from raw AI2-THOR metadata."""
        if graph.metadata.get("scene_name"):
            return
        raw = obs.raw_metadata
        if isinstance(raw, dict):
            scene = raw.get("sceneName") or raw.get("scene_name")
            if scene:
                graph.metadata["scene_name"] = scene
