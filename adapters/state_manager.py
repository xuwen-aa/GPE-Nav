"""
adapters/state_manager.py — ThorStateManager
==============================================

Implements ``core.interfaces.StateManagerInterface`` for
snapshot / restore / branch operations backed by AI2-THOR
via ``ThorEnvAdapter.teleport()``.

No direct AI2-THOR imports — the simulator is reached through the
``env`` duck-typed interface.
"""

from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from typing import List

from core.types import (
    DecisionGraph,
    DecisionState,
    FrontierFeatures,
    OccupancyMap,
    Pose,
)


class ThorStateManager:
    """Snapshot / restore / branch for decision-state management.

    ``restore()`` calls ``env.teleport(state.pose)``.
    ``branch()`` is a context manager that isolates side effects.
    """

    # -----------------------------------------------------------------
    # StateManagerInterface
    # -----------------------------------------------------------------

    def snapshot(
        self,
        graph: DecisionGraph,
        occupancy: OccupancyMap,
        frontier_set: List[FrontierFeatures],
        pose: Pose,
        target_category: str,
        step_index: int,
        scene_name: str = "",
        episode_id: str = "",
        decision_id: int = -1,
    ) -> DecisionState:
        """Deep-copy current agent-bookkeeping into a DecisionState.

        Preference: ``.clone()`` > ``deepcopy()`` for graph and occupancy.
        """
        if hasattr(graph, "clone"):
            graph_copy = graph.clone()
        else:
            graph_copy = deepcopy(graph)

        if hasattr(occupancy, "clone"):
            occ_copy = occupancy.clone()
        else:
            occ_copy = deepcopy(occupancy)

        return DecisionState(
            graph=graph_copy,
            occupancy=occ_copy,
            frontier_set=deepcopy(frontier_set),
            target_category=target_category,
            pose=deepcopy(pose),
            step_index=int(step_index),
            visited_decision_ids=[],
            scene_name=scene_name,
            episode_id=episode_id,
            decision_id=int(decision_id),
        )

    def restore(self, env, state: DecisionState) -> None:
        """Teleport the simulator to ``state.pose``.

        Return value is intentionally None.
        """
        env.teleport(state.pose)

    @contextmanager
    def branch(self, env, state: DecisionState):
        """Context-manager for a side-branch rollout.

        On enter:
          - restore(env, state)  → teleport simulator to state.pose
          - yield state.clone()  → the caller works on a copy

        On exit:
          - restore(env, state)  → restore simulator back to state.pose
        """
        self.restore(env, state)
        try:
            yield state.clone()
        finally:
            self.restore(env, state)
