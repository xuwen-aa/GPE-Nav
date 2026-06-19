"""
GPE-Nav Module Interfaces (Contracts)
======================================

These `Protocol` classes define the public API each module must implement.

Design rules:

1. SHARED CODE PATH
   Perception, graph, planner, and success-criterion logic must be shared by
   labeling/rollout.py and inference/agent.py.

2. NO ORACLE INFORMATION
   Perception and planner implementations must not use target position,
   global navmesh planning, reachable positions for planning, or shortest-path
   oracle distances.

3. DETERMINISM
   Given the same DecisionState and frontier_id, repeated branch rollouts
   should produce identical progress-layer results.
"""

from __future__ import annotations

from typing import ContextManager, Dict, List, Protocol

from .types import (
    DecisionGraph,
    DecisionState,
    FrontierFeatures,
    FrontierUtility,
    Observation,
    OccupancyMap,
    PlannerResult,
    Pose,
    RolloutResult,
    TrainingSample,
)


# =============================================================================
# envs/ or adapters/ -- AI2-THOR wrapper and state management
# =============================================================================

class EnvInterface(Protocol):
    """Thin wrapper around ai2thor.controller.Controller."""

    def reset(self, scene_name: str) -> Observation:
        """Load a scene and return the initial observation."""
        ...

    def step(self, action: str, **kwargs) -> Observation:
        """Execute one low-level action and return the resulting observation."""
        ...

    def get_pose(self) -> Pose:
        """Current agent pose, read from controller.last_event.metadata."""
        ...

    def get_metadata(self) -> dict:
        """Raw AI2-THOR metadata dict.

        Used for I_goal checks and episode bookkeeping. Must NOT be passed
        into perception or planner implementations as model/planning input.
        """
        ...

    def get_reachable_positions(self) -> List[Pose]:
        """GetReachablePositions wrapper.

        Allowed for episode sampling, scene-level occupancy initialization,
        and sanity checks. Must NOT be called by PlannerInterface.
        """
        ...

    def teleport(self, pose: Pose) -> Observation:
        """TeleportFull to `pose`. Used by StateManagerInterface.restore()."""
        ...

    def stop(self) -> None:
        """Stop / close the underlying simulator process."""
        ...


class StateManagerInterface(Protocol):
    """Snapshot/restore/branch manager for Module 4."""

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
        """Deep-copy current internal state into a DecisionState.

        Does not touch the simulator.
        """
        ...

    def restore(self, env: EnvInterface, state: DecisionState) -> None:
        """Restore the simulator to `state.pose`.

        Return value is intentionally None. The restored in-memory
        DecisionState is obtained through `state.clone()` by the caller or
        through the state yielded by `branch()`.
        """
        ...

    def branch(
        self, env: EnvInterface, state: DecisionState
    ) -> ContextManager[DecisionState]:
        """Context manager for side-branch rollout.

        On enter:
            restore(env, state)
            yield state.clone()

        On exit:
            restore(env, state)

        This prevents counterfactual rollout side effects from polluting the
        main trajectory.
        """
        ...


# =============================================================================
# perception/ -- Module 1. SHARED between labeling and inference.
# =============================================================================

class PerceptionInterface(Protocol):

    def initialize_occupancy_map(
        self,
        scene_name: str,
        resolution: float,
        padding: float,
    ) -> OccupancyMap:
        """Initialize a scene-level fixed-size occupancy grid.

        The implementation may use scene bounds or reachable positions to set
        grid extent. The resulting map is still a lightweight occupancy /
        explored mask, not a dense semantic map.
        """
        ...

    def update_occupancy(
        self, occupancy: OccupancyMap, obs: Observation
    ) -> OccupancyMap:
        """Back-project depth into the occupancy/explored mask."""
        ...

    def detect_frontiers(
        self, occupancy: OccupancyMap, pose: Pose
    ) -> List[FrontierFeatures]:
        """Detect and cluster frontier cells. Returns raw candidates before
        K_max prefiltering."""
        ...

    def extract_features(
        self,
        occupancy: OccupancyMap,
        obs: Observation,
        frontier_cells,
    ) -> FrontierFeatures:
        """Compute x_k, n_k, s_k, v_k^vis, v_k^sem for one frontier cluster."""
        ...

    def prefilter_frontiers(
        self,
        frontiers: List[FrontierFeatures],
        pose: Pose,
        k_max: int,
    ) -> List[FrontierFeatures]:
        """Deterministically keep at most k_max candidates using only
        online-observable information.

        Must not use target position, target visibility, or oracle path cost.
        """
        ...


# =============================================================================
# graph/ -- Modules 2 & 3. SHARED between labeling and inference.
# =============================================================================

class GraphInterface(Protocol):

    def update_graph(
        self,
        graph: DecisionGraph,
        obs: Observation,
        pose: Pose,
        frontiers: List[FrontierFeatures],
        step_index: int,
    ) -> DecisionGraph:
        """Update decision nodes, frontier nodes, and graph edges."""
        ...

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
        """Apply the observable low-utility rule."""
        ...


# =============================================================================
# planner/ -- SHARED between labeling and inference. NO ORACLE INFO.
# =============================================================================

class PlannerInterface(Protocol):

    def plan_to_frontier(
        self,
        occupancy: OccupancyMap,
        pose: Pose,
        frontier: FrontierFeatures,
        h_nav_max: int,
    ) -> PlannerResult:
        """Return a bounded sequence of low-level actions toward frontier.

        Must not call EnvInterface.get_reachable_positions() or use global
        path oracle information.
        """
        ...

    def observation_routine(self, h_obs: int) -> List[str]:
        """Fixed action sequence executed after arrival."""
        ...


# =============================================================================
# labeling/ -- Module 4
# =============================================================================

class LabelingInterface(Protocol):

    def rollout(
        self,
        env: EnvInterface,
        state_manager: StateManagerInterface,
        perception: PerceptionInterface,
        graph_mod: GraphInterface,
        planner: PlannerInterface,
        state: DecisionState,
        frontier: FrontierFeatures,
        config: dict,
    ) -> RolloutResult:
        """Run one counterfactual rollout for one frontier.

        Must be called inside state_manager.branch(env, state).
        """
        ...

    def compute_utility(
        self, results: List[RolloutResult], config: dict
    ) -> List[FrontierUtility]:
        """Normalize progress metrics within one candidate frontier set and
        compute U(f_k)."""
        ...

    def build_training_sample(
        self,
        state: DecisionState,
        utilities: List[FrontierUtility],
        tau: float,
    ) -> TrainingSample:
        """Produce (G_t, F_t, c, pi*, q) from state and utilities."""
        ...


# =============================================================================
# models/ -- Module 5
# =============================================================================

class ModelInterface(Protocol):

    def forward(
        self,
        graph: DecisionGraph,
        frontier_ids: List[str],
        category: str,
    ) -> Dict[str, float]:
        """Return V_hat(f_k) for each frontier_id.

        Input is only (graph, frontier_ids, category).
        """
        ...
