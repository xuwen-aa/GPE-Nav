"""
labeling/oracle_labeler.py — Module 4.3: Counterfactual Rollout Labeler
=========================================================================

Evaluates each candidate frontier f_k through a counterfactual rollout,
producing ``FrontierRolloutResult`` with progress metrics.

Uses duck typing: depends on ``core.types`` and the shared perception /
planner / graph contracts, NOT on concrete AI2-THOR or AllenAct classes.

The caller must supply objects that satisfy the expected protocols
(e.g. ``state_manager.branch(env, state)`` → context-manager yielding
a cloned DecisionState).
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any, List, Optional

import numpy as np

from core.types import (
    DecisionState,
    FrontierFeatures,
    Observation,
    OccupancyMap,
    Pose,
)
from labeling.progress_metrics import (
    ProgressMetricConfig,
    ProgressMetrics,
    build_progress_metrics,
)

# ---------------------------------------------------------------------------
# Import target_visible (shared success criterion).
# ---------------------------------------------------------------------------
try:
    from evaluation.success_criterion import target_visible as _target_visible_fn
except ImportError:  # pragma: no cover
    def _target_visible_fn(metadata, target_category, config=None) -> bool:  # type: ignore[no-redef]
        return False


# =============================================================================
# Configuration & result types
# =============================================================================


@dataclass
class OracleLabelerConfig:
    """Configuration for ProgressOracleLabeler.

    Attributes:
        max_rollout_steps: Max low-level actions to execute per rollout.
        observation_steps: Number of rotation steps in the observation routine.
        tau_area: Low-utility area threshold forwarded to progress metrics.
    """

    max_rollout_steps: int = 40
    observation_steps: int = 4
    tau_area: int = 50


@dataclass
class FrontierRolloutResult:
    """Outcome of evaluating one frontier via counterfactual rollout.

    Attributes:
        frontier_id: The frontier that was targeted.
        metrics: Aggregate progress signals (zeroed on planner / step failure).
        reached: Whether the planner successfully delivered the agent.
        planner_cost: Total low-level actions executed during the rollout.
        error: Human-readable error string if the rollout failed.
    """

    frontier_id: str
    metrics: ProgressMetrics
    reached: bool
    planner_cost: float
    error: Optional[str] = None


# =============================================================================
# ProgressOracleLabeler
# =============================================================================


class ProgressOracleLabeler:
    """Evaluates one frontier via counterfactual rollout.

    All dependencies (env, state_manager, perception, planner, graph_updater)
    are duck-typed — the class only calls methods from the documented
    interfaces, never imports concrete implementations.
    """

    def __init__(
        self,
        env: Any,                 # EnvInterface-like
        state_manager: Any,       # StateManagerInterface-like
        perception: Any,          # PerceptionInterface-like
        planner: Any,             # PlannerInterface-like
        graph_updater: Any,       # GraphInterface-like (for mark_low_utility)
        config: Optional[OracleLabelerConfig] = None,
    ) -> None:
        self.env = env
        self.state_manager = state_manager
        self.perception = perception
        self.planner = planner
        self.graph_updater = graph_updater
        self.config = config or OracleLabelerConfig()

    # -----------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------

    def evaluate_frontier(
        self,
        state: DecisionState,
        frontier: FrontierFeatures,
    ) -> FrontierRolloutResult:
        """Run one counterfactual rollout for *frontier* from *state*.

        Executed inside ``state_manager.branch(env, state)`` so that side
        effects do not pollute the main trajectory.
        """
        try:
            with self.state_manager.branch(self.env, state) as branch_state:
                return self._run_rollout(branch_state, frontier)
        except Exception as exc:
            return FrontierRolloutResult(
                frontier_id=frontier.frontier_id,
                metrics=ProgressMetrics(
                    delta_area=0, delta_frontiers=0,
                    i_goal=False, cost=0.0, i_low=True,
                ),
                reached=False,
                planner_cost=0.0,
                error=f"branch_failed: {exc}",
            )

    # -----------------------------------------------------------------
    # Internal helpers
    # -----------------------------------------------------------------

    @staticmethod
    def _failed_result(
        frontier_id: str,
        cost: float,
        error: str,
    ) -> FrontierRolloutResult:
        """Convenience: build a failure result with zeroed metrics."""
        return FrontierRolloutResult(
            frontier_id=frontier_id,
            metrics=ProgressMetrics(
                delta_area=0, delta_frontiers=0,
                i_goal=False, cost=cost, i_low=True,
            ),
            reached=False,
            planner_cost=cost,
            error=error,
        )

    def _get_latest_observation(self, fallback_pose: Pose) -> Observation:
        """Best-effort: obtain the current Observation from the env.

        Priority:
          1. ``env.get_observation()``
          2. ``env.step("Pass")`` — if it returns an Observation, use it.
          3. If the result has a ``.observation`` attribute, use that.
          4. Fall back to a minimal Observation.
        """
        # 1.  Direct get_observation
        if hasattr(self.env, "get_observation"):
            obs = self.env.get_observation()
            if isinstance(obs, Observation):
                return obs

        # 2.  env.step("Pass")
        if hasattr(self.env, "step"):
            result = self.env.step("Pass")
            if isinstance(result, Observation):
                return result
            if hasattr(result, "observation"):
                obs = getattr(result, "observation")
                if isinstance(obs, Observation):
                    return obs

        # 3.  Fallback minimal Observation
        metadata = {}
        if hasattr(self.env, "get_metadata"):
            metadata = self.env.get_metadata()
        return Observation(
            rgb=np.zeros((1, 1, 3), dtype=np.uint8),
            depth=np.zeros((1, 1), dtype=np.float32),
            pose=fallback_pose,
            raw_metadata=metadata,
        )

    # -----------------------------------------------------------------
    # Core rollout logic
    # -----------------------------------------------------------------

    def _run_rollout(
        self,
        state: DecisionState,
        frontier: FrontierFeatures,
    ) -> FrontierRolloutResult:
        """Core rollout logic (called inside a branch context)."""
        cfg = self.config
        fid = frontier.frontier_id

        # ---- snapshots before ----
        before_occ: OccupancyMap = state.occupancy.clone()
        before_frontiers: List[FrontierFeatures] = deepcopy(
            state.frontier_set
        )

        # ---- plan to frontier ----
        plan_result = self.planner.plan_to_frontier(
            state.occupancy, state.pose, frontier, cfg.max_rollout_steps
        )

        reached = getattr(plan_result, "reached", False)
        actions = getattr(plan_result, "actions", [])

        # ---- early exit on planner failure ----
        if not reached:
            plan_err = getattr(plan_result, "error", "")
            error_msg = f"planner_failed: {plan_err}" if plan_err else "planner_failed"
            return self._failed_result(fid, 0.0, error_msg)

        # ---- execute actions (limited) ----
        cost = 0.0
        for action in actions:
            if cost >= cfg.max_rollout_steps:
                break
            try:
                self.env.step(action)
            except Exception as exc:
                return self._failed_result(fid, cost, f"env_step_failed: {exc}")
            cost += 1.0

        # ---- observation routine ----
        for _ in range(cfg.observation_steps):
            try:
                self.env.step("RotateRight")
            except Exception as exc:
                return self._failed_result(fid, cost, f"env_step_failed: {exc}")
            cost += 1.0

        # ---- update occupancy with latest observation ----
        latest_obs = self._get_latest_observation(state.pose)
        # If _get_latest_observation called env.step("Pass") internally,
        # that step is already counted by env.step_count; we do NOT add
        # cost here because "Pass" is a sensor-only action that the
        # planner does not include in its action list.
        self.perception.update_occupancy(state.occupancy, latest_obs)
        after_occ: OccupancyMap = state.occupancy

        # ---- detect frontiers after ----
        detect_pose = latest_obs.pose if latest_obs.pose is not None else state.pose
        after_frontiers_raw = self.perception.detect_frontiers(
            after_occ, detect_pose
        )
        after_frontiers = _ensure_frontier_features_list(
            self.perception, after_occ, after_frontiers_raw
        )

        # ---- I_goal ----
        metadata = self.env.get_metadata()
        i_goal = _target_visible_fn(metadata, state.target_category)

        # ---- progress metrics ----
        pcfg = ProgressMetricConfig(tau_area=cfg.tau_area)
        metrics = build_progress_metrics(
            before_occupancy=before_occ,
            after_occupancy=after_occ,
            before_frontiers=before_frontiers,
            after_frontiers=after_frontiers,
            i_goal=i_goal,
            cost=cost,
            config=pcfg,
        )

        # ---- low-utility update on graph ----
        source_dec_id = state.graph.metadata.get("last_decision_node_id", "")
        if source_dec_id:
            try:
                self.graph_updater.mark_low_utility(
                    graph=state.graph,
                    source_decision_id=source_dec_id,
                    delta_area=metrics.delta_area,
                    delta_frontiers=metrics.delta_frontiers,
                    i_goal=metrics.i_goal,
                    tau_area=cfg.tau_area,
                    step_index=state.step_index,
                )
            except NotImplementedError:
                pass  # Module 3 may not be wired yet

        return FrontierRolloutResult(
            frontier_id=fid,
            metrics=metrics,
            reached=True,
            planner_cost=cost,
        )


# =============================================================================
# Internal helpers
# =============================================================================


def _ensure_frontier_features_list(
    perception: Any,
    occupancy: Any,
    raw: Any,
) -> List[FrontierFeatures]:
    """Convert raw detection output to ``List[FrontierFeatures]``.

    The raw output may already be ``List[FrontierFeatures]`` (from
    perception_pipeline) or ``List[FrontierCluster]`` (from the detector).
    We handle both.
    """
    if not raw:
        return []

    # Already FrontierFeatures list
    if isinstance(raw[0], FrontierFeatures):
        return raw

    # FrontierCluster list — extract features for each
    dummy_obs = Observation(
        rgb=np.zeros((1, 1, 3), dtype=np.uint8),
        depth=np.zeros((1, 1), dtype=np.float32),
    )
    return [
        perception.extract_features(occupancy, dummy_obs, cluster)
        for cluster in raw
    ]
