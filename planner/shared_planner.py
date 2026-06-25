"""
planner/shared_planner.py — Module 8: Shared Local Planner
=============================================================

Defines ``PlanResult``, ``SharedPlannerConfig``, and ``SharedLocalPlanner``.

This planner is **shared** between:
  - Module 4 ``labeling/oracle_labeler.py`` (counterfactual rollout)
  - Module 7 ``inference/online_agent.py``  (online inference)

Design constraints:
  - No target object position, no oracle shortest path.
  - No AI2-THOR / AllenAct / torch imports.
  - numpy + stdlib only.
"""

from __future__ import annotations

from typing import Optional

from core.types import FrontierFeatures, OccupancyMap, Pose
from planner.grid_planner import astar_grid_path, world_to_grid
from planner.action_converter import path_to_actions
from planner.planner_types import PlanResult, SharedPlannerConfig


# =============================================================================
# SharedLocalPlanner
# =============================================================================


class SharedLocalPlanner:
    """Grid-based local planner for frontier navigation.

    Uses A* on the occupancy grid to find a path from the agent's current
    pose to the vicinity of a selected frontier, then converts the grid
    path to a sequence of low-level actions.
    """

    def __init__(self, config: Optional[SharedPlannerConfig] = None) -> None:
        self.config = config or SharedPlannerConfig()

    # -----------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------

    def plan_to_frontier(
        self,
        occupancy: OccupancyMap,
        pose: Pose,
        frontier: FrontierFeatures,
        max_steps: Optional[int] = None,
    ) -> PlanResult:
        """Plan from current *pose* to *frontier* on *occupancy*.

        Args:
            occupancy: Current occupancy / explored mask.
            pose: Agent pose (x, z used for start).
            frontier: Target frontier (position[0], position[2] used for goal).
            max_steps: Optional action budget.  If the plan exceeds this,
                actions are truncated and ``reached`` is set to False.

        Returns:
            PlanResult with the action sequence and status.
        """
        cfg = self.config

        # 1.  World → grid
        start_rc = world_to_grid(pose.x, pose.z, occupancy)
        goal_rc = world_to_grid(
            float(frontier.position[0]),
            float(frontier.position[2]),
            occupancy,
        )

        # 2.  A* search
        path = astar_grid_path(occupancy, start_rc, goal_rc, cfg)
        if not path:
            return PlanResult(
                reached=False, actions=[], cost=0.0, path=[],
                error="no_path",
            )

        # 3.  Path → actions
        actions = path_to_actions(path, pose.rotation_y, cfg)
        limit = (
            max_steps if max_steps is not None else cfg.max_plan_steps
        )

        # 4.  Truncate if budget exceeded
        if len(actions) > limit:
            return PlanResult(
                reached=False,
                actions=actions[:limit],
                cost=float(limit),
                path=path,
                error="exceed_max_steps",
            )

        return PlanResult(
            reached=True,
            actions=actions,
            cost=float(len(actions)),
            path=path,
        )
