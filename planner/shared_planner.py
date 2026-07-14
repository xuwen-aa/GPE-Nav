"""
planner/shared_planner.py — Module 8: Shared Local Planner
=============================================================

Defines SharedLocalPlanner for frontier navigation.

Shared by:
  - labeling/oracle_labeler.py counterfactual rollout
  - inference/online_agent.py online inference

Design constraints:
  - no target-object position
  - no oracle shortest path
  - no AI2-THOR / AllenAct / torch imports
  - numpy + stdlib only
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

from core.types import FrontierFeatures, OccupancyMap, Pose
from planner.grid_planner import astar_grid_path, is_traversable, world_to_grid
from planner.action_converter import path_to_actions
from planner.planner_types import PlanResult, SharedPlannerConfig


GridCell = Tuple[int, int]


def _in_bounds(row: int, col: int, occupancy: OccupancyMap) -> bool:
    height, width = occupancy.grid.shape
    return 0 <= row < height and 0 <= col < width


def _manhattan(a: GridCell, b: GridCell) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _candidate_goal_cells_around_frontier(
    occupancy: OccupancyMap,
    start_rc: GridCell,
    frontier_rc: GridCell,
    cfg: SharedPlannerConfig,
    max_radius: int = 12,
    max_candidates: int = 80,
    min_start_distance: int = 1,
) -> List[GridCell]:
    """Return traversable cells near a frontier, sorted for local planning.

    A frontier centroid often lies on an unknown/free boundary. Planning
    directly to that centroid cell is brittle because the centroid may be
    unknown, occupied, or collapsed to the agent's current free cell. This
    helper gathers nearby traversable cells and lets A* choose a reachable one.

    Cells that are too close to the start are skipped to avoid producing
    path=[start] and an empty low-level action list.
    """
    fr, fc = frontier_rc
    candidates: List[GridCell] = []

    for radius in range(0, max_radius + 1):
        ring: List[GridCell] = []
        r_min = fr - radius
        r_max = fr + radius
        c_min = fc - radius
        c_max = fc + radius

        for r in range(r_min, r_max + 1):
            for c in range(c_min, c_max + 1):
                if not _in_bounds(r, c, occupancy):
                    continue
                if max(abs(r - fr), abs(c - fc)) != radius:
                    continue
                if _manhattan((r, c), start_rc) < min_start_distance:
                    continue
                value = int(occupancy.grid[r, c])
                if not is_traversable(value, cfg):
                    continue
                ring.append((r, c))

        ring.sort(key=lambda rc: (_manhattan(rc, frontier_rc), _manhattan(rc, start_rc)))
        candidates.extend(ring)

        if len(candidates) >= max_candidates:
            break

    seen = set()
    unique: List[GridCell] = []
    for rc in candidates:
        if rc in seen:
            continue
        seen.add(rc)
        unique.append(rc)

    return unique[:max_candidates]


def _dedupe_path(path: List[GridCell]) -> List[GridCell]:
    if not path:
        return []
    out = [path[0]]
    for cell in path[1:]:
        if cell != out[-1]:
            out.append(cell)
    return out


def _norm_yaw(yaw: float) -> float:
    return float(yaw) % 360.0


def _yaw_from_xz(dx: float, dz: float) -> Optional[float]:
    """Convert x-z direction to AI2-THOR yaw convention.

    In this project convention:
        yaw 0   -> +z
        yaw 90  -> +x
        yaw 180 -> -z
        yaw 270 -> -x
    """
    if abs(dx) < 1e-6 and abs(dz) < 1e-6:
        return None

    if abs(dx) >= abs(dz):
        return 90.0 if dx > 0 else 270.0
    return 0.0 if dz > 0 else 180.0


def _turn_actions_to_yaw(current_yaw: float, desired_yaw: float, cfg: SharedPlannerConfig) -> List[str]:
    step = float(cfg.rotate_angle) if cfg.rotate_angle else 90.0
    # The rest of the stack assumes 90-degree discrete rotations.
    if abs(step - 90.0) > 1e-6:
        step = 90.0

    cur = _norm_yaw(current_yaw)
    des = _norm_yaw(desired_yaw)
    delta_right = (des - cur) % 360.0
    right_turns = int(round(delta_right / step)) % 4
    left_turns = (4 - right_turns) % 4

    if right_turns <= left_turns:
        return ["RotateRight"] * right_turns
    return ["RotateLeft"] * left_turns


def _frontier_probe_actions(
    pose: Pose,
    frontier: FrontierFeatures,
    cfg: SharedPlannerConfig,
) -> List[str]:
    """Return a small action sequence that crosses a frontier boundary.

    This is used when grid planning collapses to path=[start].  The planner is
    already at the frontier vicinity, but pure observation would only rotate in
    place forever.  We therefore face the frontier normal when available and
    attempt one MoveAhead to cross into the unexplored side.
    """
    desired_yaw: Optional[float] = None

    try:
        normal = getattr(frontier, "normal", None)
        if normal is not None and len(normal) >= 2:
            desired_yaw = _yaw_from_xz(float(normal[0]), float(normal[1]))
    except Exception:
        desired_yaw = None

    if desired_yaw is None:
        try:
            dx = float(frontier.position[0]) - float(pose.x)
            dz = float(frontier.position[2]) - float(pose.z)
            desired_yaw = _yaw_from_xz(dx, dz)
        except Exception:
            desired_yaw = None

    actions: List[str] = []
    if desired_yaw is not None:
        actions.extend(_turn_actions_to_yaw(pose.rotation_y, desired_yaw, cfg))

    actions.append("MoveAhead")
    return actions


class SharedLocalPlanner:
    """Grid-based local planner for frontier navigation.

    The selected frontier is treated as a region to approach and cross, not a
    single cell that must be entered. This is important because frontier
    centroids can be unknown, occupied, or numerically collapse to the current
    cell in a sparse local occupancy map.
    """

    def __init__(self, config: Optional[SharedPlannerConfig] = None) -> None:
        self.config = config or SharedPlannerConfig()

    def plan_to_frontier(
        self,
        occupancy: OccupancyMap,
        pose: Pose,
        frontier: FrontierFeatures,
        max_steps: Optional[int] = None,
    ) -> PlanResult:
        """Plan from current pose to the vicinity of a selected frontier."""
        cfg = self.config

        if occupancy is None or getattr(occupancy, "grid", None) is None:
            return PlanResult(
                reached=False,
                actions=[],
                cost=0.0,
                path=[],
                error="invalid_occupancy",
            )

        start_rc = world_to_grid(pose.x, pose.z, occupancy)
        frontier_rc = world_to_grid(
            float(frontier.position[0]),
            float(frontier.position[2]),
            occupancy,
        )

        height, width = occupancy.grid.shape
        sr, sc = start_rc
        fr, fc = frontier_rc
        if not (0 <= sr < height and 0 <= sc < width):
            return PlanResult(
                reached=False,
                actions=[],
                cost=0.0,
                path=[],
                error="start_out_of_bounds",
            )
        if not (0 <= fr < height and 0 <= fc < width):
            return PlanResult(
                reached=False,
                actions=[],
                cost=0.0,
                path=[],
                error="frontier_out_of_bounds",
            )

        best_path: List[GridCell] = []

        # Fast path. Use it only when it actually moves away from start.
        direct_path = _dedupe_path(astar_grid_path(occupancy, start_rc, frontier_rc, cfg))
        if len(direct_path) >= 2:
            best_path = direct_path

        # Robust path: search many traversable cells near the selected frontier.
        if not best_path:
            candidate_goals = _candidate_goal_cells_around_frontier(
                occupancy=occupancy,
                start_rc=start_rc,
                frontier_rc=frontier_rc,
                cfg=cfg,
                max_radius=12,
                max_candidates=80,
                min_start_distance=1,
            )

            for goal_rc in candidate_goals:
                path = _dedupe_path(astar_grid_path(occupancy, start_rc, goal_rc, cfg))
                if len(path) < 2:
                    continue
                if not best_path or len(path) < len(best_path):
                    best_path = path

        limit = max_steps if max_steps is not None else cfg.max_plan_steps

        if best_path:
            actions = path_to_actions(best_path, pose.rotation_y, cfg)
            if len(actions) > limit:
                return PlanResult(
                    reached=False,
                    actions=actions[:limit],
                    cost=float(limit),
                    path=best_path,
                    error="exceed_max_steps",
                )
            if actions:
                return PlanResult(
                    reached=True,
                    actions=actions,
                    cost=float(len(actions)),
                    path=best_path,
                    error="",
                )

        # If planning collapses to the current cell, actively cross the frontier
        # instead of returning an empty plan that triggers endless rotation.
        probe_actions = _frontier_probe_actions(pose, frontier, cfg)
        if len(probe_actions) > limit:
            probe_actions = probe_actions[:limit]

        if probe_actions:
            return PlanResult(
                reached=True,
                actions=probe_actions,
                cost=float(len(probe_actions)),
                path=[start_rc],
                error="frontier_probe",
            )

        return PlanResult(
            reached=False,
            actions=[],
            cost=0.0,
            path=[],
            error="no_reachable_frontier_vicinity",
        )
