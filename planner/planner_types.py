"""
planner/planner_types.py — Shared types for all planner modules
=================================================================

Defines ``SharedPlannerConfig`` and ``PlanResult`` in a single, cycle-free
module so that both ``grid_planner.py`` and ``shared_planner.py`` can
import them without circular dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class SharedPlannerConfig:
    """Configuration for the shared local planner.

    Attributes:
        grid_resolution: Metres per occupancy-grid cell.
        rotate_angle: Degrees per discrete rotation action.
        max_plan_steps: Hard cap on number of actions returned.
        allow_unknown: If True, UNKNOWN cells are traversable.
        obstacle_values: Grid values treated as obstacles.
        free_values: Grid values treated as free space.
        unknown_values: Grid values treated as unknown.
    """

    grid_resolution: float = 0.25
    rotate_angle: float = 90.0
    max_plan_steps: int = 200
    allow_unknown: bool = False
    obstacle_values: Tuple[int, ...] = (2,)       # CellState.OCCUPIED.value
    free_values: Tuple[int, ...] = (1,)            # CellState.FREE.value
    unknown_values: Tuple[int, ...] = (0,)          # CellState.UNKNOWN.value


@dataclass
class PlanResult:
    """Unified planner output consumed by labeling and inference.

    Attributes:
        reached: True if the planner found a valid plan to the frontier.
        actions: Low-level action sequence (MoveAhead, RotateRight, …).
        cost: Action count (used as a proxy for traversal cost).
        path: Grid-cell path from start to goal (for debugging).
        error: Reason string when reached=False.
    """

    reached: bool
    actions: List[str]
    cost: float
    path: List[Tuple[int, int]] = field(default_factory=list)
    error: str = ""
