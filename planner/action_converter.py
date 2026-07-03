"""
planner/action_converter.py — Module 8.2: Path → Action Converter
====================================================================

Converts a grid-cell path into a sequence of AI2-THOR-compatible
low-level actions (RotateRight / RotateLeft / MoveAhead).

Heading convention:
    rotation_y = 0   → +z  (row +1, col  0)
    rotation_y = 90  → +x  (row  0, col +1)
    rotation_y = 180 → -z  (row -1, col  0)
    rotation_y = 270 → -x  (row  0, col -1)
"""

from __future__ import annotations

from typing import List, Optional, Tuple

from planner.planner_types import SharedPlannerConfig


# =============================================================================
# Rotation ↔ direction
# =============================================================================


def heading_to_direction(rotation_y: float) -> Tuple[int, int]:
    """Map yaw angle (degrees) to a grid-step direction (dr, dc)."""
    # Normalise to [0, 360)
    r = rotation_y % 360.0
    if r < 45 or r >= 315:
        return (1, 0)    # +z  → row+1, col
    elif 45 <= r < 135:
        return (0, 1)    # +x  → row,   col+1
    elif 135 <= r < 225:
        return (-1, 0)   # -z  → row-1, col
    else:  # 225 <= r < 315
        return (0, -1)   # -x  → row,   col-1


def direction_to_rotation(delta: Tuple[int, int]) -> float:
    """Map a grid-step direction (dr, dc) back to a yaw angle.

    Returns an angle in [0, 360).
    """
    dr, dc = delta
    if dr == 1 and dc == 0:
        return 0.0     # +z
    elif dr == 0 and dc == 1:
        return 90.0    # +x
    elif dr == -1 and dc == 0:
        return 180.0   # -z
    elif dr == 0 and dc == -1:
        return 270.0   # -x
    return 0.0  # fallback (should not happen with 4-neighbour)


# =============================================================================
# Path → actions
# =============================================================================


def path_to_actions(
    path: List[Tuple[int, int]],
    start_rotation_y: float,
    config: Optional[SharedPlannerConfig] = None,
) -> List[str]:
    """Convert a grid path into a sequence of low-level actions.

    Args:
        path: List of (row, col) cells, path[0] is the start cell.
        start_rotation_y: Agent's initial yaw in degrees.
        config: Planner configuration (uses ``rotate_angle``).

    Returns:
        List of action strings (RotateRight / RotateLeft / MoveAhead).
        Empty if the path has fewer than 2 cells.
    """
    if len(path) < 2:
        return []

    cfg = config or SharedPlannerConfig()
    angle = float(cfg.rotate_angle)
    actions: List[str] = []
    current_yaw = start_rotation_y % 360.0

    for i in range(1, len(path)):
        dr = path[i][0] - path[i - 1][0]
        dc = path[i][1] - path[i - 1][1]

        if dr == 0 and dc == 0:
            continue

        target_yaw = direction_to_rotation((dr, dc))
        delta_yaw = _shortest_rotation_delta(current_yaw, target_yaw)

        # Rotate to face the target direction — bounded integer steps
        n_turns = int(round(abs(delta_yaw) / angle))
        n_turns = min(n_turns, 4)  # hard cap: at most 4 × 90°
        if delta_yaw > 0:
            actions.extend(["RotateRight"] * n_turns)
            current_yaw = (current_yaw + angle * n_turns) % 360.0
        else:
            actions.extend(["RotateLeft"] * n_turns)
            current_yaw = (current_yaw - angle * n_turns) % 360.0

        # Move forward
        actions.append("MoveAhead")

    return actions


# =============================================================================
# Internal
# =============================================================================


def _shortest_rotation_delta(current: float, target: float) -> float:
    """Signed shortest angular distance from *current* to *target* (degrees).

    Positive → RotateRight, negative → RotateLeft.
    """
    delta = (target - current) % 360.0
    if delta > 180.0:
        delta -= 360.0
    return delta
