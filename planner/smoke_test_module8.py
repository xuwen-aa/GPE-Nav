"""
Smoke test for Module 8: Shared Local Planner
==============================================

Validates grid-based A*, action conversion, and the full planner
pipeline with synthetic occupancy maps -- no AI2-THOR required.

Tests:
  1. world <-> grid coordinate roundtrip.
  2. A* finds path through a gap.
  3. A* returns empty when fully blocked.
  4. path_to_actions generates non-empty action list.
  5. SharedLocalPlanner plan_to_frontier -> reached=True.
  6. SharedLocalPlanner fully blocked -> reached=False, error="no_path".
  7. max_steps truncation -> reached=False, error="exceed_max_steps".

Run:
    python planner/smoke_test_module8.py
    python -m planner.smoke_test_module8
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Tuple

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np

from core.types import (  # noqa: E402
    CellState,
    FrontierFeatures,
    FrontierStatus,
    OccupancyMap,
    Pose,
)
from planner.planner_types import (  # noqa: E402
    PlanResult,
    SharedPlannerConfig,
)
from planner.shared_planner import (  # noqa: E402
    SharedLocalPlanner,
)
from planner.grid_planner import (  # noqa: E402
    astar_grid_path,
    grid_to_world,
    is_traversable,
    world_to_grid,
)
from planner.action_converter import (  # noqa: E402
    heading_to_direction,
    path_to_actions,
)


# ===========================================================================
# Helper -- build occupancy maps
# ===========================================================================


def _make_occ(grid: np.ndarray) -> OccupancyMap:
    return OccupancyMap(
        grid=grid, resolution=0.25, origin=(-2.5, -2.5),
        scene_id="test", padding=0.0, fixed_size=True,
    )


def _make_gap_wall_grid() -> np.ndarray:
    """20×20 grid with a vertical wall that has a single gap.

    Layout:
      - All cells FREE initially.
      - A vertical wall at col=10 from row=0..19 EXCEPT a gap at row=8..11.
    """
    grid = np.full((20, 20), CellState.FREE.value, dtype=np.int8)
    # Vertical wall
    for r in range(20):
        if r < 8 or r > 11:
            grid[r, 10] = CellState.OCCUPIED.value
    return grid


def _make_fully_blocked_grid() -> np.ndarray:
    """20×20 grid with an unbroken vertical wall at col=10."""
    grid = np.full((20, 20), CellState.FREE.value, dtype=np.int8)
    grid[:, 10] = CellState.OCCUPIED.value
    return grid


# ===========================================================================
# Tests
# ===========================================================================


def test_world_grid_roundtrip() -> None:
    """world_to_grid -> grid_to_world returns approximately the input."""
    occ = _make_occ(np.full((20, 20), CellState.FREE.value, dtype=np.int8))
    x, z = 1.0, -0.5
    r, c = world_to_grid(x, z, occ)
    x2, z2 = grid_to_world(r, c, occ)
    assert abs(x - x2) < occ.resolution, f"x drift: {x} -> {x2}"
    assert abs(z - z2) < occ.resolution, f"z drift: {z} -> {z2}"
    print(f"  [PASS] world<->grid roundtrip: ({x},{z}) -> ({r},{c}) -> ({x2:.2f},{z2:.2f})")


def test_astar_finds_path() -> None:
    """A* finds a path from left to right through the wall gap."""
    occ = _make_occ(_make_gap_wall_grid())
    start = world_to_grid(-1.5, 0.5, occ)   # left side, near gap row
    goal = world_to_grid(1.5, 0.5, occ)      # right side

    path = astar_grid_path(occ, start, goal)
    assert len(path) > 0, "A* should find a path through the gap"
    # Path crosses from left to right
    cols = [c for _, c in path]
    assert min(cols) < 10 and max(cols) > 10, (
        f"Path should cross the wall: cols={set(cols)}"
    )
    print(f"  [PASS] A* finds path through gap: {len(path)} cells")


def test_astar_no_path_when_blocked() -> None:
    """A* returns empty list when the wall has no gap."""
    occ = _make_occ(_make_fully_blocked_grid())
    start = world_to_grid(-1.5, 0.5, occ)
    goal = world_to_grid(1.5, 0.5, occ)

    path = astar_grid_path(occ, start, goal)
    assert len(path) == 0, f"A* should return empty, got {len(path)} cells"
    print("  [PASS] A* returns empty when fully blocked")


def test_path_to_actions() -> None:
    """path_to_actions generates a non-empty action list."""
    # Simple 3-cell straight path along +z (row+1 each step)
    path: List[Tuple[int, int]] = [(5, 5), (6, 5), (7, 5)]
    actions = path_to_actions(path, start_rotation_y=0.0)
    assert len(actions) > 0, "Expected non-empty actions"
    # Should be: MoveAhead (already facing +z), MoveAhead
    assert actions == ["MoveAhead", "MoveAhead"], (
        f"Expected [MoveAhead, MoveAhead], got {actions}"
    )
    print(f"  [PASS] path_to_actions: {actions}")


def test_path_to_actions_with_rotation() -> None:
    """Path requiring a 90° right turn before moving."""
    # Start at (5,5), go to (5,6) = +x direction
    path: List[Tuple[int, int]] = [(5, 5), (5, 6)]
    actions = path_to_actions(path, start_rotation_y=0.0)
    # Facing +z -> need to face +x: RotateRight 90° -> MoveAhead
    assert actions == ["RotateRight", "MoveAhead"], (
        f"Expected [RotateRight, MoveAhead], got {actions}"
    )
    print(f"  [PASS] path_to_actions with rotation: {actions}")


def test_planner_reached_true() -> None:
    """SharedLocalPlanner reaches a frontier through the gap."""
    occ = _make_occ(_make_gap_wall_grid())
    pose = Pose(x=-1.5, y=0.9, z=0.5, rotation_y=0.0, horizon=0.0)
    frontier = FrontierFeatures(
        frontier_id="f0",
        position=np.array([1.5, 0.9, 0.5], dtype=np.float32),
        normal=np.array([0.0, 1.0], dtype=np.float32),
        scale=2.0,
        visual_feature=np.zeros(128, dtype=np.float32),
        semantic_feature=np.zeros(32, dtype=np.float32),
        status=FrontierStatus.ACTIVE,
    )

    planner = SharedLocalPlanner()
    result = planner.plan_to_frontier(occ, pose, frontier)

    assert result.reached is True, (
        f"Expected reached=True, got {result.reached}: {result.error}"
    )
    assert len(result.actions) > 0
    assert result.cost > 0
    print(f"  [PASS] plan_to_frontier reached: "
          f"actions={len(result.actions)}, cost={result.cost}")


def test_planner_blocked() -> None:
    """SharedLocalPlanner returns reached=False when fully blocked."""
    occ = _make_occ(_make_fully_blocked_grid())
    pose = Pose(x=-1.5, y=0.9, z=0.5, rotation_y=0.0, horizon=0.0)
    frontier = FrontierFeatures(
        frontier_id="f0",
        position=np.array([1.5, 0.9, 0.5], dtype=np.float32),
        normal=np.array([0.0, 1.0], dtype=np.float32),
        scale=2.0,
        visual_feature=np.zeros(128, dtype=np.float32),
        semantic_feature=np.zeros(32, dtype=np.float32),
        status=FrontierStatus.ACTIVE,
    )

    planner = SharedLocalPlanner()
    result = planner.plan_to_frontier(occ, pose, frontier)

    assert result.reached is False
    assert result.error == "no_path", f"Expected 'no_path', got {result.error!r}"
    print(f"  [PASS] plan_to_frontier blocked: error={result.error!r}")


def test_planner_max_steps_truncation() -> None:
    """max_steps too small -> reached=False with exceed_max_steps."""
    occ = _make_occ(_make_gap_wall_grid())
    pose = Pose(x=-1.5, y=0.9, z=0.5, rotation_y=0.0, horizon=0.0)
    frontier = FrontierFeatures(
        frontier_id="f0",
        position=np.array([1.5, 0.9, 0.5], dtype=np.float32),
        normal=np.array([0.0, 1.0], dtype=np.float32),
        scale=2.0,
        visual_feature=np.zeros(128, dtype=np.float32),
        semantic_feature=np.zeros(32, dtype=np.float32),
        status=FrontierStatus.ACTIVE,
    )

    planner = SharedLocalPlanner()
    result = planner.plan_to_frontier(occ, pose, frontier, max_steps=2)

    assert result.reached is False
    assert result.error == "exceed_max_steps", (
        f"Expected 'exceed_max_steps', got {result.error!r}"
    )
    assert len(result.actions) <= 2
    print(f"  [PASS] max_steps truncation: "
          f"actions={len(result.actions)}, error={result.error!r}")


def test_heading_direction() -> None:
    """heading_to_direction maps yaw angles correctly."""
    assert heading_to_direction(0.0) == (1, 0)     # +z
    assert heading_to_direction(90.0) == (0, 1)     # +x
    assert heading_to_direction(180.0) == (-1, 0)   # -z
    assert heading_to_direction(270.0) == (0, -1)   # -x
    print("  [PASS] heading_to_direction: 0/90/180/270")


# ===========================================================================
# Main
# ===========================================================================


def main() -> None:
    print("Module 8 Smoke Test")
    print("=" * 50)

    print("\n[1] world <-> grid roundtrip")
    test_world_grid_roundtrip()

    print("\n[2] A* finds path through gap")
    test_astar_finds_path()

    print("\n[3] A* no path when blocked")
    test_astar_no_path_when_blocked()

    print("\n[4] path_to_actions -- straight")
    test_path_to_actions()

    print("\n[5] path_to_actions -- with rotation")
    test_path_to_actions_with_rotation()

    print("\n[6] heading_to_direction")
    test_heading_direction()

    print("\n[7] plan_to_frontier -- reached=True")
    test_planner_reached_true()

    print("\n[8] plan_to_frontier -- blocked, reached=False")
    test_planner_blocked()

    print("\n[9] plan_to_frontier -- max_steps truncation")
    test_planner_max_steps_truncation()

    print("\n" + "=" * 50)
    print("All Module 8 smoke tests passed.")


if __name__ == "__main__":
    main()
