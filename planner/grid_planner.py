"""
planner/grid_planner.py — Module 8.1: Grid-Based A* Planner
==============================================================

Pure-Python A* search on an ``OccupancyMap`` grid with 4-neighbour
connectivity.  No scipy / networkx / torch dependencies.
"""

from __future__ import annotations

import heapq
import math
from typing import List, Optional, Set, Tuple

from core.types import OccupancyMap
from planner.planner_types import SharedPlannerConfig


# =============================================================================
# Coordinate conversion
# =============================================================================


def world_to_grid(
    x: float, z: float, occupancy: OccupancyMap
) -> Tuple[int, int]:
    """Convert world (x, z) → grid (row, col)."""
    ox, oz = occupancy.origin
    col = int(round((x - ox) / occupancy.resolution))
    row = int(round((z - oz) / occupancy.resolution))
    return row, col


def grid_to_world(
    row: int, col: int, occupancy: OccupancyMap
) -> Tuple[float, float]:
    """Convert grid (row, col) → world (x, z)."""
    ox, oz = occupancy.origin
    x = ox + col * occupancy.resolution
    z = oz + row * occupancy.resolution
    return x, z


# =============================================================================
# Traversability
# =============================================================================


def is_traversable(value: int, config: SharedPlannerConfig) -> bool:
    """Return True if a grid cell with *value* can be entered."""
    if value in config.free_values:
        return True
    if value in config.unknown_values:
        return config.allow_unknown
    # obstacle or anything else → blocked
    return False


def _nearest_traversable(
    row: int,
    col: int,
    occupancy: OccupancyMap,
    config: SharedPlannerConfig,
    max_radius: int = 5,
) -> Optional[Tuple[int, int]]:
    """If (row, col) is blocked, search for the nearest traversable neighbour
    within *max_radius* (Manhattan distance)."""
    if is_traversable(int(occupancy.grid[row, col]), config):
        return (row, col)

    H, W = occupancy.grid.shape
    best: Optional[Tuple[int, int]] = None
    best_dist = max_radius + 1

    for r in range(max(0, row - max_radius), min(H, row + max_radius + 1)):
        for c in range(
            max(0, col - max_radius), min(W, col + max_radius + 1)
        ):
            if is_traversable(int(occupancy.grid[r, c]), config):
                d = abs(r - row) + abs(c - col)
                if d < best_dist:
                    best_dist = d
                    best = (r, c)

    return best


# =============================================================================
# A* search
# =============================================================================


def astar_grid_path(
    occupancy: OccupancyMap,
    start: Tuple[int, int],
    goal: Tuple[int, int],
    config: Optional[SharedPlannerConfig] = None,
) -> List[Tuple[int, int]]:
    """A* search on *occupancy* from *start* to *goal*.

    Args:
        occupancy: The occupancy / explored mask.
        start: (row, col) start cell.
        goal: (row, col) target cell.
        config: Planner configuration.

    Returns:
        List of (row, col) cells from start to goal (inclusive),
        or an empty list if no path exists.
    """
    cfg = config or SharedPlannerConfig()
    H, W = occupancy.grid.shape

    # Bounds check
    sr, sc = start
    gr, gc = goal
    if not (0 <= sr < H and 0 <= sc < W):
        return []
    if not (0 <= gr < H and 0 <= gc < W):
        return []

    # If goal is blocked, search for nearest traversable neighbour
    goal_resolved = _nearest_traversable(gr, gc, occupancy, cfg)
    if goal_resolved is None:
        return []
    gr, gc = goal_resolved

    # If start is blocked, also resolve
    start_resolved = _nearest_traversable(sr, sc, occupancy, cfg)
    if start_resolved is None:
        return []
    sr, sc = start_resolved

    if (sr, sc) == (gr, gc):
        return [(sr, sc)]

    # A* data structures
    def heuristic(r: int, c: int) -> float:
        return abs(r - gr) + abs(c - gc)

    open_set: List[Tuple[float, int, int, int]] = []
    heapq.heappush(open_set, (heuristic(sr, sc), 0, sr, sc))
    g_score = {(sr, sc): 0}
    parent: dict = {}

    # 4-neighbour offsets (row, col): up, down, left, right
    neighbours = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    while open_set:
        _, g, r, c = heapq.heappop(open_set)

        if (r, c) == (gr, gc):
            # Reconstruct path
            path = [(r, c)]
            while (r, c) in parent:
                r, c = parent[(r, c)]
                path.append((r, c))
            path.reverse()
            return path

        for dr, dc in neighbours:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < H and 0 <= nc < W):
                continue
            if not is_traversable(int(occupancy.grid[nr, nc]), cfg):
                continue

            new_g = g + 1
            if new_g < g_score.get((nr, nc), float("inf")):
                g_score[(nr, nc)] = new_g
                f = new_g + heuristic(nr, nc)
                heapq.heappush(open_set, (f, new_g, nr, nc))
                parent[(nr, nc)] = (r, c)

    return []  # no path found
