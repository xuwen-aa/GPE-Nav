"""
perception/frontier_detection.py — Module 1.2: Frontier Detection
==================================================================

Detects frontier cells from an OccupancyMap, clusters them via connected
components, and produces per-cluster geometric summaries.

Frontier cell definition:
    A FREE cell that has at least one UNKNOWN neighbour (8-connectivity).

Output: list of FrontierCluster (internal type), consumed by
        frontier_features.py for FrontierFeatures conversion.

This module is NOT a direct PerceptionInterface implementation — it returns
FrontierCluster, not FrontierFeatures.  See perception_pipeline.py for the
interface-level detect_frontiers() that returns List[FrontierFeatures].

Design constraints:
  - numpy + stdlib only.
  - No target category / position / oracle shortest path.
  - No AllenAct imports.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Optional, Tuple

import numpy as np

from core.types import CellState, OccupancyMap, Pose


# =============================================================================
# Configuration
# =============================================================================


@dataclass
class FrontierDetectionConfig:
    """Configuration for FrontierDetector.

    Attributes:
        min_cluster_cells: Clusters with fewer cells are discarded.
        connectivity: Neighbourhood type — 4 or 8.
        min_frontier_distance_cells: Ignore frontier cells closer than this
            many cells to the agent (reduces noisy, immediate frontiers).
    """

    min_cluster_cells: int = 5
    connectivity: int = 8
    min_frontier_distance_cells: int = 2


# =============================================================================
# Internal data structure
# =============================================================================


@dataclass
class FrontierCluster:
    """Intermediate representation of a frontier cluster before feature extraction.

    Attributes:
        cluster_id: Unique string identifier.
        cells: List of (row, col) grid coordinates belonging to this cluster.
        centroid_world: (x, z) world-centroid of the cluster.
        normal: (dx, dz) average direction from FREE → UNKNOWN, unit vector.
        scale: Physical area of the cluster in square metres.
    """

    cluster_id: str
    cells: List[Tuple[int, int]]
    centroid_world: Tuple[float, float]
    normal: Tuple[float, float]
    scale: float


# =============================================================================
# FrontierDetector
# =============================================================================


class FrontierDetector:
    """Detects frontier cells, clusters them into FrontierCluster objects.

    This is the internal clustering layer.  For the PerceptionInterface-level
    method that returns List[FrontierFeatures], use perception_pipeline.py.

    Workflow:
      1. Identify frontier cells (FREE cells with UNKNOWN neighbours).
      2. Connected-component clustering (BFS).
      3. Compute per-cluster geometric summaries.
    """

    def __init__(self, config: Optional[FrontierDetectionConfig] = None) -> None:
        self.config = config or FrontierDetectionConfig()

    # -------------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------------

    def detect_frontier_clusters(
        self, occupancy: OccupancyMap, pose: Pose
    ) -> List[FrontierCluster]:
        """Detect frontier cells, cluster them, and return geometric summaries.

        Returns raw candidates before K_max prefiltering.
        """
        cfg = self.config

        # 1.  Find frontier cells
        frontier_mask = self._find_frontier_cells(occupancy)

        # 2.  Filter cells too close to the agent
        agent_row, agent_col = occupancy.world_to_grid(pose.x, pose.z)
        if cfg.min_frontier_distance_cells > 0:
            frontier_mask = self._mask_near_agent(
                frontier_mask, agent_row, agent_col, cfg.min_frontier_distance_cells
            )

        # 3.  Connected-component clustering
        clusters = self._cluster_frontier_cells(
            frontier_mask, occupancy, cfg.connectivity, cfg.min_cluster_cells
        )

        return clusters

    # -------------------------------------------------------------------------
    # Frontier cell detection
    # -------------------------------------------------------------------------

    @staticmethod
    def _find_frontier_cells(occupancy: OccupancyMap) -> np.ndarray:
        """Return a boolean mask of shape (H, W) where True marks a frontier cell.

        A frontier cell is FREE and has ≥1 UNKNOWN neighbour (8-connectivity).
        """
        grid = occupancy.grid
        H, W = grid.shape

        is_free = grid == CellState.FREE.value
        is_unknown = grid == CellState.UNKNOWN.value

        # Convolve UNKNOWN mask with 3×3 → count UNKNOWN neighbours
        pad = np.pad(
            is_unknown.astype(np.int8), ((1, 1), (1, 1)), mode="constant"
        )
        unknown_neighbours = np.zeros((H, W), dtype=np.int8)
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                unknown_neighbours += pad[
                    1 + dr : 1 + dr + H, 1 + dc : 1 + dc + W
                ]

        frontier_mask = is_free & (unknown_neighbours > 0)
        return frontier_mask

    @staticmethod
    def _mask_near_agent(
        mask: np.ndarray,
        agent_row: int,
        agent_col: int,
        radius: int,
    ) -> np.ndarray:
        """Zero out frontier cells within *radius* cells of the agent."""
        H, W = mask.shape
        r_min = max(0, agent_row - radius)
        r_max = min(H, agent_row + radius + 1)
        c_min = max(0, agent_col - radius)
        c_max = min(W, agent_col + radius + 1)

        result = mask.copy()
        result[r_min:r_max, c_min:c_max] = False
        return result

    # -------------------------------------------------------------------------
    # Connected-component clustering (BFS)
    # -------------------------------------------------------------------------

    def _cluster_frontier_cells(
        self,
        frontier_mask: np.ndarray,
        occupancy: OccupancyMap,
        connectivity: int,
        min_cells: int,
    ) -> List[FrontierCluster]:
        """BFS-based connected components on the frontier mask."""
        H, W = frontier_mask.shape
        visited = np.zeros_like(frontier_mask, dtype=bool)
        clusters: List[FrontierCluster] = []
        cluster_idx = 0

        offsets = (
            [(-1, 0), (1, 0), (0, -1), (0, 1)]
            if connectivity == 4
            else [
                (-1, -1), (-1, 0), (-1, 1),
                (0, -1),           (0, 1),
                (1, -1),  (1, 0),  (1, 1),
            ]
        )

        for r0 in range(H):
            for c0 in range(W):
                if not frontier_mask[r0, c0] or visited[r0, c0]:
                    continue

                # BFS
                cells: List[Tuple[int, int]] = []
                queue: Deque[Tuple[int, int]] = deque()
                queue.append((r0, c0))
                visited[r0, c0] = True

                while queue:
                    r, c = queue.popleft()
                    cells.append((r, c))
                    for dr, dc in offsets:
                        nr, nc = r + dr, c + dc
                        if (
                            0 <= nr < H
                            and 0 <= nc < W
                            and frontier_mask[nr, nc]
                            and not visited[nr, nc]
                        ):
                            visited[nr, nc] = True
                            queue.append((nr, nc))

                if len(cells) >= min_cells:
                    cluster_id = f"frontier_{cluster_idx}"
                    centroid, normal, scale = self._compute_cluster_geom(
                        cells, occupancy
                    )
                    clusters.append(
                        FrontierCluster(
                            cluster_id=cluster_id,
                            cells=cells,
                            centroid_world=centroid,
                            normal=normal,
                            scale=scale,
                        )
                    )
                    cluster_idx += 1

        return clusters

    # -------------------------------------------------------------------------
    # Cluster geometry
    # -------------------------------------------------------------------------

    def _compute_cluster_geom(
        self,
        cells: List[Tuple[int, int]],
        occupancy: OccupancyMap,
    ) -> Tuple[Tuple[float, float], Tuple[float, float], float]:
        """Compute (centroid_world, normal, scale) for a frontier cluster.

        centroid_world: mean world (x, z) of all cells.
        normal: average direction from FREE → UNKNOWN (nearest UNKNOWN per cell),
                normalised to unit length in the xz-plane.
        scale: number of cells × cell area (m²).
        """
        res = occupancy.resolution
        cell_area = res * res

        # Centroid in grid coords → world
        rows = np.array([r for r, _ in cells], dtype=np.float64)
        cols = np.array([c for _, c in cells], dtype=np.float64)
        mean_row = float(np.mean(rows))
        mean_col = float(np.mean(cols))
        cx_w, cz_w = occupancy.grid_to_world(mean_row, mean_col)  # type: ignore[arg-type]

        # Normal: average FREE → UNKNOWN direction
        n_dx = 0.0
        n_dz = 0.0
        n_count = 0

        grid = occupancy.grid
        H, W = grid.shape
        offsets_8 = [
            (-1, -1), (-1, 0), (-1, 1),
            (0, -1),           (0, 1),
            (1, -1),  (1, 0),  (1, 1),
        ]

        for r, c in cells:
            for dr, dc in offsets_8:
                nr, nc = r + dr, c + dc
                if 0 <= nr < H and 0 <= nc < W:
                    if grid[nr, nc] == CellState.UNKNOWN.value:
                        # Direction from cell to unknown neighbour (in grid coords)
                        n_dx += float(dc)
                        n_dz += float(dr)
                        n_count += 1

        if n_count > 0:
            n_dx /= n_count
            n_dz /= n_count
            norm = math.sqrt(n_dx * n_dx + n_dz * n_dz)
            if norm > 1e-9:
                n_dx /= norm
                n_dz /= norm
            else:
                n_dx, n_dz = 0.0, 1.0  # default: north
        else:
            n_dx, n_dz = 0.0, 1.0

        scale = len(cells) * cell_area

        return (cx_w, cz_w), (n_dx, n_dz), scale
