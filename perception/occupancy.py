"""
perception/occupancy.py — Module 1.1: Occupancy Map
=====================================================

Lightweight 2D occupancy / explored mask (M_t).

Responsibilities:
  - initialize_occupancy_map  →  OccupancyMap
  - update_occupancy          →  OccupancyMap (mutated in-place, returned for chaining)

Design constraints:
  - No dense semantic map for decision representation.
  - No target category / position / oracle shortest path usage.
  - No AllenAct imports.
  - numpy + stdlib only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from core.types import CellState, Observation, OccupancyMap, Pose


# =============================================================================
# Configuration
# =============================================================================


@dataclass
class OccupancyConfig:
    """Configuration for OccupancyUpdater.

    Attributes:
        grid_width: Number of cells along the x-axis.
        grid_height: Number of cells along the z-axis.
        resolution: Metres per cell.
        padding: Extra margin beyond scene bounds (metres).
        default_origin: World (x, z) corresponding to grid[0, 0].
        fov_horizontal: Camera horizontal field of view in degrees.
        depth_sample_stride: Stride for sparse depth sampling (every Nth pixel).
        agent_clear_radius_cells: Radius (in cells) around agent to mark FREE.
        max_depth: Maximum depth reading to trust (metres). Readings beyond
            this are treated as noise and discarded.
    """

    grid_width: int = 1000
    grid_height: int = 1000
    resolution: float = 0.25
    padding: float = 1.0
    default_origin: Tuple[float, float] = (-10.0, -10.0)

    # Camera intrinsics
    fov_horizontal: float = 90.0
    image_width: int = 300
    image_height: int = 300

    # Sampling
    depth_sample_stride: int = 8
    agent_clear_radius_cells: int = 2
    max_depth: float = 10.0


# =============================================================================
# OccupancyUpdater
# =============================================================================


class OccupancyUpdater:
    """Implements PerceptionInterface.{initialize_occupancy_map, update_occupancy}.

    Uses a simplified occupancy model for v1:
      - Agent cell neighbourhood → FREE
      - Sparse depth back-projection → FREE (along rays) / OCCUPIED (endpoints)
      - Everything else → UNKNOWN
    """

    def __init__(self, config: Optional[OccupancyConfig] = None) -> None:
        self.config = config or OccupancyConfig()

    # -------------------------------------------------------------------------
    # Public API (PerceptionInterface)
    # -------------------------------------------------------------------------

    def initialize_occupancy_map(
        self,
        scene_name: str,
        resolution: float,
        padding: float,
    ) -> OccupancyMap:
        """Create a scene-level fixed-size occupancy grid.

        All cells are initialised to UNKNOWN.  The grid extent is taken from
        OccupancyConfig; in a production version it would be computed from
        scene bounds or reachable positions.
        """
        cfg = self.config
        grid = np.full(
            (cfg.grid_height, cfg.grid_width),
            CellState.UNKNOWN.value,
            dtype=np.int8,
        )
        return OccupancyMap(
            grid=grid,
            resolution=float(resolution),
            origin=tuple(cfg.default_origin),
            scene_id=scene_name,
            padding=float(padding),
            fixed_size=True,
        )

    def update_occupancy(
        self, occupancy: OccupancyMap, obs: Observation
    ) -> OccupancyMap:
        """Back-project depth into the occupancy / explored mask.

        The occupancy map is mutated in-place and also returned for chaining.
        """
        if obs.pose is None:
            return occupancy

        cfg = self.config
        pose = obs.pose

        # 1.  Mark agent neighbourhood as FREE
        self._mark_agent_free(occupancy, pose, cfg.agent_clear_radius_cells)

        # 2.  Sparse depth back-projection
        if obs.depth is not None and obs.depth.size > 0:
            self._project_depth(occupancy, obs, pose, cfg)

        return occupancy

    # -------------------------------------------------------------------------
    # Internal helpers
    # -------------------------------------------------------------------------

    @staticmethod
    def _mark_agent_free(
        occupancy: OccupancyMap,
        pose: Pose,
        radius_cells: int,
    ) -> None:
        """Mark cells in a small square around the agent as FREE."""
        row, col = occupancy.world_to_grid(pose.x, pose.z)
        r_min = row - radius_cells
        r_max = row + radius_cells + 1
        c_min = col - radius_cells
        c_max = col + radius_cells + 1

        # Clamp to grid bounds
        H, W = occupancy.grid.shape
        r_min = max(0, r_min)
        r_max = min(H, r_max)
        c_min = max(0, c_min)
        c_max = min(W, c_max)

        if r_min < r_max and c_min < c_max:
            region = occupancy.grid[r_min:r_max, c_min:c_max]
            region[region == CellState.UNKNOWN.value] = CellState.FREE.value

    def _project_depth(
        self,
        occupancy: OccupancyMap,
        obs: Observation,
        pose: Pose,
        cfg: OccupancyConfig,
    ) -> None:
        """Sample depth image sparsely, back-project to world coords,
        and mark FREE / OCCUPIED cells via 2-D grid ray casting."""
        depth = obs.depth
        H, W = depth.shape
        stride = max(1, cfg.depth_sample_stride)

        fx, fy, cx, cy = self._camera_intrinsics(cfg)

        yaw_rad = math.radians(pose.rotation_y)
        pitch_rad = math.radians(pose.horizon)

        for v in range(0, H, stride):
            for u in range(0, W, stride):
                d = float(depth[v, u])
                if d <= 0.0 or d > cfg.max_depth or not np.isfinite(d):
                    continue

                # Back-project pixel → world
                x_w, _, z_w = self._pixel_to_world(
                    u, v, d,
                    fx, fy, cx, cy,
                    pose.x, pose.y, pose.z,
                    yaw_rad, pitch_rad,
                )

                # Convert to grid and ray-cast
                src_row, src_col = occupancy.world_to_grid(pose.x, pose.z)
                dst_row, dst_col = occupancy.world_to_grid(x_w, z_w)

                cells = self._grid_ray_cast(
                    src_row, src_col, dst_row, dst_col, occupancy.grid.shape
                )
                for r, c in cells[:-1]:
                    if occupancy.grid[r, c] == CellState.UNKNOWN.value:
                        occupancy.grid[r, c] = CellState.FREE.value
                if cells:
                    r_last, c_last = cells[-1]
                    if occupancy.grid[r_last, c_last] != CellState.FREE.value:
                        occupancy.grid[r_last, c_last] = CellState.OCCUPIED.value

    # -------------------------------------------------------------------------
    # Camera math helpers
    # -------------------------------------------------------------------------

    @staticmethod
    def _camera_intrinsics(
        cfg: OccupancyConfig,
    ) -> Tuple[float, float, float, float]:
        """Return (fx, fy, cx, cy) for the pinhole camera model."""
        W = cfg.image_width
        H = cfg.image_height
        fov_h = math.radians(cfg.fov_horizontal)
        # Assume square pixels and vertical FOV computed from aspect ratio.
        fx = (W / 2.0) / math.tan(fov_h / 2.0)
        fy = fx  # square pixels
        cx = W / 2.0
        cy = H / 2.0
        return fx, fy, cx, cy

    @staticmethod
    def _pixel_to_world(
        u: float,
        v: float,
        d: float,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
        cam_x: float,
        cam_y: float,
        cam_z: float,
        yaw_rad: float,
        pitch_rad: float,
    ) -> Tuple[float, float, float]:
        """Back-project a single depth pixel to world coordinates.

        Camera space: +z is forward, +x is right, +y is up.
        """
        # Normalised image plane coords
        x_n = (u - cx) / fx
        y_n = (v - cy) / fy

        # Camera-space direction (looking along +z)
        x_c = x_n * d       # right
        y_c = -y_n * d      # up  (image v is down)
        z_c = d              # forward

        # Pitch rotation around x-axis
        cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
        y_p = y_c * cp - z_c * sp
        z_p = y_c * sp + z_c * cp

        # Yaw rotation around y-axis
        cyaw, syaw = math.cos(yaw_rad), math.sin(yaw_rad)
        x_w = x_c * cyaw + z_p * syaw + cam_x
        z_w = -x_c * syaw + z_p * cyaw + cam_z
        y_w = y_p + cam_y

        return x_w, y_w, z_w

    @staticmethod
    def _grid_ray_cast(
        r0: int,
        c0: int,
        r1: int,
        c1: int,
        shape: Tuple[int, int],
    ) -> List[Tuple[int, int]]:
        """Grid traversal from (r0, c0) → (r1, c1) via dense linear sampling.

        Uses ``np.linspace`` to sample many points along the ray, rounds to
        integer cell indices, and removes consecutive duplicates.  Simpler and
        more stable than Bresenham for the sparse depth-sampling use case.
        """
        H, W = shape
        dist = math.hypot(r1 - r0, c1 - c0)
        # Sample densely enough that no cell is skipped (≈ 3× the longest axis)
        n_samples = max(2, int(3.0 * max(abs(r1 - r0), abs(c1 - c0), dist)) + 1)

        r_vals = np.linspace(r0, r1, n_samples)
        c_vals = np.linspace(c0, c1, n_samples)

        cells: List[Tuple[int, int]] = []
        seen: set = set()

        for r_f, c_f in zip(r_vals, c_vals):
            ri = int(round(r_f))
            ci = int(round(c_f))
            if 0 <= ri < H and 0 <= ci < W:
                key = (ri, ci)
                if key not in seen:
                    seen.add(key)
                    cells.append(key)

        return cells
