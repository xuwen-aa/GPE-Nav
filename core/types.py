"""
GPE-Nav Core Data Structures (Module-Agnostic Contract)
========================================================

These types are the CONTRACT between all modules:

    perception/  ->  graph/  ->  planner/  ->  labeling/ (Module 4)
                                            \\->  inference/ (Module 7)
                                            \\->  models/ (Module 5)

Design rules baked into this file:

1. Anything stored in `DecisionGraph`, `FrontierFeatures`, `DecisionNode`,
   etc. must be computable from ONLINE observations only (RGB-D, pose,
   segmentation, and the agent's own history). No field here may hold
   oracle information (target position, shortest-path distances, full
   navmesh, etc.).

2. `DecisionState` is the snapshot used by Module 4's counterfactual
   rollout. It must contain everything needed to fully restore the
   agent's internal bookkeeping via `DecisionGraph.clone()` and
   `OccupancyMap.clone()`. AI2-THOR's simulator state is restored
   separately via `EnvInterface.teleport()` / `StateManagerInterface.restore()`.

3. `RolloutResult`, `FrontierUtility`, and `TrainingSample` contain
   supervision or bookkeeping fields. They must never be passed into
   `ModelInterface.forward()` except for the allowed model inputs:
   (DecisionGraph, frontier_ids, target_category).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


# =============================================================================
# 0. Feature dimension contract
# =============================================================================

@dataclass(frozen=True)
class FeatureDims:
    """Fixed feature dimensions used by perception, graph encoding, and model.

    If a raw encoder outputs a different dimension, it should be projected to
    these dimensions before entering the DecisionGraph / GPE-Nav model.
    """

    frontier_position_dim: int = 3
    frontier_normal_dim: int = 2
    frontier_scale_dim: int = 1
    frontier_visual_dim: int = 128
    frontier_semantic_dim: int = 32
    decision_pano_dim: int = 128


DEFAULT_FEATURE_DIMS = FeatureDims()


# =============================================================================
# 1. Pose & raw observation
# =============================================================================

@dataclass
class Pose:
    """SE(2) + camera horizon pose, matching the verified AI2-THOR
    TeleportFull argument style used by ai2thor==2.7.2."""

    x: float
    y: float
    z: float
    rotation_y: float       # yaw, degrees in [0, 360)
    horizon: float          # camera pitch, degrees
    standing: bool = True

    def to_thor_teleport_kwargs(self) -> dict:
        """Kwargs for controller.step(action='TeleportFull', **kwargs).

        The verified format for ai2thor==2.7.2 is x/y/z + rotation + horizon,
        not the dict-style position/rotation format.
        """
        return dict(
            x=float(self.x),
            y=float(self.y),
            z=float(self.z),
            rotation=float(self.rotation_y),
            horizon=float(self.horizon),
            standing=bool(self.standing),
        )


@dataclass
class Observation:
    """Raw sensor observation at time t. Produced by EnvInterface,
    consumed by PerceptionInterface."""

    rgb: np.ndarray                            # (H, W, 3) uint8
    depth: np.ndarray                          # (H, W) float32, meters
    segmentation: Optional[np.ndarray] = None   # usually (H, W, 3) uint8
    pose: Optional[Pose] = None
    step_index: int = 0
    # Raw AI2-THOR metadata (objects, visibility flags, etc.). Used for
    # I_goal checks and episode bookkeeping -- NOT a model input field.
    raw_metadata: Optional[dict] = None


# =============================================================================
# 2. Occupancy / explored mask  (M_t)
# =============================================================================

class CellState(Enum):
    UNKNOWN = 0
    FREE = 1
    OCCUPIED = 2


@dataclass
class OccupancyMap:
    """Lightweight 2D occupancy / explored mask, used for frontier
    detection and local planning. NOT a dense semantic map."""

    grid: np.ndarray              # (H, W) int8 array of CellState values
    resolution: float             # meters per cell
    origin: Tuple[float, float]   # world (x, z) corresponding to grid[0, 0]
    scene_id: str = ""
    padding: float = 1.0
    fixed_size: bool = True

    def world_to_grid(self, x: float, z: float) -> Tuple[int, int]:
        col = int((x - self.origin[0]) / self.resolution)
        row = int((z - self.origin[1]) / self.resolution)
        return row, col

    def grid_to_world(self, row: int, col: int) -> Tuple[float, float]:
        x = self.origin[0] + col * self.resolution
        z = self.origin[1] + row * self.resolution
        return x, z

    def in_bounds(self, row: int, col: int) -> bool:
        return 0 <= row < self.grid.shape[0] and 0 <= col < self.grid.shape[1]

    def known_cell_count(self) -> int:
        r"""Used to compute Delta_A(f_k) = |M_after \ M_before|."""
        return int(np.count_nonzero(self.grid != CellState.UNKNOWN.value))

    def clone(self) -> "OccupancyMap":
        return OccupancyMap(
            grid=self.grid.copy(),
            resolution=float(self.resolution),
            origin=tuple(self.origin),
            scene_id=self.scene_id,
            padding=float(self.padding),
            fixed_size=bool(self.fixed_size),
        )


# =============================================================================
# 3. Frontier representation (f_k)
# =============================================================================

class FrontierStatus(Enum):
    ACTIVE = "active"      # still a valid candidate in F_t
    EXPLORED = "explored"  # agent has passed beyond it


@dataclass
class FrontierFeatures:
    """A single candidate frontier f_k. Field names follow the
    methodology doc: x_k, n_k, s_k, v_k^vis, v_k^sem."""

    frontier_id: str
    position: np.ndarray         # (3,) world xyz, cluster centroid (x_k)
    normal: np.ndarray           # (2,) direction toward unknown, xz-plane (n_k)
    scale: float                 # cluster size / physical area (s_k)
    visual_feature: np.ndarray   # (d_v,) CNN(crop) (v_k^vis)
    semantic_feature: np.ndarray # (d_s,) class histogram (v_k^sem)
    status: FrontierStatus = FrontierStatus.ACTIVE
    discovered_by: Optional[str] = None  # decision node id (affiliation edge)

    def is_active(self) -> bool:
        return self.status == FrontierStatus.ACTIVE


# =============================================================================
# 4. Online Decision Graph  (G_t)
# =============================================================================

@dataclass
class DecisionNode:
    """v_i^dec -- a key location where the agent makes a high-level choice."""

    node_id: str
    pose: Pose
    pano_feature: np.ndarray   # multi-view CNN-pooled panorama encoding
    num_new_frontiers: int     # N_i^new_frontiers
    step_index: int


@dataclass
class LowUtilityNode:
    """v_f -- a historical decision node marked low-utility (Module 3)."""

    node_id: str
    position: np.ndarray
    source_decision_id: str   # the decision node whose choice led here
    marked_step: int


@dataclass
class TrajEdge:
    """E^traj -- consecutive decision nodes, weight = actual traveled dist."""

    src: str
    dst: str
    weight: float


@dataclass
class SpatialEdge:
    """E^spatial -- spatially-near, free-path-connected node pairs."""

    src: str
    dst: str
    distance: float


@dataclass
class AffiliationEdge:
    """E^aff -- frontier discovered from a given decision node."""

    decision_id: str
    frontier_id: str
    relative_pose: Tuple[float, float, float]  # (dx, dz, dtheta)


@dataclass
class FailEdge:
    """E^fail -- a decision that led to a low-utility region."""

    source_decision_id: str
    low_utility_id: str
    weight: float


@dataclass
class DecisionGraph:
    """G_t = (V_t, E_t).

    V_t = V^dec u V^frontier u V^low
    E_t = E^traj u E^spatial u E^aff u E^fail
    """

    decision_nodes: Dict[str, DecisionNode] = field(default_factory=dict)
    frontier_nodes: Dict[str, FrontierFeatures] = field(default_factory=dict)
    low_utility_nodes: Dict[str, LowUtilityNode] = field(default_factory=dict)

    traj_edges: List[TrajEdge] = field(default_factory=list)
    spatial_edges: List[SpatialEdge] = field(default_factory=list)
    affiliation_edges: List[AffiliationEdge] = field(default_factory=list)
    fail_edges: List[FailEdge] = field(default_factory=list)

    # Trace/debug metadata only. Do not use as model supervision unless the
    # specific field is explicitly documented as online-observable.
    metadata: Dict[str, Any] = field(default_factory=dict)

    def active_frontiers(self) -> List[FrontierFeatures]:
        """F_t -- the current candidate set for ranking."""
        return [
            f for f in self.frontier_nodes.values()
            if f.status == FrontierStatus.ACTIVE
        ]

    def clone(self) -> "DecisionGraph":
        """Deep copy, used by StateManagerInterface.snapshot()/branch()."""
        return copy.deepcopy(self)


# =============================================================================
# 5. Decision state snapshot (s_t) -- input to Module 4 rollouts
# =============================================================================

@dataclass
class DecisionState:
    """s_t = (G_t, F_t, c, p_t, M_t) plus bookkeeping needed to fully
    restore GPE-Nav's internal state.

    The simulator state is restored separately via EnvInterface.teleport().
    """

    graph: DecisionGraph
    occupancy: OccupancyMap
    frontier_set: List[FrontierFeatures]   # F_t, active candidates only
    target_category: str
    pose: Pose
    step_index: int
    visited_decision_ids: List[str] = field(default_factory=list)

    scene_name: str = ""
    episode_id: str = ""
    decision_id: int = -1

    def clone(self) -> "DecisionState":
        return DecisionState(
            graph=self.graph.clone(),
            occupancy=self.occupancy.clone(),
            frontier_set=copy.deepcopy(self.frontier_set),
            target_category=self.target_category,
            pose=copy.deepcopy(self.pose),
            step_index=int(self.step_index),
            visited_decision_ids=list(self.visited_decision_ids),
            scene_name=self.scene_name,
            episode_id=self.episode_id,
            decision_id=int(self.decision_id),
        )

    def active_frontiers(self) -> List[FrontierFeatures]:
        return [f for f in self.frontier_set if f.status == FrontierStatus.ACTIVE]

    def is_valid_for_ranking(self) -> bool:
        """K = |F_t| >= 2 required for listwise training."""
        return len(self.active_frontiers()) >= 2


# =============================================================================
# 6. Planner output shared by Module 4 and Module 7
# =============================================================================

@dataclass
class PlannerResult:
    """Unified local-planner output.

    The same type must be used by labeling rollouts and online inference.
    """

    frontier_id: str
    actions: List[str]
    reached: bool
    cost: int
    failure_reason: str = ""


# =============================================================================
# 7. Module 4 outputs: rollout results, utility, training samples
# =============================================================================

@dataclass
class RolloutResult:
    """R_{t,k} -- outcome of Rollout(s_t, f_k). SUPERVISION ONLY."""

    frontier_id: str
    reached: bool          # did the agent reach f_k within H_nav?
    i_goal: bool           # I_goal(f_k)
    delta_area: int        # Delta_A(f_k), in occupancy cells
    delta_frontiers: int   # Delta_F(f_k), newly revealed frontier count
    cost: int              # C(f_k), number of low-level actions used
    i_low: bool            # I_low(f_k)


@dataclass
class FrontierUtility:
    """U(f_k) plus a debug breakdown of its normalized components."""

    frontier_id: str
    utility: float
    components: Dict[str, float]  # e.g. {"i_goal":.., "delta_A_norm":.., ...}


@dataclass
class TrainingSample:
    """(G_t, F_t, c, pi*, q) -- the unit stored by dataset_builder.py.

    Model input at training time is ONLY (graph, frontier_ids,
    target_category). ranking / soft_label / utilities / low_utility_flags
    are supervision targets, never fed to ModelInterface.forward().
    """

    graph: DecisionGraph
    frontier_ids: List[str]
    target_category: str

    ranking: List[str]             # pi*, frontier ids sorted descending by U
    soft_label: Dict[str, float]    # q_k
    utilities: Dict[str, float]     # U(f_k)
    low_utility_flags: Dict[str, bool]

    scene_name: str = ""
    episode_id: str = ""
    decision_id: int = -1
    step_index: int = -1

    config_hash: str = ""
    code_version: str = ""
