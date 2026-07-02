"""
graph/decision_graph.py — Module 2: Decision Graph Operations
===============================================================

Provides DecisionGraphManager — the low-level builder for G_t = (V_t, E_t).

Responsibilities:
  - Decision node creation & lifecycle
  - Frontier node matching & update
  - Edge construction (trajectory, spatial, affiliation)
  - Panorama feature placeholder (v1)
  - Distance helpers (pose, frontier)

All methods are deterministic and operate exclusively on core.types.
No oracle information, no planner, no AllenAct imports.
"""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from core.types import (
    AffiliationEdge,
    DecisionGraph,
    DecisionNode,
    FrontierFeatures,
    FrontierStatus,
    Observation,
    Pose,
    SpatialEdge,
    TrajEdge,
)


# =============================================================================
# Configuration
# =============================================================================


@dataclass
class DecisionGraphConfig:
    """Configuration for DecisionGraphManager.

    Attributes:
        spatial_edge_radius: Max x-z distance (metres) for spatial edges
            between decision nodes.
        min_decision_distance: Min x-z distance (metres) between consecutive
            decision nodes.  A new decision node is only created when the
            agent has moved at least this far from the previous one.
        frontier_match_radius: Max x-z distance (metres) for matching an
            incoming frontier to an existing ACTIVE frontier node.
        pano_feature_dim: Dimension of the panorama feature vector.
            Must equal FeatureDims.decision_pano_dim (128).
    """

    spatial_edge_radius: float = 1.5
    min_decision_distance: float = 0.25
    frontier_match_radius: float = 0.5
    pano_feature_dim: int = 128


# =============================================================================
# DecisionGraphManager
# =============================================================================


class DecisionGraphManager:
    """Low-level graph operations for the Online Decision Graph.

    Provides deterministic helpers for node / edge creation and matching.
    GraphUpdater (graph_update.py) orchestrates them into a full update step.
    """

    def __init__(self, config: Optional[DecisionGraphConfig] = None) -> None:
        self.config = config or DecisionGraphConfig()

    # ---------------------------------------------------------------------
    # ID generators
    # ---------------------------------------------------------------------

    @staticmethod
    def make_decision_node_id(step_index: int) -> str:
        """Generate a deterministic decision node id from the step index."""
        return f"decision_{step_index:06d}"

    @staticmethod
    def make_frontier_id(step_index: int, local_index: int) -> str:
        """Generate a deterministic frontier id from step and local index."""
        return f"frontier_{step_index:06d}_{local_index:03d}"

    # ---------------------------------------------------------------------
    # Distance helpers
    # ---------------------------------------------------------------------

    @staticmethod
    def pose_distance(a: Pose, b: Pose) -> float:
        """Euclidean distance in the x-z plane (metres)."""
        return math.hypot(a.x - b.x, a.z - b.z)

    @staticmethod
    def frontier_distance(a: FrontierFeatures, b: FrontierFeatures) -> float:
        """Euclidean distance between two frontier positions in the x-z plane."""
        return math.hypot(
            float(a.position[0]) - float(b.position[0]),
            float(a.position[2]) - float(b.position[2]),
        )

    # ---------------------------------------------------------------------
    # Panorama feature (v1 placeholder)
    # ---------------------------------------------------------------------

    def make_pano_feature(self, obs: Observation) -> np.ndarray:
        """Return a zero panorama feature vector (v1 placeholder).

        Dimension is ``config.pano_feature_dim`` (must equal 128 per contract).
        """
        return np.zeros(self.config.pano_feature_dim, dtype=np.float32)

    # ---------------------------------------------------------------------
    # Decision node lifecycle
    # ---------------------------------------------------------------------

    def should_add_decision_node(
        self, graph: DecisionGraph, pose: Pose
    ) -> bool:
        """Return True if a new decision node should be created at *pose*.

        Rule:
          - Always True when the graph has no decision nodes.
          - True when the x-z distance from the last decision node ≥
            ``min_decision_distance``.
          - False otherwise.
        """
        if not graph.decision_nodes:
            return True

        last_id = graph.metadata.get("last_decision_node_id")
        if last_id is None or last_id not in graph.decision_nodes:
            return True

        last_node = graph.decision_nodes[last_id]
        dist = self.pose_distance(pose, last_node.pose)
        return dist >= self.config.min_decision_distance

    def add_decision_node(
        self,
        graph: DecisionGraph,
        obs: Observation,
        pose: Pose,
        step_index: int,
    ) -> str:
        """Create and insert a DecisionNode; return its node_id.

        Side effects on *graph*:
          - Insert the new ``DecisionNode`` into ``graph.decision_nodes``.
          - Append a ``TrajEdge`` from the previous decision node (if any).
          - Set ``graph.metadata["last_decision_node_id"]``.
          - Set ``graph.metadata["graph_update_step"]``.

        If a node with the same id already exists this is a no-op (idempotent).
        """
        cfg = self.config
        node_id = self.make_decision_node_id(step_index)

        # Idempotent: do not duplicate
        if node_id in graph.decision_nodes:
            graph.metadata["last_decision_node_id"] = node_id
            graph.metadata["graph_update_step"] = step_index
            return node_id

        # Build the node
        pano = self.make_pano_feature(obs)
        node = DecisionNode(
            node_id=node_id,
            pose=deepcopy(pose),
            pano_feature=pano,
            num_new_frontiers=0,          # filled later by GraphUpdater
            step_index=step_index,
        )
        graph.decision_nodes[node_id] = node

        # Trajectory edge from previous decision node (if any)
        prev_id = graph.metadata.get("last_decision_node_id")
        if prev_id is not None and prev_id in graph.decision_nodes:
            prev_node = graph.decision_nodes[prev_id]
            weight = self.pose_distance(pose, prev_node.pose)
            # Avoid duplicate traj edges
            already = any(
                e.src == prev_id and e.dst == node_id
                for e in graph.traj_edges
            )
            if not already:
                graph.traj_edges.append(
                    TrajEdge(src=prev_id, dst=node_id, weight=float(weight))
                )

        # Update metadata
        graph.metadata["last_decision_node_id"] = node_id
        graph.metadata["graph_update_step"] = step_index

        return node_id

    # ---------------------------------------------------------------------
    # Frontier node maintenance
    # ---------------------------------------------------------------------

    def update_frontier_nodes(
        self,
        graph: DecisionGraph,
        frontiers: List[FrontierFeatures],
        step_index: int,
        decision_node_id: str,
    ) -> List[str]:
        """Insert / match incoming frontiers; return current active frontier ids.

        Matching rule:
          An incoming frontier is matched to an existing ACTIVE frontier node
          if their x-z distance < ``frontier_match_radius``.  Matched
          frontiers reuse the existing id and update their feature fields
          in-place.  Unmatched frontiers receive a new id.

        Side effects:
          - Frontiers that were ACTIVE but are NOT in the current set are
            marked ``FrontierStatus.EXPLORED``.
          - ``discovered_by`` is set to *decision_node_id* for every current
            frontier.
          - Current frontiers are written into ``graph.frontier_nodes``.
          - ``graph.metadata["_new_frontier_count"]`` is set to the number of
            newly-created (unmatched) frontiers (consumed by GraphUpdater).
        """
        cfg = self.config
        # Snapshot of currently-ACTIVE frontier ids from the graph
        prev_active_ids: Set[str] = {
            fid
            for fid, f in graph.frontier_nodes.items()
            if f.status == FrontierStatus.ACTIVE
        }

        current_ids: List[str] = []
        new_count = 0
        matched_existing_ids: Set[str] = set()

        for local_idx, f_in in enumerate(frontiers):
            assigned_id: Optional[str] = None

            # Ensure incoming frontier has a temp id for matching
            if not f_in.frontier_id:
                f_in.frontier_id = self.make_frontier_id(step_index, local_idx)

            # Try to match against existing ACTIVE frontiers
            best_match: Optional[str] = None
            best_dist = float("inf")
            for fid, f_existing in graph.frontier_nodes.items():
                if f_existing.status != FrontierStatus.ACTIVE:
                    continue
                if fid in matched_existing_ids:
                    continue
                d = self.frontier_distance(f_in, f_existing)
                if d < cfg.frontier_match_radius and d < best_dist:
                    best_dist = d
                    best_match = fid

            if best_match is not None:
                # Reuse existing frontier id; update its fields
                assigned_id = best_match
                matched_existing_ids.add(best_match)
                existing = graph.frontier_nodes[best_match]
                existing.position = f_in.position.copy()
                existing.normal = f_in.normal.copy()
                existing.scale = f_in.scale
                existing.visual_feature = f_in.visual_feature.copy()
                existing.semantic_feature = f_in.semantic_feature.copy()
                existing.status = FrontierStatus.ACTIVE
                existing.discovered_by = decision_node_id
            else:
                # New frontier — keep existing id if available and not
                # already in the graph; otherwise generate a fresh one.
                if (
                    f_in.frontier_id
                    and f_in.frontier_id not in graph.frontier_nodes
                ):
                    assigned_id = f_in.frontier_id
                else:
                    assigned_id = self.make_frontier_id(
                        step_index, local_idx
                    )
                new_count += 1
                f_in.frontier_id = assigned_id
                f_in.status = FrontierStatus.ACTIVE
                f_in.discovered_by = decision_node_id
                graph.frontier_nodes[assigned_id] = deepcopy(f_in)

            current_ids.append(assigned_id)

        # Mark old ACTIVE frontiers not in current set as EXPLORED
        current_set = set(current_ids)
        for fid in prev_active_ids - current_set:
            if fid in graph.frontier_nodes:
                graph.frontier_nodes[fid].status = FrontierStatus.EXPLORED

        # Store new frontier count for GraphUpdater
        graph.metadata["_new_frontier_count"] = new_count

        return current_ids

    # ---------------------------------------------------------------------
    # Edge construction
    # ---------------------------------------------------------------------

    def add_affiliation_edges(
        self,
        graph: DecisionGraph,
        decision_node_id: str,
        frontier_ids: List[str],
    ) -> None:
        """Add ``AffiliationEdge`` from *decision_node_id* to each frontier.

        Existing edges are not duplicated.
        ``relative_pose`` is set to (0.0, 0.0, 0.0) in v1.
        """
        # Build a lookup of existing affiliation edges for this decision node
        existing_pairs: Set[Tuple[str, str]] = {
            (e.decision_id, e.frontier_id) for e in graph.affiliation_edges
        }

        for fid in frontier_ids:
            pair = (decision_node_id, fid)
            if pair not in existing_pairs:
                graph.affiliation_edges.append(
                    AffiliationEdge(
                        decision_id=decision_node_id,
                        frontier_id=fid,
                        relative_pose=(0.0, 0.0, 0.0),
                    )
                )
                existing_pairs.add(pair)

    def add_spatial_edges(self, graph: DecisionGraph) -> None:
        """Add ``SpatialEdge`` between spatially-near decision nodes.

        Two decision nodes receive a spatial edge if their x-z distance ≤
        ``spatial_edge_radius``.  Pre-existing edges (in either direction)
        are not duplicated.
        """
        cfg = self.config
        node_ids = list(graph.decision_nodes.keys())
        radius = cfg.spatial_edge_radius

        # Track existing spatial pairs to avoid duplicates
        existing_pairs: Set[Tuple[str, str]] = {
            (e.src, e.dst) for e in graph.spatial_edges
        }
        existing_pairs.update((e.dst, e.src) for e in graph.spatial_edges)

        for i in range(len(node_ids)):
            for j in range(i + 1, len(node_ids)):
                a_id, b_id = node_ids[i], node_ids[j]
                if (a_id, b_id) in existing_pairs:
                    continue

                node_a = graph.decision_nodes[a_id]
                node_b = graph.decision_nodes[b_id]
                dist = self.pose_distance(node_a.pose, node_b.pose)

                if dist <= radius:
                    graph.spatial_edges.append(
                        SpatialEdge(src=a_id, dst=b_id, distance=float(dist))
                    )
                    existing_pairs.add((a_id, b_id))
                    existing_pairs.add((b_id, a_id))
