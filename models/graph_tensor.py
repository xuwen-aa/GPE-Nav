"""
models/graph_tensor.py — Module 5.1: DecisionGraph → Tensor Conversion
========================================================================

Converts a ``DecisionGraph`` + candidate ``frontier_ids`` into a
``GraphTensor`` suitable for GNN consumption.

All tensor construction is deterministic and pure-PyTorch (no torch_geometric).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from core.types import (
    DecisionGraph,
    DecisionNode,
    FrontierFeatures,
    LowUtilityNode,
)


# =============================================================================
# Configuration & output type
# =============================================================================


@dataclass
class GraphTensorConfig:
    """Dimension contract — must match ``core.types.FeatureDims``.

    Attributes:
        frontier_position_dim: x_k dimensionality (3).
        frontier_normal_dim: n_k dimensionality (2).
        frontier_scale_dim: s_k dimensionality (1).
        frontier_visual_dim: v_k^vis dimensionality (128).
        frontier_semantic_dim: v_k^sem dimensionality (32).
        decision_pano_dim: DecisionNode panorama feature dim (128).
        node_type_dim: One-hot node-type indicator (4).
    """

    frontier_position_dim: int = 3
    frontier_normal_dim: int = 2
    frontier_scale_dim: int = 1
    frontier_visual_dim: int = 128
    frontier_semantic_dim: int = 32
    decision_pano_dim: int = 128
    node_type_dim: int = 4


@dataclass
class GraphTensor:
    """Batched representation of G_t for the GNN.

    Attributes:
        node_features: (N, input_dim) float32 tensor.
        edge_index: (2, E) int64 tensor (undirected edges).
        node_ids: Ordered list of node id strings matching row 0..N-1.
        node_id_to_index: str → row index lookup.
        frontier_indices: (K,) int64 tensor — indices of candidate frontiers.
    """

    node_features: torch.Tensor
    edge_index: torch.Tensor
    node_ids: List[str]
    node_id_to_index: Dict[str, int]
    frontier_indices: torch.Tensor


# =============================================================================
# Helpers
# =============================================================================


def graph_input_dim(config: GraphTensorConfig) -> int:
    """Total input feature dimension for one node.

    = position(3) + normal(2) + scale(1) + visual(128) + semantic(32)
      + pano(128) + node_type(4) = 298.
    """
    return (
        config.frontier_position_dim
        + config.frontier_normal_dim
        + config.frontier_scale_dim
        + config.frontier_visual_dim
        + config.frontier_semantic_dim
        + config.decision_pano_dim
        + config.node_type_dim
    )


def _pad_or_truncate(arr: np.ndarray, target_dim: int) -> np.ndarray:
    """Zero-pad or truncate *arr* to exactly *target_dim* elements."""
    cur = arr.shape[0]
    if cur == target_dim:
        return arr.astype(np.float32)
    if cur < target_dim:
        out = np.zeros(target_dim, dtype=np.float32)
        out[:cur] = arr
        return out
    return arr[:target_dim].astype(np.float32)


_NODE_TYPE = {
    "decision": np.array([1, 0, 0, 0], dtype=np.float32),
    "frontier": np.array([0, 1, 0, 0], dtype=np.float32),
    "low_utility": np.array([0, 0, 1, 0], dtype=np.float32),
}


# =============================================================================
# GraphTensorBuilder
# =============================================================================


class GraphTensorBuilder:
    """Deterministically converts a DecisionGraph → GraphTensor."""

    def __init__(self, config: Optional[GraphTensorConfig] = None) -> None:
        self.config = config or GraphTensorConfig()

    # -----------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------

    def build(
        self,
        graph: DecisionGraph,
        frontier_ids: List[str],
    ) -> GraphTensor:
        """Build a ``GraphTensor`` from *graph* for the given candidates.

        Args:
            graph: The current online decision graph G_t.
            frontier_ids: Candidate frontier ids (active set F_t).

        Returns:
            GraphTensor ready for GNN ingestion.

        Raises:
            KeyError: If any frontier_id is not in graph.frontier_nodes.
        """
        cfg = self.config

        # 1.  Deterministic node ordering
        node_ids = self._ordered_node_ids(graph)

        # 2.  Build node features
        node_id_to_index = {nid: i for i, nid in enumerate(node_ids)}
        features_list: List[np.ndarray] = []

        for nid in node_ids:
            if nid in graph.decision_nodes:
                feat = self._decision_node_feature(
                    graph.decision_nodes[nid], cfg
                )
            elif nid in graph.frontier_nodes:
                feat = self._frontier_node_feature(
                    graph.frontier_nodes[nid], cfg
                )
            elif nid in graph.low_utility_nodes:
                feat = self._low_utility_node_feature(
                    graph.low_utility_nodes[nid], cfg
                )
            else:
                # Should not happen — fallback to zeros
                feat = np.zeros(graph_input_dim(cfg), dtype=np.float32)
            features_list.append(feat)

        node_features = torch.from_numpy(np.stack(features_list, axis=0))

        # 3.  Edge index (undirected, from all edge types)
        edge_index = self._build_edge_index(graph, node_id_to_index)

        # 4.  Frontier indices
        frontier_indices_list: List[int] = []
        for fid in frontier_ids:
            if fid not in graph.frontier_nodes:
                raise KeyError(
                    f"frontier_id '{fid}' not found in graph.frontier_nodes"
                )
            if fid not in node_id_to_index:
                raise KeyError(
                    f"frontier_id '{fid}' not in node_ids list "
                    f"(should not happen)"
                )
            frontier_indices_list.append(node_id_to_index[fid])
        frontier_indices = torch.tensor(frontier_indices_list, dtype=torch.long)

        return GraphTensor(
            node_features=node_features,
            edge_index=edge_index,
            node_ids=node_ids,
            node_id_to_index=node_id_to_index,
            frontier_indices=frontier_indices,
        )

    # -----------------------------------------------------------------
    # Node ordering
    # -----------------------------------------------------------------

    @staticmethod
    def _ordered_node_ids(graph: DecisionGraph) -> List[str]:
        """Deterministic concatenation of decision / frontier / low-utility."""
        ids: List[str] = []
        ids.extend(sorted(graph.decision_nodes.keys()))
        ids.extend(sorted(graph.frontier_nodes.keys()))
        ids.extend(sorted(graph.low_utility_nodes.keys()))
        return ids

    # -----------------------------------------------------------------
    # Per-type feature builders
    # -----------------------------------------------------------------

    def _decision_node_feature(
        self, node: DecisionNode, cfg: GraphTensorConfig
    ) -> np.ndarray:
        pos = np.array([node.pose.x, node.pose.y, node.pose.z],
                       dtype=np.float32)
        normal = np.zeros(cfg.frontier_normal_dim, dtype=np.float32)
        scale = np.array([float(node.num_new_frontiers)], dtype=np.float32)
        visual = np.zeros(cfg.frontier_visual_dim, dtype=np.float32)
        semantic = np.zeros(cfg.frontier_semantic_dim, dtype=np.float32)
        pano = _pad_or_truncate(node.pano_feature, cfg.decision_pano_dim)
        ntype = _NODE_TYPE["decision"]
        return np.concatenate([pos, normal, scale, visual, semantic, pano,
                               ntype])

    def _frontier_node_feature(
        self, f: FrontierFeatures, cfg: GraphTensorConfig
    ) -> np.ndarray:
        pos = _pad_or_truncate(f.position, cfg.frontier_position_dim)
        normal_vec = _pad_or_truncate(f.normal, cfg.frontier_normal_dim)
        scale = np.array([float(f.scale)], dtype=np.float32)
        visual = _pad_or_truncate(f.visual_feature, cfg.frontier_visual_dim)
        semantic = _pad_or_truncate(f.semantic_feature,
                                    cfg.frontier_semantic_dim)
        pano = np.zeros(cfg.decision_pano_dim, dtype=np.float32)
        ntype = _NODE_TYPE["frontier"]
        return np.concatenate([pos, normal_vec, scale, visual, semantic,
                               pano, ntype])

    def _low_utility_node_feature(
        self, node: LowUtilityNode, cfg: GraphTensorConfig
    ) -> np.ndarray:
        pos = _pad_or_truncate(node.position, cfg.frontier_position_dim)
        normal = np.zeros(cfg.frontier_normal_dim, dtype=np.float32)
        scale = np.array([1.0], dtype=np.float32)
        visual = np.zeros(cfg.frontier_visual_dim, dtype=np.float32)
        semantic = np.zeros(cfg.frontier_semantic_dim, dtype=np.float32)
        pano = np.zeros(cfg.decision_pano_dim, dtype=np.float32)
        ntype = _NODE_TYPE["low_utility"]
        return np.concatenate([pos, normal, scale, visual, semantic, pano,
                               ntype])

    # -----------------------------------------------------------------
    # Edge construction
    # -----------------------------------------------------------------

    def _build_edge_index(
        self,
        graph: DecisionGraph,
        node_id_to_index: Dict[str, int],
    ) -> torch.Tensor:
        """Collect undirected edges from all four edge types."""
        edges: List[Tuple[int, int]] = []

        # Trajectory edges
        for e in graph.traj_edges:
            if e.src in node_id_to_index and e.dst in node_id_to_index:
                u, v = node_id_to_index[e.src], node_id_to_index[e.dst]
                edges.append((u, v))
                edges.append((v, u))

        # Spatial edges
        for e in graph.spatial_edges:
            if e.src in node_id_to_index and e.dst in node_id_to_index:
                u, v = node_id_to_index[e.src], node_id_to_index[e.dst]
                edges.append((u, v))
                edges.append((v, u))

        # Affiliation edges (decision_id → frontier_id)
        for e in graph.affiliation_edges:
            if (e.decision_id in node_id_to_index
                    and e.frontier_id in node_id_to_index):
                u = node_id_to_index[e.decision_id]
                v = node_id_to_index[e.frontier_id]
                edges.append((u, v))
                edges.append((v, u))

        # Fail edges (source_decision_id → low_utility_id)
        for e in graph.fail_edges:
            if (e.source_decision_id in node_id_to_index
                    and e.low_utility_id in node_id_to_index):
                u = node_id_to_index[e.source_decision_id]
                v = node_id_to_index[e.low_utility_id]
                edges.append((u, v))
                edges.append((v, u))

        # Deduplicate
        unique = sorted(set(edges))

        if not unique:
            return torch.empty((2, 0), dtype=torch.long)

        edge_index = torch.tensor(unique, dtype=torch.long).T  # (2, E)
        return edge_index
