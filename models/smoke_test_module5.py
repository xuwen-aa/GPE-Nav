"""
Smoke test for Module 5: Goal-Conditioned Frontier Ranking Model
=================================================================

Tests the full model pipeline with synthetic data — no AI2-THOR required.

Validates:
  1. GraphTensorBuilder — correct shapes for a mixed graph.
  2. HashGoalEncoder — deterministic embedding.
  3. SimpleGraphEncoder — forward pass produces correct shape.
  4. GoalConditionedFrontierRanker — forward returns (K,) scores.
  5. listmle_loss — scalar output.
  6. soft_label_cross_entropy — scalar output.
  7. pairwise_hinge_loss — scalar output.
  8. Empty frontier_ids → (0,) scores, zero losses.

Run:
    python models/smoke_test_module5.py
    python -m models.smoke_test_module5
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import torch

from core.types import (  # noqa: E402
    AffiliationEdge,
    DecisionGraph,
    DecisionNode,
    FailEdge,
    FrontierFeatures,
    FrontierStatus,
    LowUtilityNode,
    Pose,
    SpatialEdge,
    TrajEdge,
)
from models.graph_tensor import (  # noqa: E402
    GraphTensor,
    GraphTensorBuilder,
    graph_input_dim,
)
from models.goal_encoder import HashGoalEncoder  # noqa: E402
from models.gnn_encoder import SimpleGraphEncoder  # noqa: E402
from models.frontier_ranker import (  # noqa: E402
    GoalConditionedFrontierRanker,
)
from models.ranking_losses import (  # noqa: E402
    listmle_loss,
    pairwise_hinge_loss,
    soft_label_cross_entropy,
)


# ===========================================================================
# Helpers
# ===========================================================================


def make_test_graph() -> DecisionGraph:
    """Build a DecisionGraph with 2 decision nodes, 3 frontiers, 1 low-utility
    node, and one of each edge type."""
    graph = DecisionGraph()

    # -- Decision nodes --
    d0 = DecisionNode(
        node_id="d0",
        pose=Pose(x=0.0, y=0.9, z=0.0, rotation_y=0.0, horizon=0.0),
        pano_feature=np.zeros(128, dtype=np.float32),
        num_new_frontiers=3,
        step_index=0,
    )
    d1 = DecisionNode(
        node_id="d1",
        pose=Pose(x=1.0, y=0.9, z=0.0, rotation_y=30.0, horizon=0.0),
        pano_feature=np.ones(128, dtype=np.float32) * 0.5,
        num_new_frontiers=1,
        step_index=5,
    )
    graph.decision_nodes["d0"] = d0
    graph.decision_nodes["d1"] = d1

    # -- Frontier nodes --
    f0 = FrontierFeatures(
        frontier_id="f0",
        position=np.array([1.0, 0.9, 0.0], dtype=np.float32),
        normal=np.array([1.0, 0.0], dtype=np.float32),
        scale=3.0,
        visual_feature=np.zeros(128, dtype=np.float32),
        semantic_feature=np.zeros(32, dtype=np.float32),
        status=FrontierStatus.ACTIVE,
    )
    f1 = FrontierFeatures(
        frontier_id="f1",
        position=np.array([0.0, 0.9, 2.0], dtype=np.float32),
        normal=np.array([0.0, 1.0], dtype=np.float32),
        scale=1.5,
        visual_feature=np.ones(128, dtype=np.float32) * 0.2,
        semantic_feature=np.ones(32, dtype=np.float32) * 0.1,
        status=FrontierStatus.ACTIVE,
    )
    f2 = FrontierFeatures(
        frontier_id="f2",
        position=np.array([-1.0, 0.9, 1.0], dtype=np.float32),
        normal=np.array([-1.0, 0.0], dtype=np.float32),
        scale=2.0,
        visual_feature=np.ones(128, dtype=np.float32) * 0.5,
        semantic_feature=np.ones(32, dtype=np.float32) * 0.3,
        status=FrontierStatus.EXPLORED,
    )
    graph.frontier_nodes["f0"] = f0
    graph.frontier_nodes["f1"] = f1
    graph.frontier_nodes["f2"] = f2

    # -- Low-utility node --
    lu = LowUtilityNode(
        node_id="low_d0_000010",
        position=np.array([0.5, 0.9, 0.5], dtype=np.float32),
        source_decision_id="d0",
        marked_step=10,
    )
    graph.low_utility_nodes["low_d0_000010"] = lu

    # -- Edges --
    # Traj edge: d0 → d1
    graph.traj_edges.append(
        TrajEdge(src="d0", dst="d1", weight=1.0)
    )
    # Spatial edge: d0 ↔ d1
    graph.spatial_edges.append(
        SpatialEdge(src="d0", dst="d1", distance=1.0)
    )
    # Affiliation edges: d0 → f0, d0 → f1
    graph.affiliation_edges.append(
        AffiliationEdge(decision_id="d0", frontier_id="f0",
                        relative_pose=(0.0, 0.0, 0.0))
    )
    graph.affiliation_edges.append(
        AffiliationEdge(decision_id="d0", frontier_id="f1",
                        relative_pose=(0.0, 0.0, 0.0))
    )
    # Fail edge: d0 → low_d0_000010
    graph.fail_edges.append(
        FailEdge(source_decision_id="d0",
                 low_utility_id="low_d0_000010", weight=1.0)
    )

    return graph


# ===========================================================================
# Tests
# ===========================================================================


def test_graph_tensor_builder() -> None:
    """GraphTensorBuilder produces correct shapes and indices."""
    graph = make_test_graph()
    builder = GraphTensorBuilder()
    active_ids: List[str] = ["f0", "f1"]
    gt = builder.build(graph, active_ids)

    # Node count: 2 decision + 3 frontier (all) + 1 low-utility = 6
    assert gt.node_features.shape[0] == 6, (
        f"Expected 6 nodes, got {gt.node_features.shape[0]}"
    )
    input_dim = graph_input_dim(builder.config)
    assert gt.node_features.shape[1] == input_dim, (
        f"Expected {input_dim} features, got {gt.node_features.shape[1]}"
    )
    assert gt.node_features.dtype == torch.float32

    # Edges: traj (2 dirs) + spatial (2 dirs) + 2 affil (4 dirs) + fail (2 dirs) = 10
    # After dedup: traj (d0,d1)x2 + spatial (d0,d1)x2 overlap → dedup to 2
    #              + affil (d0,f0)x2 + (d0,f1)x2 = 4
    #              + fail (d0,lu)x2 = 2
    #              Total = 2 + 4 + 2 = 8 unique directed edges
    E = gt.edge_index.shape[1]
    assert E >= 2, f"Expected ≥2 edges, got {E}"

    # Frontier indices
    assert gt.frontier_indices.shape == (2,), (
        f"Expected (2,), got {gt.frontier_indices.shape}"
    )
    assert gt.frontier_indices.dtype == torch.long

    print(f"  [PASS] GraphTensor: N={gt.node_features.shape[0]}, "
          f"E={E}, K={gt.frontier_indices.shape[0]}")


def test_graph_tensor_empty_frontiers() -> None:
    """Building with empty frontier_ids produces (0,) indices."""
    graph = make_test_graph()
    builder = GraphTensorBuilder()
    gt = builder.build(graph, [])
    assert gt.frontier_indices.shape == (0,), (
        f"Expected (0,), got {gt.frontier_indices.shape}"
    )
    print("  [PASS] empty frontier_ids → (0,) indices")


def test_goal_encoder() -> None:
    """HashGoalEncoder is deterministic and returns correct shapes."""
    enc = HashGoalEncoder()
    emb1 = enc("AlarmClock")
    assert emb1.shape == (128,), f"Expected (128,), got {emb1.shape}"

    # Determinism
    emb2 = enc("AlarmClock")
    assert torch.allclose(emb1, emb2), "HashGoalEncoder should be deterministic"

    # Batch
    emb3 = enc(["AlarmClock", "Bed", "Chair"])
    assert emb3.shape == (3, 128), f"Expected (3,128), got {emb3.shape}"

    print(f"  [PASS] HashGoalEncoder: single {emb1.shape}, batch {emb3.shape}")


def test_gnn_encoder() -> None:
    """SimpleGraphEncoder forward produces correct output shape."""
    graph = make_test_graph()
    builder = GraphTensorBuilder()
    gt = builder.build(graph, ["f0", "f1"])

    gnn = SimpleGraphEncoder()
    out = gnn(gt.node_features, gt.edge_index)
    assert out.shape == (gt.node_features.shape[0], 128), (
        f"Expected ({gt.node_features.shape[0]}, 128), got {out.shape}"
    )
    assert out.dtype == torch.float32
    print(f"  [PASS] SimpleGraphEncoder: output {out.shape}")


def test_frontier_ranker_forward() -> None:
    """GoalConditionedFrontierRanker returns (K,) scores."""
    graph = make_test_graph()
    builder = GraphTensorBuilder()
    gt = builder.build(graph, ["f0", "f1"])

    ranker = GoalConditionedFrontierRanker()
    scores = ranker(gt, "AlarmClock")
    assert scores.shape == (2,), f"Expected (2,), got {scores.shape}"
    assert scores.dtype == torch.float32

    print(f"  [PASS] FrontierRanker forward: scores {scores.shape}, "
          f"values={scores.detach().numpy()}")


def test_frontier_ranker_empty() -> None:
    """FrontierRanker with empty frontier_ids returns (0,)."""
    graph = make_test_graph()
    builder = GraphTensorBuilder()
    gt = builder.build(graph, [])

    ranker = GoalConditionedFrontierRanker()
    scores = ranker(gt, "AlarmClock")
    assert scores.shape == (0,), f"Expected (0,), got {scores.shape}"
    print("  [PASS] empty frontiers → (0,) scores")


def test_ranking_losses() -> None:
    """All three loss functions return scalar tensors."""
    scores = torch.tensor([0.5, 1.2, 0.1], dtype=torch.float32)
    ranking = [1, 0, 2]  # best: idx 1, then 0, then 2

    l1 = listmle_loss(scores, ranking)
    assert l1.ndim == 0, f"listmle should be scalar, got {l1.shape}"
    assert float(l1) >= 0.0

    soft = torch.tensor([0.1, 0.7, 0.2], dtype=torch.float32)
    l2 = soft_label_cross_entropy(scores, soft)
    assert l2.ndim == 0, f"soft CE should be scalar, got {l2.shape}"

    l3 = pairwise_hinge_loss(scores, ranking, margin=0.5)
    assert l3.ndim == 0, f"pairwise hinge should be scalar, got {l3.shape}"

    print(f"  [PASS] losses: listmle={float(l1):.4f}, "
          f"soft_ce={float(l2):.4f}, hinge={float(l3):.4f}")


def test_losses_edge_cases() -> None:
    """Losses on K ≤ 1 return 0."""
    scores1 = torch.tensor([0.5], dtype=torch.float32)
    ranking1 = [0]

    assert float(listmle_loss(scores1, ranking1)) == 0.0
    assert float(soft_label_cross_entropy(
        scores1, torch.tensor([1.0]))) >= 0.0
    assert float(pairwise_hinge_loss(scores1, ranking1)) == 0.0

    scores0 = torch.tensor([], dtype=torch.float32)
    assert float(soft_label_cross_entropy(
        scores0, torch.tensor([], dtype=torch.float32))) == 0.0

    print("  [PASS] edge cases: K≤1 → 0 loss")


# ===========================================================================
# Main
# ===========================================================================


def main() -> None:
    print("Module 5 Smoke Test")
    print("=" * 50)

    print("\n[1] GraphTensorBuilder")
    test_graph_tensor_builder()

    print("\n[2] GraphTensor — empty frontiers")
    test_graph_tensor_empty_frontiers()

    print("\n[3] HashGoalEncoder")
    test_goal_encoder()

    print("\n[4] SimpleGraphEncoder")
    test_gnn_encoder()

    print("\n[5] FrontierRanker forward")
    test_frontier_ranker_forward()

    print("\n[6] FrontierRanker empty")
    test_frontier_ranker_empty()

    print("\n[7] Ranking losses")
    test_ranking_losses()

    print("\n[8] Loss edge cases")
    test_losses_edge_cases()

    print("\n" + "=" * 50)
    print("All Module 5 smoke tests passed.")


if __name__ == "__main__":
    main()
