"""
Smoke test for Module 2: Online Decision Graph Construction
============================================================

Validates:
  1. Empty graph → first decision node created.
  2. Frontier nodes inserted and matched.
  3. Active frontier count > 0.
  4. Affiliation edges created.
  5. Metadata counters populated.
  6. Pose movement triggers new decision node.
  7. Trajectory edge created between consecutive decision nodes.
  8. Spatial edges added when nodes are within radius.
  9. Idempotent decision node ids (no duplicates).
 10. Old frontiers marked EXPLORED when no longer observed.

Run:
    python graph/smoke_test_module2.py
    python -m graph.smoke_test_module2
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure the project root is on sys.path.
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np

from core.types import (  # noqa: E402
    DecisionGraph,
    FrontierFeatures,
    FrontierStatus,
    Observation,
    Pose,
)
from graph.decision_graph import (  # noqa: E402
    DecisionGraphConfig,
    DecisionGraphManager,
)
from graph.graph_update import GraphUpdater  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_pose(x: float = 0.0, z: float = 0.0) -> Pose:
    return Pose(x=x, y=0.9, z=z, rotation_y=0.0, horizon=0.0)


def make_obs(pose: Pose) -> Observation:
    return Observation(
        rgb=np.zeros((300, 300, 3), dtype=np.uint8),
        depth=np.ones((300, 300), dtype=np.float32) * 3.0,
        pose=pose,
        raw_metadata={"sceneName": "smoke_test_scene"},
    )


def make_frontier(
    frontier_id: str,
    x: float,
    z: float,
    scale: float = 1.0,
) -> FrontierFeatures:
    return FrontierFeatures(
        frontier_id=frontier_id,
        position=np.array([x, 0.9, z], dtype=np.float32),
        normal=np.array([0.0, 1.0], dtype=np.float32),
        scale=scale,
        visual_feature=np.zeros(128, dtype=np.float32),
        semantic_feature=np.zeros(32, dtype=np.float32),
        status=FrontierStatus.ACTIVE,
        discovered_by=None,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_first_update() -> None:
    """First call to update_graph: decision node, frontiers, edges created."""
    graph = DecisionGraph()
    pose = make_pose(0.0, 0.0)
    obs = make_obs(pose)
    frontiers = [
        make_frontier("", 1.0, 0.0, scale=2.0),
        make_frontier("", 0.0, 1.5, scale=3.0),
        make_frontier("", -1.0, 0.5, scale=1.5),
    ]

    updater = GraphUpdater()
    updater.update_graph(graph, obs, pose, frontiers, step_index=0)

    # Decision nodes
    assert len(graph.decision_nodes) >= 1, (
        f"Expected ≥1 decision node, got {len(graph.decision_nodes)}"
    )
    assert len(graph.frontier_nodes) >= 1, (
        f"Expected ≥1 frontier node, got {len(graph.frontier_nodes)}"
    )
    assert len(graph.active_frontiers()) > 0, (
        "Expected >0 active frontiers"
    )
    assert len(graph.affiliation_edges) > 0, (
        f"Expected >0 affiliation edges, got {len(graph.affiliation_edges)}"
    )
    assert "last_decision_node_id" in graph.metadata, (
        "Metadata missing last_decision_node_id"
    )
    # Counters
    assert graph.metadata.get("num_decision_nodes") == len(graph.decision_nodes)
    assert graph.metadata.get("num_frontier_nodes") == len(graph.frontier_nodes)
    assert graph.metadata.get("num_active_frontiers") == len(
        graph.active_frontiers()
    )

    print("  [PASS] first update: nodes + edges + metadata")


def test_second_update_creates_new_node() -> None:
    """Moving far enough triggers a second decision node + traj edge."""
    graph = DecisionGraph()
    updater = GraphUpdater()

    # Step 0
    pose0 = make_pose(0.0, 0.0)
    obs0 = make_obs(pose0)
    f0 = [make_frontier("", 1.0, 0.0)]
    updater.update_graph(graph, obs0, pose0, f0, step_index=0)
    nd0 = len(graph.decision_nodes)

    # Step 1 — move far enough
    pose1 = make_pose(1.0, 0.0)  # 1.0 m > min_decision_distance (0.25)
    obs1 = make_obs(pose1)
    f1 = [make_frontier("", 1.5, 0.5)]
    updater.update_graph(graph, obs1, pose1, f1, step_index=1)

    nd1 = len(graph.decision_nodes)
    assert nd1 > nd0, (
        f"Decision node count did not increase: {nd0} → {nd1}"
    )
    assert len(graph.traj_edges) >= 1, (
        f"Expected ≥1 traj edge, got {len(graph.traj_edges)}"
    )

    print(f"  [PASS] second update: decision nodes {nd0} → {nd1}, "
          f"traj edges {len(graph.traj_edges)}")


def test_no_duplicate_decision_node() -> None:
    """Calling update_graph at nearly the same pose reuses the same node."""
    graph = DecisionGraph()
    updater = GraphUpdater()

    pose = make_pose(0.0, 0.0)
    obs = make_obs(pose)
    f0 = [make_frontier("", 1.0, 0.0)]
    updater.update_graph(graph, obs, pose, f0, step_index=0)
    nd0 = len(graph.decision_nodes)

    # Same pose, different step — should reuse last node (within threshold)
    f1 = [make_frontier("", 1.1, 0.0)]  # slightly moved frontier
    updater.update_graph(graph, obs, pose, f1, step_index=1)

    assert len(graph.decision_nodes) == nd0, (
        f"Expected {nd0} decision nodes (no new), got {len(graph.decision_nodes)}"
    )
    print("  [PASS] no duplicate decision node at same pose")


def test_frontier_matching() -> None:
    """Frontiers near existing ones reuse ids; far ones get new ids."""
    graph = DecisionGraph()
    updater = GraphUpdater()

    pose = make_pose(0.0, 0.0)
    obs = make_obs(pose)

    # First batch
    f0 = [make_frontier("", 1.0, 0.0, scale=2.0)]
    updater.update_graph(graph, obs, pose, f0, step_index=0)
    ids_after_first = list(graph.frontier_nodes.keys())
    assert len(ids_after_first) == 1

    # Second batch — same position → should match
    f1 = [make_frontier("", 1.01, 0.01, scale=2.1)]  # very close → match
    updater.update_graph(graph, obs, pose, f1, step_index=1)

    # Should still have the same frontier id (matched)
    active = graph.active_frontiers()
    assert len(active) == 1, f"Expected 1 active frontier, got {len(active)}"
    assert active[0].frontier_id == ids_after_first[0], (
        "Frontier id should be preserved on match"
    )

    # Third batch — different positions, old should become EXPLORED
    f2 = [make_frontier("", 3.0, 3.0, scale=1.0)]  # far away → new
    updater.update_graph(graph, obs, pose, f2, step_index=2)

    active2 = graph.active_frontiers()
    assert len(active2) == 1
    assert active2[0].frontier_id != ids_after_first[0], (
        "New frontier should get a different id"
    )
    # Old id should now be EXPLORED
    old_node = graph.frontier_nodes[ids_after_first[0]]
    assert old_node.status == FrontierStatus.EXPLORED, (
        f"Old frontier should be EXPLORED, got {old_node.status}"
    )

    print("  [PASS] frontier matching & EXPLORED transition")


def test_spatial_edges() -> None:
    """Decision nodes within spatial_edge_radius get spatial edges."""
    graph = DecisionGraph()
    cfg = DecisionGraphConfig(
        spatial_edge_radius=2.0,   # wide enough to connect our test poses
        min_decision_distance=0.25,
    )
    updater = GraphUpdater(cfg)

    # Create decision nodes at two nearby locations
    pose0 = make_pose(0.0, 0.0)
    obs0 = make_obs(pose0)
    f0 = [make_frontier("", 1.0, 0.0)]
    updater.update_graph(graph, obs0, pose0, f0, step_index=0)

    pose1 = make_pose(0.5, 0.0)  # 0.5 m away → within 2.0 m radius
    obs1 = make_obs(pose1)
    f1 = [make_frontier("", 1.5, 0.0)]
    updater.update_graph(graph, obs1, pose1, f1, step_index=1)

    # Should have at least one spatial edge
    assert len(graph.spatial_edges) >= 1, (
        f"Expected ≥1 spatial edge, got {len(graph.spatial_edges)}"
    )

    # No duplicate spatial edges
    pairs = {(e.src, e.dst) for e in graph.spatial_edges}
    assert len(pairs) == len(graph.spatial_edges), (
        f"Duplicate spatial edges detected: "
        f"{len(graph.spatial_edges)} edges → {len(pairs)} unique pairs"
    )

    print(f"  [PASS] spatial edges: {len(graph.spatial_edges)} edge(s), "
          f"no duplicates")


def test_pano_feature_dimension() -> None:
    """make_pano_feature returns correct shape."""
    mgr = DecisionGraphManager()
    obs = make_obs(make_pose())
    pano = mgr.make_pano_feature(obs)
    assert pano.shape == (128,), f"pano shape {pano.shape} != (128,)"
    assert pano.dtype == np.float32
    print("  [PASS] pano_feature shape == (128,)")


def test_pose_distance() -> None:
    """pose_distance computes correct x-z distance."""
    mgr = DecisionGraphManager()
    a = make_pose(0.0, 0.0)
    b = make_pose(3.0, 4.0)
    d = mgr.pose_distance(a, b)
    assert abs(d - 5.0) < 1e-9, f"Expected 5.0, got {d}"
    print("  [PASS] pose_distance = 5.0")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("Module 2 Smoke Test")
    print("=" * 50)

    print("\n[1] First update — nodes, edges, metadata")
    test_first_update()

    print("\n[2] Second update — new decision node + traj edge")
    test_second_update_creates_new_node()

    print("\n[3] No duplicate decision node at same pose")
    test_no_duplicate_decision_node()

    print("\n[4] Frontier matching & EXPLORED transition")
    test_frontier_matching()

    print("\n[5] Spatial edges & no duplicates")
    test_spatial_edges()

    print("\n[6] Panorama feature dimension")
    test_pano_feature_dimension()

    print("\n[7] Pose distance helper")
    test_pose_distance()

    print("\n" + "=" * 50)
    print("All Module 2 smoke tests passed.")


if __name__ == "__main__":
    main()
