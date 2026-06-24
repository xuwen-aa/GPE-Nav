"""
Smoke test for Module 3: Low-Utility Region Modeling
=====================================================

Validates:
  1. is_low_utility predicate — all four rule combinations.
  2. mark_low_utility creates LowUtilityNode + FailEdge.
  3. Metadata reflects low-utility detection.
  4. Idempotent: repeating same source + step does not duplicate.
  5. Non-low-utility case adds no nodes / edges.
  6. GraphUpdater.mark_low_utility() interface layer works.

Run:
    python graph/smoke_test_module3.py
    python -m graph.smoke_test_module3
"""

from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np

from core.types import (  # noqa: E402
    DecisionGraph,
    DecisionNode,
    LowUtilityNode,
    Pose,
)
from graph.low_utility import LowUtilityConfig, LowUtilityManager  # noqa: E402
from graph.graph_update import GraphUpdater  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_graph_with_decision_node(
    node_id: str = "decision_000000",
    x: float = 0.0,
    z: float = 0.0,
) -> DecisionGraph:
    """Create a graph pre-populated with one DecisionNode."""
    graph = DecisionGraph()
    node = DecisionNode(
        node_id=node_id,
        pose=Pose(x=x, y=0.9, z=z, rotation_y=0.0, horizon=0.0),
        pano_feature=np.zeros(128, dtype=np.float32),
        num_new_frontiers=0,
        step_index=0,
    )
    graph.decision_nodes[node_id] = node
    graph.metadata["last_decision_node_id"] = node_id
    return graph


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_is_low_utility_predicate() -> None:
    """Verify all four rule combinations of the low-utility predicate."""
    mgr = LowUtilityManager(LowUtilityConfig(tau_area=50))

    # delta_area=10 < 50, delta_frontiers=0, i_goal=False → True
    assert mgr.is_low_utility(10, 0, False) is True, (
        "Case 1 (10, 0, False) should be True"
    )

    # delta_area=100 >= 50 → False
    assert mgr.is_low_utility(100, 0, False) is False, (
        "Case 2 (100, 0, False) should be False"
    )

    # delta_frontiers=1 != 0 → False
    assert mgr.is_low_utility(10, 1, False) is False, (
        "Case 3 (10, 1, False) should be False"
    )

    # i_goal=True → False (require_i_goal_false=True by default)
    assert mgr.is_low_utility(10, 0, True) is False, (
        "Case 4 (10, 0, True) should be False"
    )

    # tau_area_override
    assert mgr.is_low_utility(10, 0, False, tau_area_override=5) is False, (
        "tau_area_override=5, delta_area=10 should be False"
    )

    print("  [PASS] is_low_utility predicate — 5 cases")


def test_mark_low_utility_creates_nodes_and_edges() -> None:
    """mark_low_utility on a low-utility signal creates node + fail edge."""
    graph = make_graph_with_decision_node()
    mgr = LowUtilityManager(LowUtilityConfig(tau_area=50))

    mgr.mark_low_utility(
        graph=graph,
        source_decision_id="decision_000000",
        delta_area=10,          # < 50 → low-utility
        delta_frontiers=0,
        i_goal=False,
        step_index=42,
    )

    assert len(graph.low_utility_nodes) == 1, (
        f"Expected 1 low_utility_node, got {len(graph.low_utility_nodes)}"
    )
    assert len(graph.fail_edges) == 1, (
        f"Expected 1 fail_edge, got {len(graph.fail_edges)}"
    )
    assert graph.metadata["last_low_utility_detected"] is True
    assert graph.metadata["last_low_utility_id"] == "low_decision_000000_000042"
    assert graph.metadata["last_low_utility_step"] == 42
    assert graph.metadata["num_low_utility_nodes"] == 1
    assert graph.metadata["num_fail_edges"] == 1

    print("  [PASS] mark_low_utility creates node + fail edge + metadata")


def test_mark_low_utility_idempotent() -> None:
    """Repeating the same source + step does not duplicate nodes or edges."""
    graph = make_graph_with_decision_node()
    mgr = LowUtilityManager(LowUtilityConfig(tau_area=50))

    # First call
    mgr.mark_low_utility(graph, "decision_000000", 10, 0, False, 42)
    # Second call — same source + step
    mgr.mark_low_utility(graph, "decision_000000", 10, 0, False, 42)

    assert len(graph.low_utility_nodes) == 1, (
        f"Expected 1 (no duplicate), got {len(graph.low_utility_nodes)}"
    )
    assert len(graph.fail_edges) == 1, (
        f"Expected 1 (no duplicate), got {len(graph.fail_edges)}"
    )

    print("  [PASS] idempotent — no duplicate nodes or edges")


def test_non_low_utility_adds_nothing() -> None:
    """When the signal is not low-utility, no nodes or edges are added."""
    graph = make_graph_with_decision_node()
    mgr = LowUtilityManager(LowUtilityConfig(tau_area=50))

    # delta_area=200 >= 50 → not low-utility
    mgr.mark_low_utility(graph, "decision_000000", 200, 0, False, 42)

    assert len(graph.low_utility_nodes) == 0, (
        f"Expected 0 nodes, got {len(graph.low_utility_nodes)}"
    )
    assert len(graph.fail_edges) == 0, (
        f"Expected 0 edges, got {len(graph.fail_edges)}"
    )
    assert graph.metadata["last_low_utility_detected"] is False

    print("  [PASS] non-low-utility adds no nodes or edges")


def test_add_low_utility_node_raises_on_missing_decision() -> None:
    """ValueError if source_decision_id is unknown."""
    graph = DecisionGraph()  # empty
    mgr = LowUtilityManager()

    try:
        mgr.add_low_utility_node(graph, "nonexistent", 0)
        assert False, "Should have raised ValueError"
    except ValueError:
        pass

    print("  [PASS] ValueError on missing source_decision_id")


def test_graph_updater_interface_layer() -> None:
    """GraphUpdater.mark_low_utility() forwards to LowUtilityManager."""
    graph = make_graph_with_decision_node()
    updater = GraphUpdater()

    # tau_area passed explicitly via interface → overrides config
    updater.mark_low_utility(
        graph=graph,
        source_decision_id="decision_000000",
        delta_area=10,
        delta_frontiers=0,
        i_goal=False,
        tau_area=100,        # explicit override
        step_index=7,
    )

    # delta_area=10 < tau_area=100 → low-utility should trigger
    assert len(graph.low_utility_nodes) == 1
    assert len(graph.fail_edges) == 1
    assert graph.metadata["last_low_utility_detected"] is True

    # Second graph: tau_area=5 (override) with delta_area=10 → NOT low-utility
    graph2 = make_graph_with_decision_node()
    updater.mark_low_utility(graph2, "decision_000000", 10, 0, False,
                             tau_area=5, step_index=7)

    assert len(graph2.low_utility_nodes) == 0
    assert len(graph2.fail_edges) == 0
    assert graph2.metadata["last_low_utility_detected"] is False

    print("  [PASS] GraphUpdater.mark_low_utility() forwards correctly "
          "(tau_area override)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("Module 3 Smoke Test")
    print("=" * 50)

    print("\n[1] is_low_utility predicate")
    test_is_low_utility_predicate()

    print("\n[2] mark_low_utility — node + edge + metadata")
    test_mark_low_utility_creates_nodes_and_edges()

    print("\n[3] Idempotent — no duplicates")
    test_mark_low_utility_idempotent()

    print("\n[4] Non-low-utility — no side effects")
    test_non_low_utility_adds_nothing()

    print("\n[5] ValueError on missing decision node")
    test_add_low_utility_node_raises_on_missing_decision()

    print("\n[6] GraphUpdater interface layer")
    test_graph_updater_interface_layer()

    print("\n" + "=" * 50)
    print("All Module 3 smoke tests passed.")


if __name__ == "__main__":
    main()
