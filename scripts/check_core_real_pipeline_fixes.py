#!/usr/bin/env python
"""
scripts/check_core_real_pipeline_fixes.py
===========================================

Minimal validation for the three core fixes (no AI2-THOR required):

  1. ThorEnvAdapter.teleport() passes ``standing`` and dict-style rotation.
  2. ThorStateManager.branch() restores pose on enter & exit.
  3. GraphUpdater.update_graph() keeps active frontier ids in sync with
     ``graph.frontier_nodes``.

This script does NOT start AI2-THOR.  It validates the code paths that
were causing KeyErrors / ValueError in the real-oracle pipeline.
"""

from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np

# ---------------------------------------------------------------------------
# Test 1 — teleport signature
# ---------------------------------------------------------------------------


def test_teleport_signature() -> None:
    """ThorEnvAdapter.teleport() uses dict rotation + standing."""
    calls = []

    def _fake_event():
        return type("E", (), {
            "metadata": {"lastActionSuccess": True, "errorMessage": "",
                         "agent": {"position": {"x": 0, "y": 0.9, "z": 0},
                                   "rotation": {"x": 0, "y": 0, "z": 0},
                                   "cameraHorizon": 0, "isStanding": True}},
            "frame": np.zeros((300, 300, 3), dtype=np.uint8),
            "depth_frame": np.zeros((300, 300), dtype=np.float32),
            "instance_segmentation_frame": np.zeros((300, 300, 3), dtype=np.uint8),
        })()

    class FakeController:
        def __init__(self):
            self.last_event = _fake_event()
        def reset(self, scene=None):
            self.last_event = _fake_event()
            return self.last_event
        def step(self, **kwargs):
            calls.append(kwargs)
            self.last_event = _fake_event()
            return self.last_event
        def stop(self):
            pass

    from adapters.thor_env_adapter import ThorEnvAdapter, ThorEnvConfig
    from core.types import Pose

    ctrl = FakeController()
    cfg = ThorEnvConfig(scene_name="FloorPlan1", width=300, height=300)
    env = ThorEnvAdapter(cfg, controller=ctrl)
    calls.clear()

    env.teleport(Pose(x=1.0, y=0.9, z=2.0, rotation_y=90.0, horizon=10.0,
                      standing=True))
    env.stop()

    kw = calls[0]
    assert kw["action"] == "TeleportFull"
    assert isinstance(kw["rotation"], dict), f"rotation must be dict, got {type(kw['rotation'])}"
    assert kw["rotation"]["y"] == 90.0
    assert kw["standing"] is True, f"standing must be True, got {kw['standing']}"
    assert kw["horizon"] == 10.0
    print("  [PASS] teleport: dict rotation + standing")


# ---------------------------------------------------------------------------
# Test 2 — StateManager branch
# ---------------------------------------------------------------------------


def test_state_manager_branch() -> None:
    """ThorStateManager.branch() enters/exits correctly."""
    teleport_log = []

    class FakeEnv:
        def teleport(self, pose):
            teleport_log.append(("teleport", pose.x, pose.z))
        def stop(self):
            pass

    from adapters.state_manager import ThorStateManager
    from core.types import (
        DecisionGraph, DecisionState, FrontierFeatures, FrontierStatus,
        OccupancyMap, CellState, Pose,
    )

    graph = DecisionGraph()
    occ = OccupancyMap(
        grid=np.zeros((10, 10), dtype=np.int8),
        resolution=0.25, origin=(-1.25, -1.25),
    )
    f0 = FrontierFeatures(
        frontier_id="f0",
        position=np.array([1.0, 0.9, 0.0], dtype=np.float32),
        normal=np.array([0.0, 1.0], dtype=np.float32),
        scale=2.0,
        visual_feature=np.zeros(128, dtype=np.float32),
        semantic_feature=np.zeros(32, dtype=np.float32),
        status=FrontierStatus.ACTIVE,
    )
    pose = Pose(x=0.0, y=0.9, z=0.0, rotation_y=0.0, horizon=0.0)

    mgr = ThorStateManager()
    state = mgr.snapshot(
        graph, occ, [f0], pose, "AlarmClock", 0,
        scene_name="test", episode_id="ep0", decision_id=0,
    )

    env = FakeEnv()
    teleport_log.clear()

    with mgr.branch(env, state) as branch_state:
        assert branch_state.scene_name == "test"
        assert len(branch_state.frontier_set) == 1
        # Enter should have restored
        assert len(teleport_log) >= 1, "expected teleport on enter"

    # Exit should have restored again
    assert len(teleport_log) >= 2, (
        f"expected ≥2 teleports (enter + exit), got {len(teleport_log)}"
    )
    print("  [PASS] StateManager branch: enter + exit teleport")


# ---------------------------------------------------------------------------
# Test 3 — Graph frontier sync
# ---------------------------------------------------------------------------


def test_graph_frontier_sync() -> None:
    """update_graph() keeps active frontier ids in graph.frontier_nodes."""
    from graph.graph_update import GraphUpdater
    from core.types import (
        DecisionGraph, FrontierFeatures, FrontierStatus,
        Observation, Pose,
    )

    graph = DecisionGraph()
    updater = GraphUpdater()
    pose = Pose(x=0.0, y=0.9, z=0.0, rotation_y=0.0, horizon=0.0)
    obs = Observation(
        rgb=np.zeros((64, 64, 3), dtype=np.uint8),
        depth=np.ones((64, 64), dtype=np.float32) * 2.0,
        pose=pose,
    )

    # Frontiers with pre-existing ids that are NOT yet in graph.frontier_nodes
    f0 = FrontierFeatures(
        frontier_id="frontier_0",
        position=np.array([1.0, 0.9, 0.0], dtype=np.float32),
        normal=np.array([0.0, 1.0], dtype=np.float32),
        scale=3.0,
        visual_feature=np.zeros(128, dtype=np.float32),
        semantic_feature=np.zeros(32, dtype=np.float32),
        status=FrontierStatus.ACTIVE,
    )
    f1 = FrontierFeatures(
        frontier_id="frontier_1",
        position=np.array([0.0, 0.9, 2.0], dtype=np.float32),
        normal=np.array([0.0, 1.0], dtype=np.float32),
        scale=2.0,
        visual_feature=np.zeros(128, dtype=np.float32),
        semantic_feature=np.zeros(32, dtype=np.float32),
        status=FrontierStatus.ACTIVE,
    )

    updater.update_graph(graph, obs, pose, [f0, f1], step_index=0)

    # After update, both frontier ids must exist in graph.frontier_nodes
    for fid in ("frontier_0", "frontier_1"):
        assert fid in graph.frontier_nodes, (
            f"frontier_id '{fid}' missing from graph.frontier_nodes"
        )

    active = graph.active_frontiers()
    active_ids = {f.frontier_id for f in active}
    assert "frontier_0" in active_ids
    assert "frontier_1" in active_ids

    print("  [PASS] graph frontier sync: all active ids in graph.frontier_nodes")


# ===========================================================================
# Main
# ===========================================================================


def main() -> None:
    print("Core Real Pipeline Fixes — Validation")
    print("=" * 50)

    print("\n[1] teleport: dict rotation + standing")
    test_teleport_signature()

    print("\n[2] StateManager: branch enter/exit")
    test_state_manager_branch()

    print("\n[3] GraphUpdater: frontier id sync")
    test_graph_frontier_sync()

    print("\n" + "=" * 50)
    print("All core fixes validated.")
    print("\nNext: run on AutoDL with")
    print("  python scripts/check_core_real_pipeline_fixes.py")


if __name__ == "__main__":
    main()
