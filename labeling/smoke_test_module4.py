"""
Smoke test for Module 4: Progress-Based Oracle Label Generation
================================================================

Tests all computation functions with synthetic data — no AI2-THOR required.

Validates:
  1. compute_delta_area  — correct cell counting.
  2. compute_delta_frontiers — net ACTIVE frontier change.
  3. compute_i_low — low-utility predicate.
  4. compute_utilities — returns shape (K,).
  5. utilities_to_ranking — deterministic.
  6. utilities_to_soft_labels — sum ≈ 1.
  7. TrainingSampleBuilder.build_sample — end-to-end with fake state + results.
  8. ProgressOracleLabeler — planner failure early return.
  9. ProgressOracleLabeler — update_occupancy called on success.

Run:
    python labeling/smoke_test_module4.py
    python -m labeling.smoke_test_module4
"""

from __future__ import annotations

import sys
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from typing import Any, List, Optional

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np

from core.types import (  # noqa: E402
    CellState,
    DecisionGraph,
    DecisionNode,
    DecisionState,
    FrontierFeatures,
    FrontierStatus,
    Observation,
    OccupancyMap,
    Pose,
)
from labeling.progress_metrics import (  # noqa: E402
    ProgressMetricConfig,
    ProgressMetrics,
    build_progress_metrics,
    compute_delta_area,
    compute_delta_frontiers,
    compute_i_low,
)
from labeling.utility import (  # noqa: E402
    UtilityConfig,
    compute_utilities,
    minmax_normalize,
    utilities_to_ranking,
    utilities_to_soft_labels,
)
from labeling.oracle_labeler import (  # noqa: E402
    FrontierRolloutResult,
    ProgressOracleLabeler,
)
from labeling.sample_builder import TrainingSampleBuilder  # noqa: E402


# ===========================================================================
# Fake objects
# ===========================================================================


class FakePlannerResult:
    def __init__(self, reached: bool, actions: List[str], cost: int,
                 error: str = ""):
        self.reached = reached
        self.actions = actions
        self.cost = cost
        self.error = error


class FakePlanner:
    """Normal planner — always succeeds."""
    def plan_to_frontier(self, occupancy, pose, frontier, max_steps):
        return FakePlannerResult(
            reached=True,
            actions=["MoveAhead"] * 5 + ["RotateRight"] * 2,
            cost=7,
        )


class FakePlannerFail:
    """Planner that always fails — used to test early-return path."""
    def plan_to_frontier(self, occupancy, pose, frontier, max_steps):
        return FakePlannerResult(
            reached=False,
            actions=["MoveAhead"],  # should never be executed
            cost=1,
            error="no_path",
        )


class FakeEnv:
    """Minimal env: counts steps, returns a fixed pose and metadata."""
    def __init__(self):
        self.step_count = 0
        self._pose = Pose(x=0.0, y=0.9, z=0.0, rotation_y=0.0, horizon=0.0)

    def step(self, action: str, **kwargs):
        self.step_count += 1
        # Return an Observation for "Pass" so _get_latest_observation can use it
        return Observation(
            rgb=np.zeros((300, 300, 3), dtype=np.uint8),
            depth=np.ones((300, 300), dtype=np.float32) * 2.0,
            pose=self._pose,
            raw_metadata=self.get_metadata(),
        )

    def get_pose(self) -> Pose:
        return self._pose

    def get_metadata(self) -> dict:
        return {
            "agent": {"position": {"x": 0.0, "y": 0.9, "z": 0.0}},
            "objects": [
                {"objectType": "AlarmClock", "visible": False,
                 "position": {"x": 3.0, "y": 0.5, "z": 3.0}},
            ],
        }


class FakeStateManager:
    @contextmanager
    def branch(self, env, state):
        cloned = state.clone()
        try:
            yield cloned
        finally:
            pass

    def snapshot(self, *args, **kwargs):
        raise NotImplementedError

    def restore(self, *args, **kwargs):
        pass


class FakePerception:
    """Perception fake; tracks whether update_occupancy was called."""
    def __init__(self):
        self.update_called = False

    def update_occupancy(self, occupancy, obs):
        self.update_called = True
        # Mutate occupancy: mark a few cells so delta_area > 0
        grid = occupancy.grid
        if grid.size > 0:
            grid[0, 0] = CellState.FREE.value
            grid[1, 1] = CellState.FREE.value
        return occupancy

    def detect_frontiers(self, occupancy, pose):
        return [
            FrontierFeatures(
                frontier_id="f_new",
                position=np.array([1.5, 0.9, 0.0], dtype=np.float32),
                normal=np.array([0.0, 1.0], dtype=np.float32),
                scale=3.0,
                visual_feature=np.zeros(128, dtype=np.float32),
                semantic_feature=np.zeros(32, dtype=np.float32),
                status=FrontierStatus.ACTIVE,
            )
        ]

    def extract_features(self, occupancy, obs, cluster):
        if isinstance(cluster, FrontierFeatures):
            return cluster
        return FrontierFeatures(
            frontier_id=getattr(cluster, "cluster_id", "unknown"),
            position=np.array(
                [getattr(cluster, "centroid_world", (1.0, 0.0))[0],
                 0.9,
                 getattr(cluster, "centroid_world", (1.0, 0.0))[1]
                 if isinstance(getattr(cluster, "centroid_world", (1.0, 0.0)), tuple)
                 else 0.0],
                dtype=np.float32,
            ),
            normal=np.array([0.0, 1.0], dtype=np.float32),
            scale=getattr(cluster, "scale", 1.0),
            visual_feature=np.zeros(128, dtype=np.float32),
            semantic_feature=np.zeros(32, dtype=np.float32),
            status=FrontierStatus.ACTIVE,
        )

    def prefilter_frontiers(self, frontiers, pose, k_max):
        return frontiers[:k_max]


class FakeGraphUpdater:
    def mark_low_utility(self, **kwargs):
        pass


# ===========================================================================
# Helpers
# ===========================================================================


def make_occ(grid: np.ndarray) -> OccupancyMap:
    return OccupancyMap(
        grid=grid, resolution=0.25, origin=(0.0, 0.0),
        scene_id="test", padding=0.0, fixed_size=True,
    )


def make_frontier(fid: str, x: float = 0.0, z: float = 0.0,
                  active: bool = True) -> FrontierFeatures:
    return FrontierFeatures(
        frontier_id=fid,
        position=np.array([x, 0.9, z], dtype=np.float32),
        normal=np.array([0.0, 1.0], dtype=np.float32),
        scale=2.0,
        visual_feature=np.zeros(128, dtype=np.float32),
        semantic_feature=np.zeros(32, dtype=np.float32),
        status=FrontierStatus.ACTIVE if active else FrontierStatus.EXPLORED,
    )


def make_decision_state(
    frontiers: List[FrontierFeatures],
    occ: Optional[OccupancyMap] = None,
    target: str = "AlarmClock",
) -> DecisionState:
    if occ is None:
        occ = make_occ(np.full((10, 10), CellState.UNKNOWN.value, dtype=np.int8))
    graph = DecisionGraph()
    node = DecisionNode(
        node_id="decision_000000",
        pose=Pose(x=0.0, y=0.9, z=0.0, rotation_y=0.0, horizon=0.0),
        pano_feature=np.zeros(128, dtype=np.float32),
        num_new_frontiers=len(frontiers),
        step_index=0,
    )
    graph.decision_nodes[node.node_id] = node
    graph.metadata["last_decision_node_id"] = node.node_id
    return DecisionState(
        graph=graph, occupancy=occ, frontier_set=frontiers,
        target_category=target,
        pose=Pose(x=0.0, y=0.9, z=0.0, rotation_y=0.0, horizon=0.0),
        step_index=0, scene_name="test", episode_id="ep0", decision_id=0,
    )


# ===========================================================================
# Tests — pure functions
# ===========================================================================


def test_compute_delta_area() -> None:
    before = np.full((5, 5), CellState.UNKNOWN.value, dtype=np.int8)
    after = before.copy()
    after[0, 0] = CellState.FREE.value
    after[1, 1] = CellState.OCCUPIED.value
    d = compute_delta_area(make_occ(before), make_occ(after))
    assert d == 2, f"Expected 2, got {d}"
    print("  [PASS] compute_delta_area = 2")


def test_compute_delta_frontiers() -> None:
    bf = [make_frontier("a"), make_frontier("b")]
    af = [make_frontier("a"), make_frontier("b"), make_frontier("c"),
          make_frontier("d")]
    d = compute_delta_frontiers(bf, af)
    assert d == 2, f"Expected 2, got {d}"
    d2 = compute_delta_frontiers(af, bf)
    assert d2 == 0, f"Expected 0, got {d2}"
    print("  [PASS] compute_delta_frontiers (2, then floor at 0)")


def test_compute_i_low() -> None:
    assert compute_i_low(10, 0, False, 50) is True
    assert compute_i_low(100, 0, False, 50) is False
    assert compute_i_low(10, 1, False, 50) is False
    assert compute_i_low(10, 0, True, 50) is False
    print("  [PASS] compute_i_low — 4 cases")


def test_build_progress_metrics() -> None:
    before_occ = make_occ(np.full((5, 5), CellState.UNKNOWN.value, dtype=np.int8))
    after_occ = make_occ(np.full((5, 5), CellState.FREE.value, dtype=np.int8))
    bf = [make_frontier("a")]
    af = [make_frontier("a"), make_frontier("b")]
    pm = build_progress_metrics(before_occ, after_occ, bf, af,
                                i_goal=False, cost=10.0)
    assert pm.delta_area == 25
    assert pm.delta_frontiers == 1
    assert pm.i_low is False, f"i_low should be False (delta_frontiers=1 ≠ 0), got {pm.i_low}"
    print("  [PASS] build_progress_metrics")


def test_compute_utilities_shape() -> None:
    metrics = [
        ProgressMetrics(delta_area=100, delta_frontiers=3, i_goal=True,
                        cost=10.0, i_low=False),
        ProgressMetrics(delta_area=20, delta_frontiers=0, i_goal=False,
                        cost=30.0, i_low=True),
        ProgressMetrics(delta_area=50, delta_frontiers=1, i_goal=False,
                        cost=15.0, i_low=False),
    ]
    u = compute_utilities(metrics)
    assert u.shape == (3,), f"Expected (3,), got {u.shape}"
    assert u[0] > u[1], f"i_goal frontier should beat low-utility frontier"
    print(f"  [PASS] compute_utilities shape={u.shape}, U={np.round(u, 3)}")


def test_utilities_to_ranking() -> None:
    u = np.array([0.1, 0.9, 0.5], dtype=np.float64)
    rank = utilities_to_ranking(u)
    assert rank == [1, 2, 0], f"Expected [1,2,0], got {rank}"
    assert utilities_to_ranking(u) == rank
    print(f"  [PASS] utilities_to_ranking = {rank}")


def test_utilities_to_soft_labels() -> None:
    u = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    s = utilities_to_soft_labels(u, temperature=1.0)
    assert abs(float(s.sum()) - 1.0) < 1e-9, f"sum={s.sum()}"
    assert s[2] > s[1] > s[0], f"Expected descending soft labels"
    print(f"  [PASS] utilities_to_soft_labels sum={s.sum():.6f}, values={np.round(s, 3)}")
    try:
        utilities_to_soft_labels(u, temperature=0.0)
        assert False, "Should have raised ValueError"
    except ValueError:
        pass
    print("  [PASS] temperature <= 0 raises ValueError")


def test_minmax_normalize() -> None:
    v = np.array([10.0, 20.0, 30.0], dtype=np.float64)
    n = minmax_normalize(v)
    assert abs(n[0]) < 1e-9
    assert abs(n[2] - 1.0) < 1e-9
    n2 = minmax_normalize(np.array([5.0, 5.0, 5.0]))
    assert np.allclose(n2, 0.0)
    print("  [PASS] minmax_normalize")


def test_sample_builder() -> None:
    f0 = make_frontier("f0", x=1.0, z=0.0)
    f1 = make_frontier("f1", x=2.0, z=0.0)
    f2 = make_frontier("f2", x=3.0, z=0.0)
    state = make_decision_state([f0, f1, f2])
    results = [
        FrontierRolloutResult(
            frontier_id="f0",
            metrics=ProgressMetrics(delta_area=100, delta_frontiers=3,
                                    i_goal=True, cost=5.0, i_low=False),
            reached=True, planner_cost=5.0,
        ),
        FrontierRolloutResult(
            frontier_id="f1",
            metrics=ProgressMetrics(delta_area=20, delta_frontiers=1,
                                    i_goal=False, cost=15.0, i_low=False),
            reached=True, planner_cost=15.0,
        ),
        FrontierRolloutResult(
            frontier_id="f2",
            metrics=ProgressMetrics(delta_area=5, delta_frontiers=0,
                                    i_goal=False, cost=30.0, i_low=True),
            reached=False, planner_cost=30.0,
        ),
    ]
    builder = TrainingSampleBuilder()
    sample = builder.build_sample(state, results)
    assert sample is not None, "Should return a TrainingSample"
    assert sample.target_category == "AlarmClock"
    assert len(sample.frontier_ids) == 3
    assert len(sample.ranking) == 3
    assert sample.ranking[0] == "f0", f"f0 should rank first, got {sample.ranking[0]}"
    assert len(sample.soft_label) == 3
    assert len(sample.utilities) == 3
    assert len(sample.low_utility_flags) == 3
    assert sample.low_utility_flags["f2"] is True
    assert sample.low_utility_flags["f0"] is False
    print(f"  [PASS] TrainingSampleBuilder: ranking={sample.ranking}")
    print(f"         utilities={ {k: round(v,3) for k,v in sample.utilities.items()} }")


def test_sample_builder_skips_few_frontiers() -> None:
    f0 = make_frontier("f0", x=1.0, z=0.0)
    state = make_decision_state([f0])
    results = [
        FrontierRolloutResult(
            frontier_id="f0",
            metrics=ProgressMetrics(delta_area=100, delta_frontiers=3,
                                    i_goal=True, cost=5.0, i_low=False),
            reached=True, planner_cost=5.0,
        ),
    ]
    builder = TrainingSampleBuilder()
    sample = builder.build_sample(state, results)
    assert sample is None, "Should return None for <2 frontiers"
    print("  [PASS] sample_builder skips state with < 2 frontiers")


# ===========================================================================
# Tests — ProgressOracleLabeler counterfactual rollout
# ===========================================================================


def test_oracle_labeler_planner_fail_early_return() -> None:
    """Planner failure → reached=False, i_low=True, zero env steps executed."""
    fake_env = FakeEnv()
    fake_perception = FakePerception()
    labeler = ProgressOracleLabeler(
        env=fake_env,
        state_manager=FakeStateManager(),
        perception=fake_perception,
        planner=FakePlannerFail(),
        graph_updater=FakeGraphUpdater(),
    )

    f0 = make_frontier("f0", x=1.0, z=0.0)
    state = make_decision_state([f0])
    steps_before = fake_env.step_count

    result = labeler.evaluate_frontier(state, f0)

    assert result.reached is False, f"reached should be False, got {result.reached}"
    assert result.metrics.i_low is True, f"i_low should be True, got {result.metrics.i_low}"
    assert result.metrics.delta_area == 0, f"delta_area should be 0, got {result.metrics.delta_area}"
    assert result.error is not None, "error should not be None"
    assert "planner_failed" in result.error, f"error should mention planner_failed: {result.error}"
    # No env actions should have been executed
    assert fake_env.step_count == steps_before, (
        f"env.step should NOT have been called, but step_count went "
        f"from {steps_before} to {fake_env.step_count}"
    )

    print(f"  [PASS] planner fail early return: error={result.error}")


def test_oracle_labeler_success_calls_update_occupancy() -> None:
    """Successful planner → update_occupancy called, cost > 0."""
    fake_env = FakeEnv()
    fake_perception = FakePerception()
    assert fake_perception.update_called is False

    labeler = ProgressOracleLabeler(
        env=fake_env,
        state_manager=FakeStateManager(),
        perception=fake_perception,
        planner=FakePlanner(),
        graph_updater=FakeGraphUpdater(),
    )

    f0 = make_frontier("f0", x=1.0, z=0.0)
    state = make_decision_state([f0])

    result = labeler.evaluate_frontier(state, f0)

    assert fake_perception.update_called is True, (
        "update_occupancy should have been called"
    )
    assert result.planner_cost > 0, (
        f"planner_cost should be > 0, got {result.planner_cost}"
    )
    assert result.reached is True, f"reached should be True, got {result.reached}"

    print(f"  [PASS] update_occupancy called: "
          f"cost={result.planner_cost}, reached={result.reached}")


# ===========================================================================
# Main
# ===========================================================================


def main() -> None:
    print("Module 4 Smoke Test")
    print("=" * 50)

    print("\n[1] compute_delta_area")
    test_compute_delta_area()

    print("\n[2] compute_delta_frontiers")
    test_compute_delta_frontiers()

    print("\n[3] compute_i_low")
    test_compute_i_low()

    print("\n[4] build_progress_metrics")
    test_build_progress_metrics()

    print("\n[5] compute_utilities shape")
    test_compute_utilities_shape()

    print("\n[6] utilities_to_ranking")
    test_utilities_to_ranking()

    print("\n[7] utilities_to_soft_labels")
    test_utilities_to_soft_labels()

    print("\n[8] minmax_normalize")
    test_minmax_normalize()

    print("\n[9] TrainingSampleBuilder end-to-end")
    test_sample_builder()

    print("\n[10] TrainingSampleBuilder skips <2 frontiers")
    test_sample_builder_skips_few_frontiers()

    print("\n[11] ProgressOracleLabeler — planner fail early return")
    test_oracle_labeler_planner_fail_early_return()

    print("\n[12] ProgressOracleLabeler — update_occupancy called on success")
    test_oracle_labeler_success_calls_update_occupancy()

    print("\n" + "=" * 50)
    print("All Module 4 smoke tests passed.")


if __name__ == "__main__":
    main()
