"""
Smoke test for Module 7: Online Inference & Evaluation
=======================================================

Uses fake env / perception / planner — no AI2-THOR required.

Validates:
  1. RankerPolicy.select_frontier — returns a frontier id.
  2. Empty frontier → selected_frontier_id=None.
  3. EpisodeMetrics summarize.
  4. GPENavOnlineAgent.run_episode — completes, returns metrics.
  5. GPENavEvaluator.evaluate — multi-episode run.
  6. save_evaluation_results — JSON written.
  7. Planner failure does not crash agent.
  8. Checkpoint save → load roundtrip.

Run:
    python inference/smoke_test_module7.py
    python -m inference.smoke_test_module7
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import torch

from core.types import (  # noqa: E402
    AffiliationEdge,
    DecisionGraph,
    DecisionNode,
    FrontierFeatures,
    FrontierStatus,
    Observation,
    OccupancyMap,
    Pose,
)
from models.frontier_ranker import (  # noqa: E402
    GoalConditionedFrontierRanker,
)
from inference.ranker_policy import (  # noqa: E402
    RankerPolicy,
    RankerPolicyConfig,
)
from inference.online_agent import (  # noqa: E402
    GPENavOnlineAgent,
    OnlineAgentConfig,
)
from inference.checkpoint_loader import (  # noqa: E402
    CheckpointLoadConfig,
    load_frontier_ranker_from_checkpoint,
)
from evaluation.episode_metrics import (  # noqa: E402
    EpisodeMetrics,
    summarize_episodes,
)
from evaluation.evaluator import (  # noqa: E402
    EpisodeSpec,
    GPENavEvaluator,
    save_evaluation_results,
)


# ===========================================================================
# Fake components
# ===========================================================================


class FakeEnv:
    """Minimal env: MoveAhead / RotateRight / Done, visibility trigger."""

    def __init__(self) -> None:
        self.x = 0.0
        self.y = 0.9
        self.z = 0.0
        self.rotation_y = 0.0
        self.horizon = 0.0
        self._move_count = 0
        self._step_count = 0

    def reset(self, scene_name: str) -> Observation:
        self.x, self.y, self.z = 0.0, 0.9, 0.0
        self.rotation_y, self.horizon = 0.0, 0.0
        self._move_count = 0
        self._step_count = 0
        return self._make_obs()

    def step(self, action: str, **kwargs) -> Observation:
        self._step_count += 1
        if action == "MoveAhead":
            self.z += 0.25
            self._move_count += 1
        elif action == "RotateRight":
            self.rotation_y = (self.rotation_y + 90.0) % 360.0
        elif action == "RotateLeft":
            self.rotation_y = (self.rotation_y - 90.0) % 360.0
        elif action in ("Done",):
            pass
        return self._make_obs()

    def get_pose(self) -> Pose:
        return Pose(x=self.x, y=self.y, z=self.z,
                    rotation_y=self.rotation_y, horizon=self.horizon)

    def get_metadata(self) -> dict:
        return self._build_metadata()

    def _make_obs(self) -> Observation:
        return Observation(
            rgb=np.zeros((64, 64, 3), dtype=np.uint8),
            depth=np.ones((64, 64), dtype=np.float32) * 3.0,
            pose=self.get_pose(),
            step_index=self._step_count,
            raw_metadata=self._build_metadata(),
        )

    def _build_metadata(self) -> dict:
        # Target becomes visible after 3 MoveAhead steps
        target_visible = self._move_count >= 3
        return {
            "agent": {"position": {"x": self.x, "y": self.y, "z": self.z}},
            "objects": [
                {"objectType": "AlarmClock",
                 "visible": target_visible,
                 "position": {"x": 0.0, "y": 0.5, "z": 1.0}},
            ],
        }


class FakePlannerSuccess:
    """Planner that always succeeds."""
    def plan_to_frontier(self, occupancy, pose, frontier, max_steps):
        return _PlanResult(reached=True, actions=["MoveAhead"], cost=1)


class FakePlannerFail:
    """Planner that always fails."""
    def plan_to_frontier(self, occupancy, pose, frontier, max_steps):
        return _PlanResult(reached=False, actions=[], cost=0,
                           error="no_path")


class _PlanResult:
    def __init__(self, reached: bool, actions: List[str], cost: float,
                 error: str = ""):
        self.reached = reached
        self.actions = actions
        self.cost = cost
        self.error = error


class FakePerception:
    """Returns 2 fixed active frontiers; after several detections, returns 0."""

    def __init__(self) -> None:
        self.detect_count = 0
        self._occ: Optional[OccupancyMap] = None

    def reset(self) -> None:
        self.detect_count = 0

    def initialize_occupancy_map(self, scene_name, resolution, padding):
        grid = np.zeros((40, 40), dtype=np.int8)
        self._occ = OccupancyMap(
            grid=grid, resolution=float(resolution), origin=(-5.0, -5.0),
            scene_id=scene_name, padding=float(padding), fixed_size=True,
        )
        return self._occ

    def initialize_occupancy(self, scene_name, resolution, padding):
        return self.initialize_occupancy_map(scene_name, resolution, padding)

    def update_occupancy(self, occupancy, obs):
        return occupancy

    def detect_frontiers(self, occupancy, pose):
        self.detect_count += 1
        # After many detections, return empty to test fallback
        if self.detect_count > 30:
            return []
        return [
            FrontierFeatures(
                frontier_id="f0",
                position=np.array([1.0, 0.9, 0.0], dtype=np.float32),
                normal=np.array([1.0, 0.0], dtype=np.float32),
                scale=3.0,
                visual_feature=np.zeros(128, dtype=np.float32),
                semantic_feature=np.zeros(32, dtype=np.float32),
                status=FrontierStatus.ACTIVE,
            ),
            FrontierFeatures(
                frontier_id="f1",
                position=np.array([0.0, 0.9, 2.0], dtype=np.float32),
                normal=np.array([0.0, 1.0], dtype=np.float32),
                scale=1.5,
                visual_feature=np.ones(128, dtype=np.float32) * 0.2,
                semantic_feature=np.zeros(32, dtype=np.float32),
                status=FrontierStatus.ACTIVE,
            ),
        ]

    def prefilter_frontiers(self, frontiers, pose, k_max):
        return frontiers[:k_max]


class FakeGraphUpdater:
    """Minimal graph updater that adds a decision node."""

    def update_graph(self, graph, obs, pose, frontiers, step_index):
        nid = f"d_{step_index}"
        if nid not in graph.decision_nodes:
            node = DecisionNode(
                node_id=nid,
                pose=pose,
                pano_feature=np.zeros(128, dtype=np.float32),
                num_new_frontiers=len(frontiers),
                step_index=step_index,
            )
            graph.decision_nodes[nid] = node
            for f in frontiers:
                graph.frontier_nodes[f.frontier_id] = f
                graph.affiliation_edges.append(
                    AffiliationEdge(
                        decision_id=nid, frontier_id=f.frontier_id,
                        relative_pose=(0.0, 0.0, 0.0),
                    )
                )
            graph.metadata["last_decision_node_id"] = nid
        return graph

    def mark_low_utility(self, **kwargs):
        pass  # no-op stub


# ===========================================================================
# Helpers
# ===========================================================================


def _make_graph_with_frontiers() -> DecisionGraph:
    """Small graph with 1 decision node + 2 frontiers for RankerPolicy test."""
    graph = DecisionGraph()
    pose = Pose(x=0.0, y=0.9, z=0.0, rotation_y=0.0, horizon=0.0)
    node = DecisionNode(
        node_id="d0", pose=pose,
        pano_feature=np.zeros(128, dtype=np.float32),
        num_new_frontiers=2, step_index=0,
    )
    graph.decision_nodes["d0"] = node
    for fid, sx, sz in [("f0", 1.0, 0.0), ("f1", 0.0, 2.0)]:
        f = FrontierFeatures(
            frontier_id=fid,
            position=np.array([sx, 0.9, sz], dtype=np.float32),
            normal=np.array([0.0, 1.0], dtype=np.float32),
            scale=2.0,
            visual_feature=np.zeros(128, dtype=np.float32),
            semantic_feature=np.zeros(32, dtype=np.float32),
            status=FrontierStatus.ACTIVE,
        )
        graph.frontier_nodes[fid] = f
        graph.affiliation_edges.append(
            AffiliationEdge(decision_id="d0", frontier_id=fid,
                            relative_pose=(0.0, 0.0, 0.0))
        )
    graph.metadata["last_decision_node_id"] = "d0"
    return graph


# ===========================================================================
# Tests
# ===========================================================================


def test_ranker_policy_selection() -> None:
    """RankerPolicy returns a valid frontier id from 2 candidates."""
    graph = _make_graph_with_frontiers()
    model = GoalConditionedFrontierRanker()
    policy = RankerPolicy(
        model, config=RankerPolicyConfig(device="cpu"),
    )
    sel = policy.select_frontier(graph, ["f0", "f1"], "AlarmClock")
    assert sel.selected_frontier_id in ("f0", "f1"), (
        f"Expected f0 or f1, got {sel.selected_frontier_id}"
    )
    assert len(sel.scores) == 2
    assert sel.reason == "max_score"
    print(f"  [PASS] RankerPolicy: selected={sel.selected_frontier_id}")


def test_ranker_policy_empty_frontiers() -> None:
    """Empty frontier list returns None when allow_empty=True."""
    graph = _make_graph_with_frontiers()
    model = GoalConditionedFrontierRanker()
    policy = RankerPolicy(
        model, config=RankerPolicyConfig(device="cpu", allow_empty=True),
    )
    sel = policy.select_frontier(graph, [], "AlarmClock")
    assert sel.selected_frontier_id is None
    assert sel.reason == "no_frontiers"
    print("  [PASS] empty frontier → None")


def test_ranker_policy_empty_raises() -> None:
    """Empty frontier raises ValueError when allow_empty=False."""
    graph = _make_graph_with_frontiers()
    model = GoalConditionedFrontierRanker()
    policy = RankerPolicy(
        model, config=RankerPolicyConfig(device="cpu", allow_empty=False),
    )
    try:
        policy.select_frontier(graph, [], "AlarmClock")
        assert False, "Should have raised ValueError"
    except ValueError:
        pass
    print("  [PASS] allow_empty=False raises ValueError")


def test_episode_metrics_summarize() -> None:
    """summarize_episodes produces correct aggregates."""
    m1 = EpisodeMetrics(success=True, spl=0.8, steps=10,
                         path_length=5.0, failed_actions=1)
    m2 = EpisodeMetrics(success=False, spl=0.0, steps=20,
                         path_length=8.0, failed_actions=3)
    s = summarize_episodes([m1, m2])
    assert s["num_episodes"] == 2
    assert s["success_rate"] == 0.5
    assert abs(s["avg_spl"] - 0.4) < 1e-9
    assert s["avg_steps"] == 15.0
    assert s["avg_failed_actions"] == 2.0

    # Empty
    s0 = summarize_episodes([])
    assert s0["num_episodes"] == 0
    assert s0["success_rate"] == 0.0
    print("  [PASS] summarize_episodes")


def test_agent_run_episode() -> None:
    """Agent completes one episode and returns EpisodeMetrics."""
    env = FakeEnv()
    perception = FakePerception()
    graph_updater = FakeGraphUpdater()
    planner = FakePlannerSuccess()
    model = GoalConditionedFrontierRanker()
    policy = RankerPolicy(model, config=RankerPolicyConfig(device="cpu"))

    agent = GPENavOnlineAgent(
        env=env,
        perception=perception,
        graph_updater=graph_updater,
        planner=planner,
        policy=policy,
        config=OnlineAgentConfig(max_steps=50, stop_on_success=True),
    )
    metrics = agent.run_episode("test_scene", "ep0", "AlarmClock")
    assert isinstance(metrics, EpisodeMetrics)
    assert metrics.scene_name == "test_scene"
    assert metrics.episode_id == "ep0"
    assert metrics.steps > 0
    # With FakePlannerSuccess returning MoveAhead, after 3+ decisions
    # FakeEnv marks target visible and agent should succeed.
    assert metrics.success is True, (
        f"Expected success=True, got {metrics.success}, "
        f"stop_reason={metrics.stop_reason}"
    )
    assert metrics.stop_reason == "success", (
        f"Expected stop_reason='success', got {metrics.stop_reason}"
    )
    print(f"  [PASS] agent.run_episode: steps={metrics.steps}, "
          f"success={metrics.success}, stop={metrics.stop_reason}")


def test_agent_planner_failure_no_crash() -> None:
    """Agent handles planner failure without crashing."""
    env = FakeEnv()
    perception = FakePerception()
    graph_updater = FakeGraphUpdater()
    planner = FakePlannerFail()
    model = GoalConditionedFrontierRanker()
    policy = RankerPolicy(model, config=RankerPolicyConfig(device="cpu"))

    agent = GPENavOnlineAgent(
        env=env,
        perception=perception,
        graph_updater=graph_updater,
        planner=planner,
        policy=policy,
        config=OnlineAgentConfig(max_steps=30, stop_on_success=True),
    )
    metrics = agent.run_episode("test_scene", "ep_fail", "AlarmClock")
    assert isinstance(metrics, EpisodeMetrics)
    assert metrics.failed_actions > 0
    # Planner failure: agent cannot reach frontier → no success expected
    assert metrics.success is False
    print(f"  [PASS] planner failure handled: "
          f"failed_actions={metrics.failed_actions}, "
          f"success={metrics.success}, stop={metrics.stop_reason}")


def test_evaluator() -> None:
    """GPENavEvaluator runs multiple episodes."""
    env = FakeEnv()
    perception = FakePerception()
    graph_updater = FakeGraphUpdater()
    planner = FakePlannerSuccess()
    model = GoalConditionedFrontierRanker()
    policy = RankerPolicy(model, config=RankerPolicyConfig(device="cpu"))

    agent = GPENavOnlineAgent(
        env=env, perception=perception,
        graph_updater=graph_updater, planner=planner, policy=policy,
        config=OnlineAgentConfig(max_steps=30, stop_on_success=True),
    )
    evaluator = GPENavEvaluator(agent)
    episodes = [
        EpisodeSpec("test_scene", "ep0", "AlarmClock"),
        EpisodeSpec("test_scene", "ep1", "AlarmClock"),
    ]
    result = evaluator.evaluate(episodes)
    assert "summary" in result
    assert "episodes" in result
    assert len(result["episodes"]) == 2
    print(f"  [PASS] evaluator: {result['summary']['num_episodes']} episodes")


def test_save_evaluation_results() -> None:
    """save_evaluation_results writes valid JSON."""
    results = {"summary": {"success_rate": 0.5}, "episodes": []}
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "results.json"
        save_evaluation_results(results, p)
        assert p.is_file()
        raw = p.read_text()
        assert "success_rate" in raw
    print("  [PASS] save_evaluation_results")


def test_checkpoint_roundtrip() -> None:
    """Save a model checkpoint, then load it back."""
    model = GoalConditionedFrontierRanker()
    # Save
    with tempfile.TemporaryDirectory() as td:
        ckpt_path = Path(td) / "test_model.pt"
        torch.save({"model_state_dict": model.state_dict()}, str(ckpt_path))

        # Load
        config = CheckpointLoadConfig(
            checkpoint_path=str(ckpt_path), device="cpu",
        )
        loaded = load_frontier_ranker_from_checkpoint(config)
        assert isinstance(loaded, GoalConditionedFrontierRanker)
    print("  [PASS] checkpoint save → load roundtrip")


# ===========================================================================
# Main
# ===========================================================================


def main() -> None:
    print("Module 7 Smoke Test")
    print("=" * 50)

    print("\n[1] RankerPolicy selection")
    test_ranker_policy_selection()

    print("\n[2] Empty frontier → None")
    test_ranker_policy_empty_frontiers()

    print("\n[3] Empty frontier raises (allow_empty=False)")
    test_ranker_policy_empty_raises()

    print("\n[4] EpisodeMetrics summarize")
    test_episode_metrics_summarize()

    print("\n[5] Agent run_episode")
    test_agent_run_episode()

    print("\n[6] Agent planner failure")
    test_agent_planner_failure_no_crash()

    print("\n[7] GPENavEvaluator")
    test_evaluator()

    print("\n[8] save_evaluation_results")
    test_save_evaluation_results()

    print("\n[9] Checkpoint roundtrip")
    test_checkpoint_roundtrip()

    print("\n" + "=" * 50)
    print("All Module 7 smoke tests passed.")


if __name__ == "__main__":
    main()
