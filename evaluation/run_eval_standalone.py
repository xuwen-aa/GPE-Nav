#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
evaluation/run_eval_standalone.py

Development-stage standalone evaluation loop for GPE-Nav.

Purpose
-------
This file verifies the minimum online evaluation chain before we integrate the
formal AllenAct evaluation loop:

    ThorEnvAdapter -> Agent -> action -> SuccessCriterion -> episode log

It intentionally does NOT depend on AllenAct Task/Runner/Policy abstractions.
It only depends on:

    adapters/thor_env_adapter.py
    evaluation/success_criterion.py

This script is for early debugging. Formal paper results should later use
run_eval_allenact.py / agent_task_adapter.py so GPE-Nav and baselines share the
AllenAct ObjectNav evaluation protocol.

Current agent
-------------
The default agent is a simple deterministic smoke-test policy:

    if target_visible(metadata, target):
        return "Done"
    otherwise:
        execute a fixed exploration action pattern

This is NOT GPE-Nav. It is only a placeholder to test the environment and
evaluation loop. Later, replace SmokeTestAgent with GPE-NavAgent.

Run under xvfb on headless AutoDL:

    xvfb-run -a python evaluation/run_eval_standalone.py \
        --scene FloorPlan1 \
        --target-category AlarmClock \
        --max-steps 100

Output:

    outputs/eval_standalone/{run_id}/episode_logs.jsonl
    outputs/eval_standalone/{run_id}/metrics.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional


# ---------------------------------------------------------------------------
# Project path setup
# ---------------------------------------------------------------------------

THIS_FILE = Path(__file__).resolve()
PROJECT_ROOT = THIS_FILE.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from adapters.thor_env_adapter import ThorEnvAdapter, ThorEnvConfig  # noqa: E402
from evaluation.success_criterion import (  # noqa: E402
    SuccessCriterionConfig,
    is_objectnav_success,
    target_visible,
)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class StepRecord:
    step: int
    action: str
    pose: Dict[str, float]
    last_action_success: bool
    error_message: str
    target_visible: bool


@dataclass
class EpisodeResult:
    scene_name: str
    target_category: str
    success: bool
    final_action: str
    steps: int
    path_length: float
    num_failed_actions: int
    stop_reason: str
    step_records: List[StepRecord]


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def pose_to_dict(pose) -> Dict[str, float]:
    return {
        "x": float(pose.x),
        "y": float(pose.y),
        "z": float(pose.z),
        "rotation_y": float(pose.rotation_y),
        "horizon": float(pose.horizon),
    }


def planar_distance(p1, p2) -> float:
    return math.hypot(float(p1.x) - float(p2.x), float(p1.z) - float(p2.z))


def compute_path_length(poses: List) -> float:
    if len(poses) < 2:
        return 0.0
    return float(sum(planar_distance(a, b) for a, b in zip(poses[:-1], poses[1:])))


def make_run_id(prefix: str = "standalone") -> str:
    return f"{prefix}_{time.strftime('%Y%m%d_%H%M%S')}"


# ---------------------------------------------------------------------------
# Placeholder agent
# ---------------------------------------------------------------------------

class SmokeTestAgent:
    """Minimal deterministic placeholder agent.

    This is not GPE-Nav. It is only used to test the standalone evaluation loop.

    Policy:
      1. If target is visible, output Done.
      2. Otherwise, follow a simple deterministic pattern:
         RotateRight, RotateRight, RotateRight, RotateRight, MoveAhead, ...
      3. If the previous action failed, rotate instead of moving.
    """

    def __init__(self, target_category: str, success_config: SuccessCriterionConfig):
        self.target_category = target_category
        self.success_config = success_config
        self.step_idx = 0
        self.pattern = [
            "RotateRight",
            "RotateRight",
            "RotateRight",
            "RotateRight",
            "MoveAhead",
        ]

    def reset(self) -> None:
        self.step_idx = 0

    def act(self, metadata: dict, previous_action_success: bool = True) -> str:
        if target_visible(metadata, self.target_category, self.success_config):
            return "Done"

        if not previous_action_success:
            return "RotateRight"

        action = self.pattern[self.step_idx % len(self.pattern)]
        self.step_idx += 1
        return action


# ---------------------------------------------------------------------------
# Evaluation loop
# ---------------------------------------------------------------------------

def run_episode(
    env: ThorEnvAdapter,
    scene_name: str,
    target_category: str,
    max_steps: int,
    success_config: SuccessCriterionConfig,
) -> EpisodeResult:
    obs = env.reset(scene_name)
    agent = SmokeTestAgent(target_category=target_category, success_config=success_config)
    agent.reset()

    poses = [env.get_pose()]
    step_records: List[StepRecord] = []
    previous_action_success = True

    final_action = ""
    stop_reason = "max_steps_reached"

    for step in range(max_steps):
        metadata = env.get_metadata()
        action = agent.act(metadata, previous_action_success=previous_action_success)
        final_action = action

        if action in success_config.done_actions:
            success = is_objectnav_success(
                metadata=metadata,
                target_category=target_category,
                action_taken=action,
                config=success_config,
            )
            stop_reason = "agent_done"
            step_records.append(
                StepRecord(
                    step=step,
                    action=action,
                    pose=pose_to_dict(env.get_pose()),
                    last_action_success=True,
                    error_message="",
                    target_visible=target_visible(metadata, target_category, success_config),
                )
            )
            return EpisodeResult(
                scene_name=scene_name,
                target_category=target_category,
                success=success,
                final_action=final_action,
                steps=step,
                path_length=compute_path_length(poses),
                num_failed_actions=sum(not r.last_action_success for r in step_records),
                stop_reason=stop_reason,
                step_records=step_records,
            )

        obs = env.step(action)
        pose = env.get_pose()
        poses.append(pose)

        previous_action_success = env.last_action_success()

        step_records.append(
            StepRecord(
                step=step,
                action=action,
                pose=pose_to_dict(pose),
                last_action_success=previous_action_success,
                error_message=env.last_error_message(),
                target_visible=target_visible(env.get_metadata(), target_category, success_config),
            )
        )

    # If max steps reached, success should be false because no stop signal was issued.
    return EpisodeResult(
        scene_name=scene_name,
        target_category=target_category,
        success=False,
        final_action=final_action,
        steps=max_steps,
        path_length=compute_path_length(poses),
        num_failed_actions=sum(not r.last_action_success for r in step_records),
        stop_reason=stop_reason,
        step_records=step_records,
    )


def summarize(results: List[EpisodeResult]) -> Dict[str, float]:
    if not results:
        return {
            "num_episodes": 0,
            "success_rate": 0.0,
            "avg_steps": 0.0,
            "avg_path_length": 0.0,
            "avg_failed_actions": 0.0,
        }

    n = len(results)
    return {
        "num_episodes": n,
        "success_rate": sum(r.success for r in results) / n,
        "avg_steps": sum(r.steps for r in results) / n,
        "avg_path_length": sum(r.path_length for r in results) / n,
        "avg_failed_actions": sum(r.num_failed_actions for r in results) / n,
    }


def write_results(results: List[EpisodeResult], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    episode_log_path = output_dir / "episode_logs.jsonl"
    with episode_log_path.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")

    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(
        json.dumps(summarize(results), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"Episode logs written to: {episode_log_path}")
    print(f"Metrics written to:      {metrics_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument("--scene", default="FloorPlan1", help="AI2-THOR scene name.")
    parser.add_argument("--target-category", default="AlarmClock", help="Target objectType.")
    parser.add_argument("--num-episodes", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=100)

    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--run-id", default=None)

    parser.add_argument("--grid-size", type=float, default=0.25)
    parser.add_argument("--visibility-distance", type=float, default=1.5)
    parser.add_argument("--width", type=int, default=300)
    parser.add_argument("--height", type=int, default=300)

    parser.add_argument(
        "--visibility-rule",
        default="ai2thor_visible_flag",
        choices=["ai2thor_visible_flag", "distance_only"],
        help="Must match evaluation.success_criterion.SuccessCriterionConfig.",
    )
    parser.add_argument("--distance-threshold", type=float, default=1.5)

    return parser.parse_args()


def main() -> int:
    args = parse_args()

    run_id = args.run_id or make_run_id()
    output_dir = Path(args.output_dir) if args.output_dir else (
        PROJECT_ROOT / "outputs" / "eval_standalone" / run_id
    )

    success_config = SuccessCriterionConfig(
        distance_threshold=args.distance_threshold,
        visibility_rule=args.visibility_rule,
    )

    env_config = ThorEnvConfig(
        scene_name=args.scene,
        grid_size=args.grid_size,
        visibility_distance=args.visibility_distance,
        width=args.width,
        height=args.height,
        render_depth_image=True,
        render_instance_segmentation=True,
        render_object_image=True,
        movement_gaussian_sigma=0.0,
        rotate_gaussian_sigma=0.0,
        snap_to_grid=True,
    )

    env = ThorEnvAdapter(env_config)
    results: List[EpisodeResult] = []

    try:
        for ep in range(args.num_episodes):
            print("=" * 80)
            print(f"Episode {ep + 1}/{args.num_episodes}")
            print(f"Scene: {args.scene}, Target: {args.target_category}")

            result = run_episode(
                env=env,
                scene_name=args.scene,
                target_category=args.target_category,
                max_steps=args.max_steps,
                success_config=success_config,
            )
            results.append(result)

            print(
                f"success={result.success}, "
                f"steps={result.steps}, "
                f"path_length={result.path_length:.3f}, "
                f"failed_actions={result.num_failed_actions}, "
                f"stop_reason={result.stop_reason}"
            )

    finally:
        env.stop()

    write_results(results, output_dir)
    print(json.dumps(summarize(results), indent=2, ensure_ascii=False))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
