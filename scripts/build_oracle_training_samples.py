#!/usr/bin/env python
"""
scripts/build_oracle_training_samples.py
==========================================

Batch-generate oracle-supervised frontier-ranking TrainingSamples
for the full GPE-Nav ranker using AI2-THOR iTHOR scenes.

Produces:
    outputs/oracle_training_samples/<split>/
        samples.pkl
        manifest.json
        failed_cases.jsonl
        run_config.json
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

# ---------------------------------------------------------------------------
# Project root
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from core.types import (  # noqa: E402
    DecisionGraph,
    FrontierFeatures,
    FrontierStatus,
)
from adapters.thor_env_adapter import ThorEnvAdapter, ThorEnvConfig  # noqa: E402
from adapters.state_manager import ThorStateManager  # noqa: E402
from perception.perception_pipeline import PerceptionPipeline  # noqa: E402
from graph.graph_update import GraphUpdater  # noqa: E402
from planner.shared_planner import SharedLocalPlanner  # noqa: E402
from labeling.oracle_labeler import (  # noqa: E402
    OracleLabelerConfig,
    ProgressOracleLabeler,
)
from labeling.sample_builder import (  # noqa: E402
    SampleBuilderConfig,
    TrainingSampleBuilder,
)
from labeling.utility import UtilityConfig  # noqa: E402
from training.sample_io import (  # noqa: E402
    load_samples_pickle,
    save_samples_pickle,
)


# ===========================================================================
# Scene ranges per split (iTHOR 120 scenes)
# ===========================================================================

SPLITS: Dict[str, Dict[str, List[Tuple[int, int]]]] = {
    "train": {
        "Kitchen":     [(1, 20)],
        "Living Room": [(201, 220)],
        "Bedroom":     [(301, 320)],
        "Bathroom":    [(401, 420)],
    },
    "val": {
        "Kitchen":     [(21, 25)],
        "Living Room": [(221, 225)],
        "Bedroom":     [(321, 325)],
        "Bathroom":    [(421, 425)],
    },
    "test": {
        "Kitchen":     [(26, 30)],
        "Living Room": [(226, 230)],
        "Bedroom":     [(326, 330)],
        "Bathroom":    [(426, 430)],
    },
}


def _expand_ranges(ranges: List[Tuple[int, int]]) -> List[int]:
    ids: List[int] = []
    for lo, hi in ranges:
        ids.extend(range(lo, hi + 1))
    return sorted(ids)


def _scene_name(room: str, number: int) -> str:
    return f"FloorPlan{number}"


# ===========================================================================
# Default target categories (standard iTHOR ObjectNav set)
# ===========================================================================

DEFAULT_TARGET_CATEGORIES = [
    "AlarmClock", "Apple", "BaseballBat", "BasketBall", "Book",
    "Bottle", "Bowl", "Box", "Bread", "Candle",
    "CD", "CellPhone", "Chair", "Cup", "DeskLamp",
    "DishSponge", "Fridge", "Kettle", "KeyChain", "Knife",
    "Ladle", "Laptop", "Microwave", "Mug", "Newspaper",
    "Pan", "Pillow", "Plate", "Pot", "PotPlant",
    "RemoteControl", "SaltShaker", "ScrubBrush", "SoapBottle", "Spatula",
    "Spoon", "Statue", "TeddyBear", "TennisRacket", "TissueBox",
    "Toaster", "ToiletPaper", "Towel", "Vase", "Watch",
    "WateringCan", "WineBottle",
]


# ===========================================================================
# CLI
# ===========================================================================


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Batch-generate oracle frontier-ranking TrainingSamples"
    )
    p.add_argument(
        "--split", choices=["train", "val", "test"], default="train",
    )
    p.add_argument("--episodes-per-scene", type=int, default=1)
    p.add_argument("--max-decisions-per-episode", type=int, default=5)
    p.add_argument("--max-frontiers-per-decision", type=int, default=3)
    p.add_argument("--max-rollout-steps", type=int, default=20)
    p.add_argument("--observation-steps", type=int, default=4)
    p.add_argument("--tau-area", type=int, default=50)
    p.add_argument(
        "--target-categories", type=str, default=None,
        help="Comma-separated list of target object types.",
    )
    p.add_argument(
        "--output-dir", type=str, default="",
        help="Defaults to outputs/oracle_training_samples/<split>.",
    )
    p.add_argument("--render-backend", choices=["default", "cloud"],
                   default="cloud")
    p.add_argument("--width", type=int, default=300)
    p.add_argument("--height", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--resume", action="store_true",
        help="Skip scenes/episodes already present in manifest.",
    )
    return p.parse_args(argv)


# ===========================================================================
# Helpers
# ===========================================================================


def _git_hash() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=_PROJECT_ROOT, text=True,
        ).strip()
    except Exception:
        return "unknown"


def _load_manifest(path: Path) -> Dict[str, Any]:
    if path.is_file():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def _save_manifest(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def _append_failed_jsonl(path: Path, record: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


# ===========================================================================
# Core sampling logic
# ===========================================================================


def _select_frontier_heuristic(
    frontiers: List[FrontierFeatures],
) -> Optional[FrontierFeatures]:
    """Simple heuristic: largest scale, tie-break nearest."""
    if not frontiers:
        return None
    best = max(
        frontiers,
        key=lambda f: (f.scale, -(f.position[0]**2 + f.position[2]**2)),
    )
    return best


def _build_scene_schedule(args: argparse.Namespace) -> List[Tuple[str, str, int]]:
    """Return [(room_type, scene_name, scene_number), ...] for the split."""
    schedule: List[Tuple[str, str, int]] = []
    split_map = SPLITS[args.split]
    for room, ranges in split_map.items():
        for num in _expand_ranges(ranges):
            schedule.append((room, _scene_name(room, num), num))
    return schedule


def _episode_already_done(
    manifest: Dict[str, Any], scene: str, ep_idx: int,
) -> bool:
    per_scene = manifest.get("per_scene", {})
    entry = per_scene.get(scene, {})
    return ep_idx < entry.get("episodes_completed", 0)


def _scene_valid_targets(
    env: ThorEnvAdapter, categories: List[str],
) -> List[str]:
    """Return the subset of *categories* present in the current scene."""
    objects = env.get_metadata().get("objects", [])
    scene_types = {
        o.get("objectType") for o in objects if o.get("objectType")
    }
    return [c for c in categories if c in scene_types]


def _is_valid_sample(sample: Any) -> bool:
    """Check that every frontier_id in the sample exists in its graph."""
    if sample is None:
        return False
    for fid in sample.frontier_ids:
        if fid not in sample.graph.frontier_nodes:
            return False
    return True


# ===========================================================================
# Main
# ===========================================================================


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)

    # --- Seed ---
    rng = random.Random(args.seed)

    # --- Output dir ---
    if args.output_dir:
        out_dir = Path(args.output_dir)
    else:
        out_dir = Path("outputs/oracle_training_samples") / args.split
    out_dir.mkdir(parents=True, exist_ok=True)

    samples_path = out_dir / "samples.pkl"
    manifest_path = out_dir / "manifest.json"
    failed_path = out_dir / "failed_cases.jsonl"
    config_path = out_dir / "run_config.json"

    # --- Targets ---
    if args.target_categories:
        target_categories = [
            t.strip() for t in args.target_categories.split(",") if t.strip()
        ]
    else:
        target_categories = list(DEFAULT_TARGET_CATEGORIES)

    # --- Resume ---
    manifest = _load_manifest(manifest_path) if args.resume else {}
    completed_scenes: Set[str] = set()
    if args.resume and "per_scene" in manifest:
        for scene, info in manifest["per_scene"].items():
            if info.get("episodes_completed", 0) >= args.episodes_per_scene:
                completed_scenes.add(scene)

    # --- Save run config ---
    run_config: Dict[str, Any] = {
        "split": args.split,
        "episodes_per_scene": args.episodes_per_scene,
        "max_decisions_per_episode": args.max_decisions_per_episode,
        "max_frontiers_per_decision": args.max_frontiers_per_decision,
        "max_rollout_steps": args.max_rollout_steps,
        "observation_steps": args.observation_steps,
        "tau_area": args.tau_area,
        "target_categories": target_categories,
        "render_backend": args.render_backend,
        "width": args.width,
        "height": args.height,
        "seed": args.seed,
        "start_time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "git_hash": _git_hash(),
    }
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(run_config, f, indent=2, ensure_ascii=False)

    # --- Scene schedule ---
    schedule = _build_scene_schedule(args)
    num_scenes_total = len(schedule)
    if args.resume and samples_path.is_file():
        all_samples: List[Any] = load_samples_pickle(samples_path)
        print(f"Resumed {len(all_samples)} existing samples from {samples_path}")
    else:
        all_samples: List[Any] = []
    if args.resume:
        num_rollout_results = int(manifest.get("num_rollout_results", 0))
        num_failed = int(manifest.get("num_failed_cases", 0))
        per_scene_summary = dict(manifest.get("per_scene", {}))
    else:
        num_rollout_results = 0
        num_failed = 0
        per_scene_summary: Dict[str, Dict[str, Any]] = {}

    # --- Persistent components (reused across scenes) ---
    env_config = ThorEnvConfig(
        render_backend=args.render_backend,
        width=args.width,
        height=args.height,
    )
    perception = PerceptionPipeline()
    graph_updater = GraphUpdater()
    planner = SharedLocalPlanner()
    state_manager = ThorStateManager()

    oracle_config = OracleLabelerConfig(
        max_rollout_steps=args.max_rollout_steps,
        observation_steps=args.observation_steps,
        tau_area=args.tau_area,
    )
    utility_config = UtilityConfig()
    sample_builder = TrainingSampleBuilder(
        SampleBuilderConfig(min_frontiers_for_ranking=2)
    )

    for room, scene_name, scene_num in schedule:
        if scene_name in completed_scenes:
            print(f"[skip] {scene_name} — already complete in manifest")
            continue

        scene_episodes_done = 0
        scene_samples = 0

        # ------------------------------------------------
        # Launch controller for this scene
        # ------------------------------------------------
        env_config.scene_name = scene_name
        try:
            env = ThorEnvAdapter(env_config)
            env.reset(scene_name)
        except Exception as exc:
            _append_failed_jsonl(failed_path, {
                "scene": scene_name, "episode_idx": -1,
                "decision_idx": -1, "stage": "env_reset",
                "error_type": type(exc).__name__,
                "error_message": str(exc),
            })
            num_failed += 1
            print(f"[FAIL] {scene_name} env reset: {exc}")
            per_scene_summary[scene_name] = {
                "episodes_completed": 0, "samples": 0, "failed": 1,
            }
            continue

        # --- Valid targets for this scene ---
        scene_valid_targets = _scene_valid_targets(env, target_categories)
        if not scene_valid_targets:
            _append_failed_jsonl(failed_path, {
                "scene": scene_name, "episode_idx": -1,
                "decision_idx": -1, "stage": "no_valid_targets",
                "error_type": "ValueError",
                "error_message": "No target categories present in scene objects.",
            })
            num_failed += 1
            per_scene_summary[scene_name] = {
                "episodes_completed": 0, "samples": 0,
                "failed": 1, "note": "no valid targets in scene",
            }
            env.stop()
            continue

        try:
            for ep_idx in range(args.episodes_per_scene):
                if args.resume and _episode_already_done(
                    manifest, scene_name, ep_idx,
                ):
                    print(f"  [skip] {scene_name} ep {ep_idx}")
                    continue

                target = rng.choice(scene_valid_targets)

                try:
                    ep_contrib = _run_one_episode(
                        env=env,
                        perception=perception,
                        graph_updater=graph_updater,
                        planner=planner,
                        state_manager=state_manager,
                        oracle_config=oracle_config,
                        utility_config=utility_config,
                        sample_builder=sample_builder,
                        scene_name=scene_name,
                        episode_idx=ep_idx,
                        target_category=target,
                        args=args,
                        rng=rng,
                        failed_path=failed_path,
                    )
                except Exception as exc:
                    traceback.print_exc()
                    _append_failed_jsonl(failed_path, {
                        "scene": scene_name,
                        "episode_idx": ep_idx,
                        "decision_idx": -1,
                        "stage": "episode",
                        "error_type": type(exc).__name__,
                        "error_message": str(exc),
                    })
                    num_failed += 1
                    continue

                if ep_contrib is None:
                    continue

                ep_samples, ep_rollouts, ep_fails = ep_contrib
                all_samples.extend(ep_samples)
                num_rollout_results += ep_rollouts
                num_failed += ep_fails
                scene_episodes_done += 1
                scene_samples += len(ep_samples)

                # Periodic save (every episode)
                save_samples_pickle(all_samples, samples_path)
                print(f"  [{scene_name} ep {ep_idx}] "
                      f"{len(ep_samples)} samples (total {len(all_samples)})")
        finally:
            env.stop()

        per_scene_summary[scene_name] = {
            "episodes_completed": scene_episodes_done,
            "samples": scene_samples,
        }

        # Update manifest
        manifest = {
            "split": args.split,
            "num_samples": len(all_samples),
            "num_rollout_results": num_rollout_results,
            "num_failed_cases": num_failed,
            "num_scenes_total": num_scenes_total,
            "num_scenes_completed": len(per_scene_summary),
            "per_scene": per_scene_summary,
            "start_time": run_config["start_time"],
            "end_time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "git_hash": _git_hash(),
        }
        _save_manifest(manifest_path, manifest)

    # Final save
    save_samples_pickle(all_samples, samples_path)
    manifest["end_time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    manifest["num_samples"] = len(all_samples)
    _save_manifest(manifest_path, manifest)

    print(f"\nDone. {len(all_samples)} samples → {samples_path}")
    print(f"Manifest → {manifest_path}")
    print(f"Failed cases → {failed_path}")
    return 0


# ===========================================================================
# One episode
# ===========================================================================


def _run_one_episode(
    env: ThorEnvAdapter,
    perception: PerceptionPipeline,
    graph_updater: GraphUpdater,
    planner: SharedLocalPlanner,
    state_manager: ThorStateManager,
    oracle_config: OracleLabelerConfig,
    utility_config: UtilityConfig,
    sample_builder: TrainingSampleBuilder,
    scene_name: str,
    episode_idx: int,
    target_category: str,
    args: argparse.Namespace,
    rng: random.Random,
    failed_path: Path,
) -> Optional[Tuple[List[Any], int, int]]:
    """
    Returns (samples, rollout_count, fail_count) or None if the episode
    couldn't start.
    """
    samples: List[Any] = []
    rollout_count = 0
    fail_count = 0

    # --- Reset ---
    env.reset(scene_name)
    # Randomize initial pose to a reachable position
    try:
        reachable = env.get_reachable_positions()
        if reachable:
            start_pose = rng.choice(reachable)
            env.teleport(start_pose)
    except Exception:
        pass  # fall through with default reset pose

    if hasattr(perception, "reset"):
        perception.reset()

    occ = perception.initialize_occupancy_map(
        scene_name, resolution=0.25, padding=1.0,
    )
    graph = DecisionGraph()
    step_index = 0
    decisions_collected = 0

    # --- Build an initial observation ---
    obs = env.step("Pass")  # safe no-op to get first observation
    step_index += 1

    while (
        decisions_collected < args.max_decisions_per_episode
        and step_index < 200
    ):
        # Perception
        occ = perception.update_occupancy(occ, obs)
        pose = env.get_pose()
        frontiers_raw = perception.detect_frontiers(occ, pose)
        active_frontiers = perception.prefilter_frontiers(
            frontiers_raw, pose, args.max_frontiers_per_decision,
        )

        # Graph
        graph_updater.update_graph(
            graph, obs, pose, active_frontiers, step_index,
        )

        active_list = [
            f for f in active_frontiers
            if f.status == FrontierStatus.ACTIVE
        ]

        if len(active_list) >= 2:
            # --- Snapshot decision state ---
            try:
                state = state_manager.snapshot(
                    graph=graph,
                    occupancy=occ,
                    frontier_set=active_list,
                    pose=pose,
                    target_category=target_category,
                    step_index=step_index,
                    scene_name=scene_name,
                    episode_id=f"{scene_name}_ep{episode_idx:03d}",
                    decision_id=decisions_collected,
                )
            except Exception as exc:
                _append_failed_jsonl(failed_path, {
                    "scene": scene_name,
                    "episode_idx": episode_idx,
                    "decision_idx": decisions_collected,
                    "stage": "snapshot",
                    "error_type": type(exc).__name__,
                    "error_message": str(exc),
                })
                fail_count += 1
                decisions_collected += 1
                step_index += 1
                continue

            # --- Oracle labeler ---
            oracle_labeler = ProgressOracleLabeler(
                env=env,
                state_manager=state_manager,
                perception=perception,
                planner=planner,
                graph_updater=graph_updater,
                config=oracle_config,
            )
            rollout_results = []
            for f in active_list[:args.max_frontiers_per_decision]:
                try:
                    rr = oracle_labeler.evaluate_frontier(state, f)
                    rollout_results.append(rr)
                    rollout_count += 1
                except Exception as exc:
                    _append_failed_jsonl(failed_path, {
                        "scene": scene_name,
                        "episode_idx": episode_idx,
                        "decision_idx": decisions_collected,
                        "frontier_id": f.frontier_id,
                        "stage": "rollout",
                        "error_type": type(exc).__name__,
                        "error_message": str(exc),
                    })
                    fail_count += 1

            # --- Build TrainingSample ---
            if rollout_results:
                try:
                    sample = sample_builder.build_sample(
                        state, rollout_results, utility_config,
                    )
                    if _is_valid_sample(sample):
                        samples.append(sample)
                except Exception as exc:
                    _append_failed_jsonl(failed_path, {
                        "scene": scene_name,
                        "episode_idx": episode_idx,
                        "decision_idx": decisions_collected,
                        "stage": "build_sample",
                        "error_type": type(exc).__name__,
                        "error_message": str(exc),
                    })
                    fail_count += 1

            decisions_collected += 1

        # --- Select frontier (heuristic) and execute ---
        selected = _select_frontier_heuristic(active_list)
        if selected is not None:
            plan_result = planner.plan_to_frontier(
                occ, pose, selected, 30,
            )
            if plan_result.reached:
                for action in plan_result.actions:
                    if step_index >= 200:
                        break
                    obs = env.step(action)
                    step_index += 1
            else:
                obs = env.step("RotateRight")
                step_index += 1
        else:
            obs = env.step("RotateRight")
            step_index += 1

    return samples, rollout_count, fail_count


# ===========================================================================
# Entry
# ===========================================================================


if __name__ == "__main__":
    raise SystemExit(main())
