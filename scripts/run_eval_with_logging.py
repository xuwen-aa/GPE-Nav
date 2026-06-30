"""
scripts/run_eval_with_logging.py — Module 9.8: Evaluation + Logging Wrapper
==============================================================================

Runs evaluation episodes with ``EpisodeRecorder`` trace logging.

Usage (demo mode — synthetic traces, no AI2-THOR):
    python scripts/run_eval_with_logging.py --demo --episodes 3

Usage (real evaluation):
    python scripts/run_eval_with_logging.py \\
        --scene FloorPlan1 --episodes 5 --target AlarmClock \\
        --overwrite
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

# Project-root guard
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


# ---------------------------------------------------------------------------
# Try importing real inference modules
# ---------------------------------------------------------------------------
_HAS_REAL_AGENT = False
try:
    from inference.online_agent import GPENavOnlineAgent  # noqa: F401
    _HAS_REAL_AGENT = True
except ImportError:
    pass

from experiment_logging.episode_recorder import (  # noqa: E402
    EpisodeRecorder,
    save_trace_json,
)
from experiment_logging.training_logger import append_jsonl  # noqa: E402
from experiment_logging.result_summarizer import (  # noqa: E402
    summarize_episode_records,
    save_summary_json,
)


def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run evaluation with episode trace logging"
    )
    parser.add_argument("--scene", type=str, default="FloorPlan1")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--target", type=str, default="AlarmClock")
    parser.add_argument("--out-dir", type=str, default="outputs/eval")
    parser.add_argument(
        "--demo", action="store_true",
        help="Generate synthetic demo traces (no AI2-THOR required).",
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Overwrite episodes.jsonl if it already exists.",
    )
    return parser.parse_args(argv)


def _build_demo_episode(
    ep_id: str, scene: str, target: str,
) -> Dict[str, Any]:
    """Generate one synthetic trace for smoke-testing the logging pipeline."""
    recorder = EpisodeRecorder(
        episode_id=ep_id,
        scene=scene,
        target_category=target,
    )
    for step in range(10):
        recorder.record_pose(
            step,
            type("Pose", (), {
                "x": float(step) * 0.1,
                "y": 0.9,
                "z": 0.0,
                "rotation_y": 0.0,
                "horizon": 0.0,
            })(),
        )
    recorder.record_decision(
        step=5,
        selected_frontier="f0",
        scores={"f0": 0.8, "f1": 0.3},
        frontiers=[
            type("F", (), {
                "frontier_id": "f0",
                "position": [1.0, 0.9, 0.0],
                "status": "active",
            })(),
        ],
        target_visible=True,
    )
    trace = recorder.finalize(
        success=True, spl=0.75, steps=10,
        path_length=1.0, stop_reason="success",
    )
    return {
        "episode_id": ep_id,
        "success": True,
        "spl": 0.75,
        "steps": 10,
        "path_length": 1.0,
        "stop_reason": "success",
        "failed_actions": 0,
        "_trace": trace,
    }


def main(argv: Optional[List[str]] = None) -> None:
    args = _parse_args(argv)

    out_dir = Path(args.out_dir)
    episodes_jsonl = out_dir / "episodes.jsonl"

    # --- Guard: refuse to append to an existing episodes.jsonl ---
    if episodes_jsonl.exists() and not args.overwrite:
        print(
            f"ERROR: {episodes_jsonl} already exists.\n"
            "Use --overwrite to replace it, or choose a different --out-dir.",
            file=sys.stderr,
        )
        sys.exit(1)

    if args.overwrite and episodes_jsonl.exists():
        episodes_jsonl.unlink()

    # --- Mode dispatch ---
    use_real = _HAS_REAL_AGENT and not args.demo
    if args.demo:
        pass  # demo path
    elif not use_real:
        print(
            "ERROR: inference.online_agent not importable and --demo not set.\n"
            "Use --demo for synthetic traces, or wire AI2-THOR to enable "
            "real evaluation.",
            file=sys.stderr,
        )
        sys.exit(1)

    traces_dir = out_dir / "traces"
    traces_dir.mkdir(parents=True, exist_ok=True)

    episode_records: List[Dict[str, Any]] = []

    for ep_idx in range(args.episodes):
        ep_id = f"ep_{ep_idx:03d}"

        if use_real:
            print(f"  [{ep_id}] real evaluation", file=sys.stderr)
            # TODO: instantiate real env, perception, planner, policy,
            #       then call agent.run_episode(...) with EpisodeRecorder
            #       hooks.  Replace the lines below with that wiring.
            raise NotImplementedError(
                "Real evaluation is not yet wired.  "
                "Use --demo for synthetic traces."
            )
        else:
            rec = _build_demo_episode(ep_id, args.scene, args.target)
            trace = rec.pop("_trace")
            trace_path = traces_dir / f"{ep_id}.json"
            save_trace_json(trace, trace_path)
            episode_records.append(rec)

    # Write one JSONL line per episode (not a summary line)
    for record in episode_records:
        append_jsonl(episodes_jsonl, record)

    # Summarize
    summary = summarize_episode_records(episode_records)
    save_summary_json(summary, out_dir / "summary.json")
    print(f"Saved {len(episode_records)} traces to {traces_dir}")
    print(f"Summary: {json.dumps(summary, indent=2)}")
    print("Done.")


if __name__ == "__main__":
    main()
