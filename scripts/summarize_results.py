"""
scripts/summarize_results.py — Module 9.11: Result Summary CLI
=================================================================

Usage:
    python scripts/summarize_results.py \\
        --episodes outputs/eval/episodes.jsonl \\
        --out-json outputs/eval/summary.json \\
        --per-room outputs/eval/per_room_summary.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from experiment_logging.training_logger import read_jsonl  # noqa: E402
from experiment_logging.result_summarizer import (  # noqa: E402
    save_summary_csv,
    save_summary_json,
    summarize_by_key,
    summarize_episode_records,
)


def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize evaluation results")
    parser.add_argument("--episodes", type=str, required=True)
    parser.add_argument("--out-json", type=str, default=None)
    parser.add_argument("--per-room", type=str, default=None)
    parser.add_argument("--group-by", type=str, default="scene")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = _parse_args(argv)

    records = read_jsonl(args.episodes)
    if not records:
        print("No records found.", file=sys.stderr)
        return

    summary = summarize_episode_records(records)
    print(f"Summary ({len(records)} episodes):")
    for k, v in summary.items():
        print(f"  {k}: {v}")

    if args.out_json:
        save_summary_json(summary, args.out_json)
        print(f"Saved summary JSON to {args.out_json}")

    if args.per_room:
        per_key = summarize_by_key(records, args.group_by)
        save_summary_csv(per_key, args.per_room)
        print(f"Saved per-{args.group_by} CSV to {args.per_room}")


if __name__ == "__main__":
    main()
