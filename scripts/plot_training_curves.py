"""
scripts/plot_training_curves.py — Module 9.9: Training Curve CLI
===================================================================

Usage:
    python scripts/plot_training_curves.py \\
        --train outputs/logs/train_metrics.jsonl \\
        --val outputs/logs/val_metrics.jsonl \\
        --out outputs/figures/training_curve.pdf
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from visualization.curve_plotter import plot_training_curves  # noqa: E402


def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot training curves")
    parser.add_argument("--train", type=str, required=True)
    parser.add_argument("--val", type=str, default=None)
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--metrics", type=str, nargs="*", default=None)
    parser.add_argument("--title", type=str, default="Training Dynamics")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = _parse_args(argv)
    plot_training_curves(
        train_jsonl=args.train,
        val_jsonl=args.val,
        output_path=args.out,
        metrics=args.metrics,
        title=args.title,
    )
    print(f"Training curve saved to {args.out}")


if __name__ == "__main__":
    main()
