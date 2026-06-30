"""
scripts/make_case_study.py — Module 9.10: Case Study CLI
=============================================================

Usage:
    python scripts/make_case_study.py \\
        --trace outputs/traces/example_trace.json \\
        --out outputs/case_studies/case_001/case_study_compact.pdf \\
        --keyframes frame1.png frame2.png frame3.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from visualization.case_study_builder import (  # noqa: E402
    build_case_study_figure,
    CaseStudyConfig,
)


def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build case-study figure")
    parser.add_argument("--trace", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--keyframes", type=str, nargs="*", default=None)
    parser.add_argument("--title", type=str, default="")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = _parse_args(argv)
    build_case_study_figure(
        trace_json=args.trace,
        output_path=args.out,
        keyframe_paths=args.keyframes,
        config=CaseStudyConfig(title=args.title),
    )
    print(f"Case study saved to {args.out}")


if __name__ == "__main__":
    main()
