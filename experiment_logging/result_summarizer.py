"""
experiment_logging/result_summarizer.py — Module 9.3: Result Summarizer
==========================================================================

Aggregates per-episode JSON records into summary statistics,
group-by-key tables, and CSV exports.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List


# =============================================================================
# Summarize
# =============================================================================


def summarize_episode_records(
    records: List[Dict[str, Any]],
) -> Dict[str, float]:
    """Aggregate a list of per-episode dicts into summary stats.

    Handles missing fields gracefully (defaults to 0 / False).
    """
    N = len(records)
    if N == 0:
        return {
            "num_episodes": 0,
            "success_rate": 0.0,
            "avg_spl": 0.0,
            "avg_steps": 0.0,
            "avg_path_length": 0.0,
            "avg_failed_actions": 0.0,
        }

    successes = sum(1 for r in records if r.get("success", False))
    return {
        "num_episodes": N,
        "success_rate": successes / N,
        "avg_spl": sum(r.get("spl", 0.0) for r in records) / N,
        "avg_steps": sum(r.get("steps", 0) for r in records) / N,
        "avg_path_length": sum(r.get("path_length", 0.0) for r in records) / N,
        "avg_failed_actions": sum(
            r.get("failed_actions", 0) for r in records
        ) / N,
    }


# =============================================================================
# Group-by helpers
# =============================================================================


def group_by_key(
    records: List[Dict[str, Any]], key: str
) -> Dict[str, List[Dict[str, Any]]]:
    """Partition records by the value of *key*.  Missing key → ``"unknown"``."""
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for r in records:
        val = str(r.get(key, "unknown"))
        groups.setdefault(val, []).append(r)
    return groups


def summarize_by_key(
    records: List[Dict[str, Any]], key: str
) -> Dict[str, Dict[str, float]]:
    """Group by *key* and compute per-group summary stats."""
    groups = group_by_key(records, key)
    return {k: summarize_episode_records(v) for k, v in groups.items()}


# =============================================================================
# Persistence
# =============================================================================


def save_summary_json(summary: Dict[str, Any], path: str | Path) -> None:
    """Save a summary dict as JSON (auto-creates parent dirs)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)


def save_summary_csv(
    summary_by_key: Dict[str, Dict[str, float]],
    path: str | Path,
) -> None:
    """Save per-key summaries as a CSV (auto-creates parent dirs).

    The first column is the key name; remaining columns are metrics.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # Collect all metric names
    metric_names: List[str] = []
    for stats in summary_by_key.values():
        for m in stats:
            if m not in metric_names:
                metric_names.append(m)

    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["key"] + metric_names)
        for key, stats in sorted(summary_by_key.items()):
            row = [key] + [stats.get(m, 0.0) for m in metric_names]
            writer.writerow(row)
