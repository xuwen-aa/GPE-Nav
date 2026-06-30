"""
visualization/curve_plotter.py — Module 9.5: Training Curve & Eval Bar Plots
===============================================================================

Plots training curves from JSONL logs and evaluation bar charts from
summary dicts.  Uses matplotlib only.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiment_logging.training_logger import read_jsonl


# =============================================================================
# Training curves
# =============================================================================


def plot_training_curves(
    train_jsonl: str | Path,
    output_path: str | Path,
    val_jsonl: Optional[str | Path] = None,
    metrics: Optional[List[str]] = None,
    title: str = "Training Dynamics",
) -> None:
    """Plot training (and optionally validation) curves from JSONL logs.

    Args:
        train_jsonl: Path to training metrics JSONL.
        output_path: Output ``.png`` or ``.pdf`` path.
        val_jsonl: Optional validation metrics JSONL.
        metrics: Metric keys to plot (default: train_loss, val_loss, val_acc1).
        title: Figure title.
    """
    if metrics is None:
        metrics = ["train_loss", "val_loss", "val_acc1"]

    train_records = read_jsonl(train_jsonl)
    val_records = read_jsonl(val_jsonl) if val_jsonl else []

    # Merge by epoch for cleaner plotting
    fig, ax = plt.subplots(figsize=(6, 4), dpi=150)

    x_axis = "epoch"
    for metric in metrics:
        # Try train records first
        vals = [r.get(metric) for r in train_records]
        epochs = [r.get(x_axis, i) for i, r in enumerate(train_records)]
        clean = [(e, v) for e, v in zip(epochs, vals) if v is not None]
        if clean:
            ex, ev = zip(*clean)
            ax.plot(ex, ev, marker=".", markersize=3, linewidth=1.0,
                    label=metric)

        # Try val records (label with val_ prefix when both train and val exist)
        vals_v = [r.get(metric) for r in val_records]
        epochs_v = [r.get(x_axis, i) for i, r in enumerate(val_records)]
        clean_v = [(e, v) for e, v in zip(epochs_v, vals_v) if v is not None]
        if clean_v:
            ex_v, ev_v = zip(*clean_v)
            if train_records:
                val_label = (
                    metric if metric.startswith("val_")
                    else f"val_{metric}"
                )
            else:
                val_label = metric
            ax.plot(ex_v, ev_v, marker=".", markersize=3, linewidth=1.0,
                    label=val_label)

    ax.set_xlabel(x_axis)
    ax.set_ylabel("loss / accuracy")
    ax.set_title(title)
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(output_path), dpi=150, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# Evaluation bar chart
# =============================================================================


def plot_eval_bar(
    summary: Dict[str, Any],
    output_path: str | Path,
    metrics: Optional[List[str]] = None,
    title: str = "Evaluation Summary",
) -> None:
    """Bar chart of key evaluation metrics.

    Args:
        summary: Dict with metric-name → value pairs (e.g. from summarizer).
        output_path: Output ``.png`` or ``.pdf`` path.
        metrics: Which keys to plot (default: success_rate, avg_spl, avg_steps).
        title: Figure title.
    """
    if metrics is None:
        metrics = ["success_rate", "avg_spl", "avg_steps"]

    names = [m for m in metrics if m in summary]
    values = [summary[m] for m in names]

    if not names:
        return

    fig, ax = plt.subplots(figsize=(5, 3), dpi=150)
    bars = ax.bar(names, values, color=["#4c72b0", "#55a868", "#c44e52"][:len(names)])
    ax.set_ylabel("value")
    ax.set_title(title)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{val:.3f}", ha="center", fontsize=8)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(output_path), dpi=150, bbox_inches="tight")
    plt.close(fig)
