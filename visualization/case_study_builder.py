"""
visualization/case_study_builder.py — Module 9.6: Case Study Figure Builder
==============================================================================

Builds a compact case-study figure from one episode trace, suitable for
the paper's qualitative analysis section.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from visualization.topdown_renderer import TopdownRenderConfig

try:
    from PIL import Image as PILImage
    HAS_PIL = True
except ImportError:  # pragma: no cover
    HAS_PIL = False


# =============================================================================
# Config
# =============================================================================


@dataclass
class CaseStudyConfig:
    """Configuration for case-study figure.

    Attributes:
        figsize: Total figure dimensions in inches.
        dpi: Output resolution.
        num_keyframes: How many keyframe slots (left side).
        title: Optional figure title.
    """

    figsize: Tuple[float, float] = (7.0, 3.0)
    dpi: int = 200
    num_keyframes: int = 3
    title: str = ""


# =============================================================================
# Public API
# =============================================================================


def build_case_study_figure(
    trace_json: str | Path,
    output_path: str | Path,
    keyframe_paths: Optional[List[str | Path]] = None,
    occupancy_grid: Optional[np.ndarray] = None,
    config: Optional[CaseStudyConfig] = None,
) -> None:
    """Build a case-study figure from a trace JSON.

    Layout (left-to-right):
      1. Keyframe images (if provided), in one row.
      2. Right panel: top-down trajectory.

    Args:
        trace_json: Path to an EpisodeTrace JSON file.
        output_path: Output ``.png`` or ``.pdf`` path.
        keyframe_paths: Optional list of egocentric frame image paths.
        occupancy_grid: Optional (H, W) background grid.
        config: Layout options.
    """
    cfg = config or CaseStudyConfig()

    import json
    with open(trace_json, "r", encoding="utf-8") as f:
        trace = json.load(f)

    keyframes = keyframe_paths or []
    n_key = min(len(keyframes), cfg.num_keyframes)
    n_panels = n_key + 1  # one per keyframe + topdown

    fig, axes = plt.subplots(
        1, n_panels, figsize=cfg.figsize, dpi=cfg.dpi,
        gridspec_kw={"width_ratios": [1.0] * n_key + [2.5]},
    )
    if n_panels == 1:
        axes = [axes]

    ax_idx = 0

    # ---- Keyframe panels ----
    for i in range(n_key):
        ax = axes[ax_idx]
        ax_idx += 1
        if HAS_PIL:
            img = PILImage.open(str(keyframes[i]))
            ax.imshow(img)
        else:
            ax.text(0.5, 0.5, f"keyframe {i}", ha="center", va="center",
                    transform=ax.transAxes)
        ax.set_title(f"t={i}", fontsize=8)
        ax.axis("off")

    # ---- Top-down panel ----
    ax_td = axes[ax_idx]
    _draw_topdown_subpanel(ax_td, trace, occupancy_grid)

    if cfg.title:
        fig.suptitle(cfg.title, fontsize=10)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(output_path), dpi=cfg.dpi, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# Internal: mini top-down drawing
# =============================================================================


def _draw_topdown_subpanel(
    ax: Any,
    trace: Dict[str, Any],
    occupancy_grid: Optional[np.ndarray],
) -> None:
    """Draw a compact top-down trace into an existing Axes."""
    if occupancy_grid is not None:
        ax.imshow(
            occupancy_grid, cmap="gray_r", origin="upper",
            interpolation="none", alpha=0.3,
        )

    trajectory = trace.get("trajectory", [])
    xs = [float(p.get("x", 0)) for p in trajectory]
    zs = [float(p.get("z", 0)) for p in trajectory]
    if xs:
        ax.plot(xs, zs, "b-", linewidth=0.6, alpha=0.8)
        ax.scatter(xs[0], zs[0], c="green", marker="o", s=20)
        ax.scatter(xs[-1], zs[-1], c="red", marker="x", s=30)

    for dec in trace.get("decisions", []):
        for fr in dec.get("frontiers", []):
            pos = fr.get("position", [0, 0, 0])
            ax.scatter(float(pos[0]), float(pos[2]), c="blue", s=8, alpha=0.4)

    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("z")

    # Text summary
    info = (
        f"scene: {trace.get('scene', '?')}\n"
        f"target: {trace.get('target_category', '?')}\n"
        f"success: {trace.get('success', False)}\n"
        f"steps: {trace.get('steps', 0)}"
    )
    ax.text(0.02, 0.98, info, transform=ax.transAxes,
            fontsize=6, va="top", fontfamily="monospace")
