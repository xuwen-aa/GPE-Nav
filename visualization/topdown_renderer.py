"""
visualization/topdown_renderer.py — Module 9.4: Top-Down Trace Renderer
=========================================================================

Renders a top-down (bird's-eye) view of an episode trajectory with
frontier markers from an EpisodeTrace JSON dict and optionally an
occupancy-grid background.

Uses matplotlib only (no seaborn / opencv).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import numpy as np


# =============================================================================
# Config
# =============================================================================


@dataclass
class TopdownRenderConfig:
    """Configuration for top-down rendering.

    Attributes:
        figsize: Figure dimensions in inches.
        dpi: Output resolution.
        draw_trajectory: Show the agent's path.
        draw_frontiers: Show all frontier candidates.
        draw_selected_frontiers: Highlight the chosen frontier.
        draw_decision_points: Mark decision-node locations.
        draw_start_end: Mark start (green) and end (red) points.
        title: Optional figure title.
    """

    figsize: Tuple[float, float] = (5.0, 5.0)
    dpi: int = 200
    draw_trajectory: bool = True
    draw_frontiers: bool = True
    draw_selected_frontiers: bool = True
    draw_decision_points: bool = True
    draw_start_end: bool = True
    title: str = ""


# =============================================================================
# Public API
# =============================================================================


def render_topdown_trace(
    trace: Dict[str, Any],
    output_path: str | Path,
    occupancy_grid: Optional[np.ndarray] = None,
    config: Optional[TopdownRenderConfig] = None,
) -> None:
    """Render a top-down trace figure and save to *output_path*.

    Args:
        trace: Dict from ``EpisodeTrace`` (or loaded JSON).
        output_path: ``.png`` or ``.pdf`` path.
        occupancy_grid: Optional (H, W) grid for background.
        config: Rendering options.
    """
    cfg = config or TopdownRenderConfig()

    fig, ax = plt.subplots(figsize=cfg.figsize, dpi=cfg.dpi)

    # Background occupancy
    if occupancy_grid is not None:
        ax.imshow(
            occupancy_grid,
            cmap="gray_r",
            origin="upper",
            interpolation="none",
            alpha=0.4,
        )

    trajectory = trace.get("trajectory", [])
    decisions = trace.get("decisions", [])

    xs: List[float] = []
    zs: List[float] = []

    # ---- Trajectory line ----
    for pt in trajectory:
        xs.append(float(pt.get("x", 0.0)))
        zs.append(float(pt.get("z", 0.0)))

    if xs and cfg.draw_trajectory:
        ax.plot(xs, zs, "b-", linewidth=0.8, alpha=0.7, label="trajectory")

    # ---- Start / end markers ----
    if xs and cfg.draw_start_end:
        ax.scatter(xs[0], zs[0], c="green", marker="o", s=40,
                   label="start", zorder=5)
        ax.scatter(xs[-1], zs[-1], c="red", marker="x", s=60,
                   label="end", zorder=5)

    # ---- Decision points & frontiers ----
    step_to_pose = {p["step"]: p for p in trajectory}
    for dec in decisions:
        step_x = None
        step_z = None
        pt = step_to_pose.get(dec.get("step"))
        if pt is not None:
            step_x = float(pt.get("x", 0.0))
            step_z = float(pt.get("z", 0.0))
            if cfg.draw_decision_points:
                ax.scatter(step_x, step_z, c="orange", marker="^", s=30,
                           zorder=4)

        frontiers = dec.get("frontiers", [])
        selected = dec.get("selected_frontier")

        for fr in frontiers:
            pos = fr.get("position", [0, 0, 0])
            fx, fz = float(pos[0]), float(pos[2])
            is_selected = (fr.get("frontier_id") == selected)
            if is_selected and cfg.draw_selected_frontiers:
                ax.scatter(fx, fz, c="red", marker="*", s=80, zorder=6)
            elif cfg.draw_frontiers:
                ax.scatter(fx, fz, c="blue", marker="o", s=15,
                           alpha=0.5, zorder=3)

    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("z (m)")
    if cfg.title:
        ax.set_title(cfg.title)

    # Save
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(output_path), dpi=cfg.dpi, bbox_inches="tight")
    plt.close(fig)
