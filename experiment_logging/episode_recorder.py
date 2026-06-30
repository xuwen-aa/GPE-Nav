"""
experiment_logging/episode_recorder.py — Module 9.1: Episode Trace Recorder
==============================================================================

Records per-episode traces: trajectory poses, frontier decisions, and
final metrics.  Saved as human-readable JSON.

Uses duck typing for Pose / FrontierFeatures / DecisionGraph —
no AI2-THOR or torch imports.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np


# =============================================================================
# Helpers
# =============================================================================


def _to_float(x: Any) -> float:
    """Convert numpy / torch scalar to Python float safely."""
    if hasattr(x, "item"):
        return float(x.item())
    return float(x)


# =============================================================================
# Data structures
# =============================================================================


@dataclass
class PoseRecord:
    """Single-agent pose at a given step."""

    step: int
    x: float
    y: float
    z: float
    rotation_y: float
    horizon: float = 0.0


@dataclass
class FrontierRecord:
    """Snapshot of one frontier at a decision point."""

    frontier_id: str
    position: List[float]
    score: Optional[float] = None
    status: str = "active"


@dataclass
class DecisionRecord:
    """One high-level decision (frontier selection event)."""

    decision_id: int
    step: int
    selected_frontier: Optional[str]
    scores: Dict[str, float]
    frontiers: List[FrontierRecord]
    num_nodes: int = 0
    num_edges: int = 0
    target_visible: bool = False
    note: str = ""


@dataclass
class EpisodeTrace:
    """Complete per-episode trace."""

    episode_id: str
    scene: str
    target_category: str
    success: bool = False
    spl: float = 0.0
    steps: int = 0
    path_length: float = 0.0
    stop_reason: str = ""
    trajectory: List[PoseRecord] = field(default_factory=list)
    decisions: List[DecisionRecord] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


# =============================================================================
# EpisodeRecorder
# =============================================================================


class EpisodeRecorder:
    """Incremental recorder for one ObjectNav episode."""

    def __init__(
        self,
        episode_id: str,
        scene: str,
        target_category: str,
    ) -> None:
        self._episode_id = episode_id
        self._scene = scene
        self._target_category = target_category
        self._trajectory: List[PoseRecord] = []
        self._decisions: List[DecisionRecord] = []
        self._decision_count = 0

    # -----------------------------------------------------------------
    # Record methods
    # -----------------------------------------------------------------

    def record_pose(self, step: int, pose: Any) -> None:
        """Append a pose snapshot.

        *pose* can be a ``Pose`` dataclass, an object with ``x, y, z,
        rotation_y, horizon`` attributes, or a plain dict (e.g.
        ``event.metadata["agent"]["position"]``).
        """
        if isinstance(pose, dict):
            x = float(pose.get("x", 0.0))
            y = float(pose.get("y", 0.9))
            z = float(pose.get("z", 0.0))
            rotation_y = float(pose.get("rotation_y", pose.get("rotation", 0.0)))
            horizon = float(pose.get("horizon", 0.0))
        else:
            x = float(getattr(pose, "x", 0.0))
            y = float(getattr(pose, "y", 0.9))
            z = float(getattr(pose, "z", 0.0))
            rotation_y = float(getattr(pose, "rotation_y", 0.0))
            horizon = float(getattr(pose, "horizon", 0.0))

        self._trajectory.append(
            PoseRecord(
                step=step,
                x=x, y=y, z=z,
                rotation_y=rotation_y,
                horizon=horizon,
            )
        )

    def record_decision(
        self,
        step: int,
        selected_frontier: Optional[str],
        scores: Dict[str, float],
        frontiers: Sequence[Any],
        graph: Optional[Any] = None,
        target_visible: bool = False,
        note: str = "",
    ) -> None:
        """Record one frontier-selection decision."""
        frontier_records: List[FrontierRecord] = []
        for f in frontiers:
            pos = getattr(f, "position", None)
            if pos is not None:
                if hasattr(pos, "tolist"):
                    pos = pos.tolist()
                elif not isinstance(pos, list):
                    pos = [float(pos[0]), float(pos[1]), float(pos[2])]
            else:
                pos = [0.0, 0.0, 0.0]
            # Ensure every element is a plain Python float (not np.float32 etc.)
            pos = [float(v) for v in pos]

            fid = getattr(f, "frontier_id", "unknown")
            raw_score = scores.get(fid)
            f_score = _to_float(raw_score) if raw_score is not None else None
            status = str(getattr(f, "status", "active"))

            frontier_records.append(
                FrontierRecord(
                    frontier_id=fid,
                    position=pos,
                    score=f_score,
                    status=status,
                )
            )

        num_nodes = 0
        num_edges = 0
        if graph is not None:
            if hasattr(graph, "decision_nodes"):
                num_nodes += len(graph.decision_nodes)
            if hasattr(graph, "frontier_nodes"):
                num_nodes += len(graph.frontier_nodes)
            if hasattr(graph, "low_utility_nodes"):
                num_nodes += len(graph.low_utility_nodes)
            if hasattr(graph, "traj_edges"):
                num_edges += len(graph.traj_edges)
            if hasattr(graph, "spatial_edges"):
                num_edges += len(graph.spatial_edges)
            if hasattr(graph, "affiliation_edges"):
                num_edges += len(graph.affiliation_edges)
            if hasattr(graph, "fail_edges"):
                num_edges += len(graph.fail_edges)

        self._decisions.append(
            DecisionRecord(
                decision_id=self._decision_count,
                step=step,
                selected_frontier=selected_frontier,
                scores={str(k): _to_float(v) for k, v in scores.items()},
                frontiers=frontier_records,
                num_nodes=num_nodes,
                num_edges=num_edges,
                target_visible=target_visible,
                note=note,
            )
        )
        self._decision_count += 1

    # -----------------------------------------------------------------
    # Finalize
    # -----------------------------------------------------------------

    def finalize(
        self,
        success: bool,
        spl: float,
        steps: int,
        path_length: float,
        stop_reason: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> EpisodeTrace:
        """Build the complete EpisodeTrace and cache it for ``save_json``."""
        self._final_trace = EpisodeTrace(
            episode_id=self._episode_id,
            scene=self._scene,
            target_category=self._target_category,
            success=success,
            spl=spl,
            steps=steps,
            path_length=path_length,
            stop_reason=stop_reason,
            trajectory=list(self._trajectory),
            decisions=list(self._decisions),
            metadata=dict(metadata or {}),
        )
        return self._final_trace

    # -----------------------------------------------------------------
    # Persistence
    # -----------------------------------------------------------------

    def save_json(self, path: str | Path) -> None:
        """Save the trace as JSON.

        If ``finalize()`` was called previously the saved trace reflects
        those metrics.  Otherwise a provisional trace is built from the
        current trajectory / decision buffers.
        """
        trace = getattr(self, "_final_trace", None)
        if trace is None:
            trace = self.finalize(
                success=False, spl=0.0, steps=len(self._trajectory),
                path_length=0.0, stop_reason="in_progress",
            )
        save_trace_json(trace, path)


# =============================================================================
# Standalone helpers
# =============================================================================


def save_trace_json(trace: EpisodeTrace, path: str | Path) -> None:
    """Save an EpisodeTrace to JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(dataclasses.asdict(trace), f, indent=2, ensure_ascii=False)


def load_trace_json(path: str | Path) -> Dict[str, Any]:
    """Load a trace JSON file, returning its dict."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Trace file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
