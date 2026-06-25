"""
inference/online_agent.py — Module 7.5: Online Inference Agent
================================================================

Main agent loop for GPE-Nav online inference:

    Observation → Perception → Graph → Policy → Planner → Action → repeat

Uses duck typing for env / perception / planner so the smoke test
can substitute fake objects without AI2-THOR.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

import numpy as np

from core.types import (
    DecisionGraph,
    FrontierFeatures,
    FrontierStatus,
    Observation,
    Pose,
)
from evaluation.episode_metrics import EpisodeMetrics, update_path_length
from inference.ranker_policy import RankerPolicy

# Reuse the shared success criterion (no reimplementation).
try:
    from evaluation.success_criterion import (
        is_objectnav_success,
        target_visible,
    )
except ImportError:  # pragma: no cover
    def is_objectnav_success(*args, **kwargs) -> bool:  # type: ignore[no-redef]
        return False
    def target_visible(*args, **kwargs) -> bool:  # type: ignore[no-redef]
        return False


# =============================================================================
# Configuration
# =============================================================================


@dataclass
class OnlineAgentConfig:
    """Configuration for GPENavOnlineAgent.

    Attributes:
        max_steps: Maximum low-level actions per episode.
        stop_on_success: End the episode as soon as success is detected.
        done_action: Action string signifying episode completion.
        fallback_action: Action executed when no frontier is available
            or planner fails.
        observation_routine_actions: Rotation sequence after arrival.
        k_max: Max frontiers kept by prefilter.
    """

    max_steps: int = 500
    stop_on_success: bool = True
    done_action: str = "Done"
    fallback_action: str = "RotateRight"
    observation_routine_actions: Tuple[str, ...] = (
        "RotateRight", "RotateRight", "RotateRight", "RotateRight",
    )
    k_max: int = 10


# =============================================================================
# GPENavOnlineAgent
# =============================================================================


class GPENavOnlineAgent:
    """Online ObjectNav agent driven by GPE-Nav frontier ranking."""

    def __init__(
        self,
        env: Any,
        perception: Any,
        graph_updater: Any,
        planner: Any,
        policy: RankerPolicy,
        config: Optional[OnlineAgentConfig] = None,
    ) -> None:
        self.env = env
        self.perception = perception
        self.graph_updater = graph_updater
        self.planner = planner
        self.policy = policy
        self.config = config or OnlineAgentConfig()

    # -----------------------------------------------------------------
    # Main loop
    # -----------------------------------------------------------------

    def run_episode(
        self,
        scene_name: str,
        episode_id: str,
        target_category: str,
    ) -> EpisodeMetrics:
        """Run one ObjectNav episode."""
        cfg = self.config
        metrics = EpisodeMetrics(
            scene_name=scene_name,
            episode_id=episode_id,
            target_category=target_category,
        )

        # --- Reset ---
        obs = self.env.reset(scene_name)
        if hasattr(self.perception, "reset"):
            self.perception.reset()

        # --- Occupancy init (compatible with both PerceptionPipeline and
        #     legacy perception modules) ---
        occ: Any = None
        if hasattr(self.perception, "initialize_occupancy_map"):
            occ = self.perception.initialize_occupancy_map(
                scene_name, resolution=0.25, padding=1.0,
            )
        elif hasattr(self.perception, "initialize_occupancy"):
            try:
                occ = self.perception.initialize_occupancy(obs)
            except TypeError:
                occ = self.perception.initialize_occupancy(
                    scene_name, resolution=0.25, padding=1.0,
                )

        graph = DecisionGraph()
        prev_pose = self._extract_pose(obs)
        step_index = 0

        while metrics.steps < cfg.max_steps:
            # --- Perception ---
            cur_pose = self._extract_pose(obs)
            if occ is not None and hasattr(
                self.perception, "update_occupancy"
            ):
                occ = self.perception.update_occupancy(occ, obs)
            frontiers_raw = self.perception.detect_frontiers(occ, cur_pose)
            frontiers = _to_frontier_features_list(frontiers_raw)

            # Prefilter
            active_frontiers: List[FrontierFeatures] = []
            if hasattr(self.perception, "prefilter_frontiers"):
                active_frontiers = self.perception.prefilter_frontiers(
                    frontiers, cur_pose, cfg.k_max,
                )
            else:
                active_frontiers = [
                    f for f in frontiers
                    if getattr(f, "status", None) == FrontierStatus.ACTIVE
                ]

            # --- Graph update ---
            self.graph_updater.update_graph(
                graph, obs, cur_pose, active_frontiers, step_index,
            )

            # --- Frontier selection ---
            active_ids = [f.frontier_id for f in active_frontiers]
            selection = self.policy.select_frontier(
                graph, active_ids, target_category,
            )
            metrics.selected_frontiers.append(
                selection.selected_frontier_id or ""
            )
            metrics.score_history.append(selection.scores)

            if selection.selected_frontier_id is None:
                # No frontier — fallback
                obs = self._safe_step(cfg.fallback_action)
                metrics.steps += 1
                metrics.failed_actions += 1
                new_pose = self._extract_pose(obs)
                metrics.path_length += update_path_length(
                    prev_pose, new_pose
                )
                prev_pose = new_pose
                step_index += 1
                continue

            # Find the selected frontier object
            selected_f = _find_frontier_by_id(
                active_frontiers, selection.selected_frontier_id
            )
            if selected_f is None:
                obs = self._safe_step(cfg.fallback_action)
                metrics.steps += 1
                metrics.failed_actions += 1
                new_pose = self._extract_pose(obs)
                metrics.path_length += update_path_length(
                    prev_pose, new_pose
                )
                prev_pose = new_pose
                step_index += 1
                continue

            # --- Plan ---
            remaining = cfg.max_steps - metrics.steps
            plan_result = self.planner.plan_to_frontier(
                occ, cur_pose, selected_f, remaining,
            )
            reached = getattr(plan_result, "reached", False)
            actions = getattr(plan_result, "actions", [])
            if isinstance(plan_result, (list, tuple)):
                actions = list(plan_result)
                reached = len(actions) > 0

            if not reached:
                # Planner failure — mark low-utility, then fallback
                metrics.failed_actions += 1
                if hasattr(self.graph_updater, "mark_low_utility"):
                    try:
                        last_id = graph.metadata.get(
                            "last_decision_node_id", ""
                        )
                        if last_id:
                            self.graph_updater.mark_low_utility(
                                graph=graph,
                                source_decision_id=last_id,
                                delta_area=0,
                                delta_frontiers=0,
                                i_goal=False,
                                tau_area=50,
                                step_index=step_index,
                            )
                    except NotImplementedError:
                        pass
                obs = self._safe_step(cfg.fallback_action)
                metrics.steps += 1
                new_pose = self._extract_pose(obs)
                metrics.path_length += update_path_length(
                    prev_pose, new_pose
                )
                prev_pose = new_pose
                step_index += 1
                continue

            # --- Execute planner actions ---
            for action in actions:
                if metrics.steps >= cfg.max_steps:
                    break
                obs = self._safe_step(action)
                metrics.steps += 1
                new_pose = self._extract_pose(obs)
                metrics.path_length += update_path_length(
                    prev_pose, new_pose
                )
                prev_pose = new_pose

                # --- Success check ---
                metadata = self._extract_metadata(obs)
                if target_visible(metadata, target_category):
                    # Target visible → issue Done and evaluate success
                    done_obs = self._safe_step(cfg.done_action)
                    metrics.steps += 1
                    done_metadata = self._extract_metadata(done_obs)
                    if is_objectnav_success(
                        done_metadata, target_category, cfg.done_action,
                    ):
                        metrics.success = True
                        metrics.stop_reason = "success"
                        return metrics
                    # If somehow not success despite visible target,
                    # continue the loop
                    obs = done_obs
                    new_pose = self._extract_pose(obs)
                    metrics.path_length += update_path_length(
                        prev_pose, new_pose
                    )
                    prev_pose = new_pose

            # --- Observation routine ---
            for rot_action in cfg.observation_routine_actions:
                if metrics.steps >= cfg.max_steps:
                    break
                obs = self._safe_step(rot_action)
                metrics.steps += 1

            step_index += 1

        # Exhausted step budget
        if not metrics.stop_reason:
            metrics.stop_reason = "max_steps"
        return metrics

    # -----------------------------------------------------------------
    # Internal helpers
    # -----------------------------------------------------------------

    def _extract_pose(self, obs: Any) -> Pose:
        """Best-effort pose extraction from an observation object."""
        if isinstance(obs, Observation):
            if obs.pose is not None:
                return obs.pose
        if hasattr(obs, "pose") and obs.pose is not None:
            return obs.pose
        if hasattr(self.env, "get_pose"):
            return self.env.get_pose()
        return Pose(x=0.0, y=0.9, z=0.0, rotation_y=0.0, horizon=0.0)

    def _extract_metadata(self, obs: Any) -> dict:
        """Best-effort metadata extraction."""
        if isinstance(obs, Observation) and obs.raw_metadata is not None:
            return obs.raw_metadata
        if hasattr(obs, "raw_metadata") and obs.raw_metadata is not None:
            return obs.raw_metadata
        if hasattr(self.env, "get_metadata"):
            return self.env.get_metadata()
        return {}

    def _safe_step(self, action: str):
        """Execute one action.  Returns the observation (or a fallback)."""
        result = self.env.step(action)
        if isinstance(result, Observation):
            return result
        if hasattr(result, "observation"):
            return getattr(result, "observation")
        return result


# =============================================================================
# Internal helpers
# =============================================================================


def _to_frontier_features_list(raw: Any) -> List[FrontierFeatures]:
    """Normalise perception output to ``List[FrontierFeatures]``."""
    if not raw:
        return []
    if isinstance(raw[0], FrontierFeatures):
        return raw
    result: List[FrontierFeatures] = []
    for item in raw:
        if isinstance(item, FrontierFeatures):
            result.append(item)
        elif hasattr(item, "frontier_id"):
            result.append(item)
    return result


def _find_frontier_by_id(
    frontiers: List[FrontierFeatures],
    frontier_id: str,
) -> Optional[FrontierFeatures]:
    for f in frontiers:
        if f.frontier_id == frontier_id:
            return f
    return None
