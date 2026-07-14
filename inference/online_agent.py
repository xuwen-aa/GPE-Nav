"""
inference/online_agent.py — Module 7.5: Online Inference Agent
================================================================

Main agent loop for GPE-Nav online inference:

    Observation -> Perception -> Graph -> Policy -> Planner -> Action -> repeat

This version includes closed-loop robustness fixes:
  1. Every executed action updates occupancy, including observation rotations.
  2. Failed MoveAhead actions trigger collision recovery.
  3. When no active frontier is detected, the agent executes exploratory fallback
     instead of rotating forever.
  4. Failed MoveAhead actions mark the front cell as temporarily blocked and
     trigger replanning with an episode-local blocked-cell overlay.
  5. Repeated pose collisions, frontier loops, low-information frontiers, and
     no-frontier deadlocks are suppressed with conservative episode-local memory.
  6. Best-effort safe frontier target selection and decision-node backtracking
     hooks are included without changing ranker/planner external interfaces.
  7. MoveAhead is vetoed before execution if the front cell is already known
     blocked, preventing repeated physical collisions at the same pose/cell.
"""

from __future__ import annotations

from collections import Counter, defaultdict, deque
import copy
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


@dataclass
class OnlineAgentConfig:
    """Configuration for GPENavOnlineAgent."""

    max_steps: int = 500
    stop_on_success: bool = True
    done_action: str = "Done"
    fallback_action: str = "RotateRight"

    observation_routine_actions: Tuple[str, ...] = (
        "RotateRight", "RotateRight", "RotateRight", "RotateRight",
    )

    collision_recovery_actions: Tuple[str, ...] = ("RotateLeft",)

    # Used only when no active frontier is available.  It prevents the agent
    # from spinning forever in temporary frontier-dropout states.
    no_frontier_routine_actions: Tuple[str, ...] = (
        "RotateRight", "MoveAhead",
        "RotateLeft", "MoveAhead",
        "RotateLeft", "MoveAhead",
        "RotateRight",
    )

    k_max: int = 10

    # Conservative execution-safety thresholds.  They are episode-local and do
    # not change model/ranker behavior.
    frontier_collision_block_threshold: int = 2
    pose_collision_block_threshold: int = 3
    planning_failure_block_threshold: int = 2
    low_utility_block_threshold: int = 2

    # Component ablation switch for Table 4 / C4.
    # When False, the agent still keeps v5 execution safety such as
    # blocked-cell hard veto, collision recovery, and episode-local
    # frontier suppression, but it does not write failure-association /
    # low-utility nodes or edges into the decision graph.
    enable_failure_association_edges: bool = True
    no_frontier_strong_after: int = 2

    loop_trace_length: int = 12
    pose_loop_repeat_threshold: int = 4
    frontier_loop_repeat_threshold: int = 4

    max_episode_blocked_cells: int = 256
    blocked_cell_neighbor_radius: int = 1
    safe_frontier_search_radius: int = 2

    # Used when no-frontier / stuck / loop states are detected repeatedly.
    # Keep this short so it does not burn the 300-step evaluation budget.
    strong_no_frontier_recovery_actions: Tuple[str, ...] = (
        "RotateRight", "RotateRight",
        "MoveAhead",
        "RotateLeft", "MoveAhead",
        "RotateLeft", "RotateLeft",
        "MoveAhead",
        "RotateRight",
    )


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

    def run_episode(
        self,
        scene_name: str,
        episode_id: str,
        target_category: str,
    ) -> EpisodeMetrics:
        cfg = self.config

        def failure_association_enabled() -> bool:
            """Return whether failure-association graph memory should be written.

            C4 component ablation disables failure-association / low-utility
            graph updates while preserving the shared v5 execution-safety
            controller. The check supports both an explicit config flag and the
            C4 policy wrapper used by the Table 4 runner.
            """
            if not getattr(cfg, "enable_failure_association_edges", True):
                return False

            if bool(getattr(self.policy, "disable_failure_association_edges", False)):
                return False

            policy_variant = getattr(self.policy, "component_variant", None)
            if str(policy_variant).upper() == "C4":
                return False

            return True

        metrics = EpisodeMetrics(
            scene_name=scene_name,
            episode_id=episode_id,
            target_category=target_category,
        )

        # Dynamic debug fields. Existing summarizers can ignore them.
        metrics.planning_failures = 0
        metrics.action_failures = 0
        metrics.no_frontier_steps = 0
        metrics.plan_errors = []
        metrics.plan_action_lengths = []

        # Top-level safety counters.  Some runners only serialize selected
        # scalar fields plus debug head/tail, so keep important controller
        # events as scalar metrics in addition to decision_debug entries.
        metrics.moveahead_collision_records = 0
        metrics.blocked_cell_records = 0
        metrics.blocked_overlay_records = 0
        metrics.max_blocked_cell_count = 0
        metrics.max_blocked_overlay_count = 0
        metrics.pose_stuck_records = 0
        metrics.frontier_suppression_records = 0
        metrics.loop_recovery_records = 0
        metrics.no_frontier_strong_recovery_records = 0
        metrics.safe_frontier_adjust_records = 0
        metrics.moveahead_veto_records = 0
        metrics.decision_backtrack_attempts = 0
        metrics.decision_backtrack_successes = 0
        metrics.target_navigation_steps = 0
        metrics.target_navigation_entries = 0

        # Episode-local collision memory. These variables are shared by all
        # ranker variants and are used only to avoid repeatedly executing
        # physically blocked frontiers within the same episode.
        frontier_collision_counts = defaultdict(int)
        temporarily_blocked_frontiers = set()

        # v2/v3: execution-safety memory.  All entries are episode-local so the
        # controller does not poison future episodes or ranker comparisons.
        episode_blocked_cells = set()
        episode_blocked_cell_order = deque()

        pose_collision_counts = defaultdict(int)
        frontier_planning_failure_counts = defaultdict(int)
        frontier_low_utility_counts = defaultdict(int)

        recent_pose_trace = deque(maxlen=cfg.loop_trace_length)
        recent_frontier_trace = deque(maxlen=cfg.loop_trace_length)

        no_frontier_streak = 0
        pending_gain_frontier_id = None
        pending_gain_raw_count = None
        pending_gain_active_count = None

        metrics.decision_debug = []

        obs = self.env.reset(scene_name)
        if hasattr(self.perception, "reset"):
            self.perception.reset()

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

        def update_occupancy_from_obs(cur_occ: Any, cur_obs: Any) -> Any:
            if cur_occ is not None and hasattr(self.perception, "update_occupancy"):
                return self.perception.update_occupancy(cur_occ, cur_obs)
            return cur_occ

        def last_action_success(cur_obs: Any) -> bool:
            metadata = self._extract_metadata(cur_obs)
            if "lastActionSuccess" not in metadata:
                return True
            return bool(metadata.get("lastActionSuccess", False))

        def target_navigation_active() -> bool:
            return bool(getattr(self.env, "target_navigation_active", False))

        def success_check(cur_obs: Any) -> Optional[EpisodeMetrics]:
            metadata = self._extract_metadata(cur_obs)
            if not target_visible(metadata, target_category):
                return None

            if not cfg.stop_on_success:
                return None

            done_obs = self._safe_step(cfg.done_action)
            metrics.steps += 1
            done_metadata = self._extract_metadata(done_obs)
            if is_objectnav_success(
                done_metadata, target_category, cfg.done_action,
            ):
                metrics.success = True
                metrics.stop_reason = "success"
                return metrics
            return None

        def execute_action(
            action: str,
            *,
            count_failure: bool = True,
            allow_blocked_moveahead: bool = False,
        ) -> Tuple[Any, Any, bool, Optional[EpisodeMetrics]]:
            nonlocal obs, occ, prev_pose

            action_name = action if isinstance(action, str) else str(action)

            # Hard execution-level safety veto.  Planner overlays and frontier
            # filters are useful, but they can still miss cases where newly
            # generated frontier ids point the agent from the same pose into the
            # same known blocked front cell.  In that case we do not call
            # env.step("MoveAhead") at all; the caller receives ok=False, aborts
            # the current plan, performs recovery, and replans.  This prevents
            # repeated physical MoveAhead failures from the same pose/front-cell
            # pair and makes blocked-cell memory effective even when occupancy
            # coordinate conversion is imperfect.
            if action_name == "MoveAhead" and not allow_blocked_moveahead:
                cur_pose_for_veto = self._extract_pose(obs)
                front_cell_for_veto = _front_world_cell_from_pose(
                    cur_pose_for_veto, grid_size=0.25,
                )
                if (
                    front_cell_for_veto is not None
                    and front_cell_for_veto in episode_blocked_cells
                ):
                    pose_key_for_veto = _pose_collision_key(
                        cur_pose_for_veto, grid_size=0.25,
                    )
                    metrics.moveahead_veto_records += 1
                    metrics.plan_errors.append(
                        "MoveAhead vetoed before execution; front cell already blocked. "
                        f"front_cell={front_cell_for_veto}, "
                        f"pose_key={pose_key_for_veto}, "
                        f"blocked_cells={len(episode_blocked_cells)}"
                    )
                    metrics.decision_debug.append({
                        "step": int(metrics.steps),
                        "selected": None,
                        "reason": "moveahead_vetoed_by_blocked_front_cell",
                        "front_cell": front_cell_for_veto,
                        "pose_key": pose_key_for_veto,
                        "blocked_cell_count": int(len(episode_blocked_cells)),
                    })
                    # No physical action was executed, so do not increase
                    # metrics.steps or failed_actions/action_failures here.
                    return obs, occ, False, None

            obs = self._safe_step(action)
            # Closed-loop evaluation success: target is visible and close.
            # Keep execute_action's original return format:
            # (obs, info, ok, done). The outer loop will return metrics.
            if getattr(self.env, "nav_success_step", None) is not None:
                metrics.success = True
                metrics.stop_reason = "visible_close_success"
                try:
                    metrics.steps = int(getattr(self.env, "low_level_step_count", metrics.steps))
                except Exception:
                    pass
                try:
                    metrics.path_length = float(getattr(self.env, "path_length", metrics.path_length))
                except Exception:
                    pass
                return obs, {}, True, metrics
            metrics.steps += 1

            new_pose = self._extract_pose(obs)
            metrics.path_length += update_path_length(prev_pose, new_pose)
            prev_pose = new_pose

            ok = last_action_success(obs)
            if (not ok) and count_failure:
                metrics.failed_actions += 1
                metrics.action_failures += 1

            occ = update_occupancy_from_obs(occ, obs)
            done = success_check(obs)
            return obs, occ, ok, done

        def add_episode_blocked_cell(cell: Optional[Tuple[int, int]]) -> None:
            """Add a temporary blocked world-cell with bounded episode memory."""
            if cell is None:
                return
            if cell not in episode_blocked_cells:
                episode_blocked_cells.add(cell)
                episode_blocked_cell_order.append(cell)
            while len(episode_blocked_cell_order) > cfg.max_episode_blocked_cells:
                old_cell = episode_blocked_cell_order.popleft()
                episode_blocked_cells.discard(old_cell)

        def suppress_frontier(
            frontier_id: Optional[str],
            *,
            reason: str,
            raw_count: int = 0,
            active_count: int = 0,
        ) -> None:
            """Suppress an unsafe or low-utility frontier for the current episode."""
            if not frontier_id:
                return
            temporarily_blocked_frontiers.add(frontier_id)
            metrics.frontier_suppression_records += 1
            metrics.decision_debug.append({
                "step": int(metrics.steps),
                "raw_count": int(raw_count),
                "active_count": int(active_count),
                "selected": frontier_id,
                "reason": reason,
                "blocked_frontier_count": int(len(temporarily_blocked_frontiers)),
                "blocked_cell_count": int(len(episode_blocked_cells)),
                "frontier_collision_count": int(frontier_collision_counts.get(frontier_id, 0)),
                "frontier_planning_failure_count": int(frontier_planning_failure_counts.get(frontier_id, 0)),
                "frontier_low_utility_count": int(frontier_low_utility_counts.get(frontier_id, 0)),
            })

        def record_moveahead_collision(
            *,
            frontier_id: Optional[str],
            context: str,
            raw_count: int = 0,
            active_count: int = 0,
            used_ranker: bool = False,
            gate_reason: str = "",
        ) -> None:
            """Record a failed MoveAhead and make it affect future replanning."""
            metrics.moveahead_collision_records += 1
            if frontier_id:
                frontier_collision_counts[frontier_id] += 1
                if (
                    frontier_collision_counts[frontier_id]
                    >= cfg.frontier_collision_block_threshold
                ):
                    temporarily_blocked_frontiers.add(frontier_id)

            cur_collision_pose = self._extract_pose(obs)
            pose_key = _pose_collision_key(cur_collision_pose, grid_size=0.25)
            if pose_key is not None:
                pose_collision_counts[pose_key] += 1

            front_cell = _front_world_cell_from_pose(
                cur_collision_pose, grid_size=0.25,
            )
            add_episode_blocked_cell(front_cell)
            if front_cell is not None:
                metrics.blocked_cell_records += 1
            metrics.max_blocked_cell_count = max(
                int(getattr(metrics, "max_blocked_cell_count", 0)),
                int(len(episode_blocked_cells)),
            )

            pose_collision_count = (
                pose_collision_counts.get(pose_key, 0)
                if pose_key is not None else 0
            )
            if frontier_id and pose_collision_count >= cfg.pose_collision_block_threshold:
                temporarily_blocked_frontiers.add(frontier_id)
                metrics.pose_stuck_records += 1

            metrics.plan_errors.append(
                "MoveAhead collision; mark front cell blocked and abort plan. "
                f"context={context}, "
                f"frontier={frontier_id}, "
                f"front_cell={front_cell}, "
                f"pose_key={pose_key}, "
                f"pose_collision_count={pose_collision_count}, "
                f"frontier_collision_count={frontier_collision_counts.get(frontier_id, 0) if frontier_id else 0}, "
                f"blocked_cells={len(episode_blocked_cells)}, "
                f"blocked_frontiers={len(temporarily_blocked_frontiers)}"
            )
            metrics.decision_debug.append({
                "step": int(metrics.steps),
                "raw_count": int(raw_count),
                "active_count": int(active_count),
                "selected": frontier_id,
                "reason": "moveahead_collision_mark_front_cell_blocked",
                "context": context,
                "used_ranker": bool(used_ranker),
                "gate_reason": gate_reason,
                "front_cell": front_cell,
                "pose_key": pose_key,
                "pose_collision_count": int(pose_collision_count),
                "blocked_cell_count": int(len(episode_blocked_cells)),
                "blocked_frontier_count": int(len(temporarily_blocked_frontiers)),
                "frontier_collision_count": frontier_collision_counts.get(frontier_id, 0) if frontier_id else 0,
            })

        def mark_selected_low_utility(
            frontier_id: Optional[str],
            *,
            reason: str,
            raw_count: int = 0,
            active_count: int = 0,
        ) -> None:
            """Downweight/suppress a frontier that causes no gain, loops, or fails planning.

            This function has two effects:
            1. episode-local low-utility counting and frontier suppression for
               shared controller safety;
            2. optional graph-side failure-association memory.

            C4 keeps (1) but disables (2), so v5 execution safety is preserved
            while failure-association / low-utility graph edges are removed.
            """
            if not frontier_id:
                return

            graph_failure_enabled = failure_association_enabled()

            # Keep episode-local low-utility counting and suppression. This is
            # part of the shared v5 execution controller and remains enabled
            # for C4. When C4 is active, use a distinct debug reason so reason
            # counts do not confuse local suppression with graph failure-memory
            # writes.
            frontier_low_utility_counts[frontier_id] += 1
            if frontier_low_utility_counts[frontier_id] >= cfg.low_utility_block_threshold:
                suppress_frontier(
                    frontier_id,
                    reason=reason if graph_failure_enabled else "local_low_utility_suppression",
                    raw_count=raw_count,
                    active_count=active_count,
                )

            # C4 ablation: do not write failure-association / low-utility
            # memory into the decision graph. The local controller safety above
            # is intentionally preserved.
            if not graph_failure_enabled:
                metrics.decision_debug.append({
                    "step": int(metrics.steps),
                    "raw_count": int(raw_count),
                    "active_count": int(active_count),
                    "selected": frontier_id,
                    "reason": "failure_association_disabled",
                    "original_reason": reason,
                    "frontier_low_utility_count": int(frontier_low_utility_counts.get(frontier_id, 0)),
                    "blocked_frontier_count": int(len(temporarily_blocked_frontiers)),
                    "blocked_cell_count": int(len(episode_blocked_cells)),
                    "gate_reason": "component_ablation_c4",
                })
                return

            if hasattr(self.graph_updater, "mark_low_utility"):
                try:
                    last_id = graph.metadata.get("last_decision_node_id", "")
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
                except Exception:
                    # Do not let optional graph annotations break evaluation.
                    pass

        def execute_recovery_actions(
            *,
            strong: bool = False,
            frontier_id: Optional[str] = None,
            context: str = "collision_recovery",
        ) -> Optional[EpisodeMetrics]:
            actions = (
                cfg.strong_no_frontier_recovery_actions
                if strong else cfg.collision_recovery_actions
            )
            for rec_action in actions:
                if metrics.steps >= cfg.max_steps:
                    break
                _, _, ok, done = execute_action(rec_action, count_failure=False)
                if done is not None:
                    return done
                if (not ok) and str(rec_action) == "MoveAhead":
                    record_moveahead_collision(
                        frontier_id=frontier_id,
                        context=context,
                    )
                    # After a failed recovery MoveAhead, rotate away and return
                    # to the main loop so planning can use the new blocked cell.
                    break
            return None

        def execute_decision_node_backtracking(
            *,
            reason: str,
            cur_pose_for_plan: Pose,
            planning_occ_for_plan: Any,
        ) -> Tuple[bool, Optional[EpisodeMetrics]]:
            """Best-effort hook for returning to a recent reliable decision pose.

            This stays optional: if the current planner/graph implementation does
            not expose decision-node poses or plan_to_pose, the function only logs
            the failed attempt and lets strong no-frontier recovery handle it.
            """
            metrics.decision_backtrack_attempts += 1
            back_pose = _extract_recent_decision_pose(graph, cur_pose_for_plan)
            if back_pose is None or not hasattr(self.planner, "plan_to_pose"):
                metrics.decision_debug.append({
                    "step": int(metrics.steps),
                    "selected": None,
                    "reason": "decision_node_backtracking_unavailable",
                    "trigger": reason,
                    "has_plan_to_pose": bool(hasattr(self.planner, "plan_to_pose")),
                })
                return False, None

            remaining = cfg.max_steps - metrics.steps
            try:
                plan_result = self.planner.plan_to_pose(
                    planning_occ_for_plan, cur_pose_for_plan, back_pose, remaining,
                )
            except Exception as exc:
                metrics.decision_debug.append({
                    "step": int(metrics.steps),
                    "selected": None,
                    "reason": "decision_node_backtracking_plan_error",
                    "trigger": reason,
                    "error": str(exc),
                })
                return False, None

            actions = getattr(plan_result, "actions", [])
            reached = getattr(plan_result, "reached", False)
            if isinstance(plan_result, (list, tuple)):
                actions = list(plan_result)
                reached = len(actions) > 0

            metrics.decision_debug.append({
                "step": int(metrics.steps),
                "selected": None,
                "reason": "decision_node_backtracking_planned",
                "trigger": reason,
                "reached": bool(reached),
                "action_len": int(len(actions) if actions is not None else 0),
            })

            if not reached or not actions:
                return False, None

            metrics.decision_backtrack_successes += 1
            for action in actions:
                if metrics.steps >= cfg.max_steps:
                    break
                _, _, ok, done = execute_action(action)
                if done is not None:
                    return True, done
                if not ok:
                    if str(action) == "MoveAhead":
                        record_moveahead_collision(
                            frontier_id=None,
                            context="decision_node_backtracking_collision",
                        )
                    return True, None
            return True, None

        def execute_no_frontier_routine(
            *,
            strong: bool = False,
            context: str = "no_frontier",
        ) -> Optional[EpisodeMetrics]:
            """Run exploratory recovery when no frontier is detected."""
            actions = (
                cfg.strong_no_frontier_recovery_actions
                if strong else cfg.no_frontier_routine_actions
            )
            metrics.decision_debug.append({
                "step": int(metrics.steps),
                "selected": None,
                "reason": "execute_no_frontier_routine",
                "context": context,
                "strong": bool(strong),
                "action_len": int(len(actions)),
                "blocked_cell_count": int(len(episode_blocked_cells)),
                "blocked_frontier_count": int(len(temporarily_blocked_frontiers)),
            })
            if strong:
                metrics.no_frontier_strong_recovery_records += 1

            for fb_action in actions:
                if metrics.steps >= cfg.max_steps:
                    break

                _, _, ok, done = execute_action(fb_action)
                if done is not None:
                    return done

                if not ok:
                    if str(fb_action) == "MoveAhead":
                        record_moveahead_collision(
                            frontier_id=None,
                            context=f"{context}_fallback_collision",
                        )
                    done = execute_recovery_actions(
                        strong=False,
                        frontier_id=None,
                        context=f"{context}_fallback_recovery",
                    )
                    if done is not None:
                        return done
                    # Continue the fallback routine after recovery so the
                    # agent can try other directions instead of repeatedly
                    # hitting the same obstacle.
                    continue

            return None

        while metrics.steps < cfg.max_steps:
            # Once the target has been observed, pause frontier ranking and let
            # the environment-side lightweight target controller approach or
            # briefly recover the target. Requesting Pass is intentional: the
            # wrapper replaces it with the controller action. When recovery
            # times out, the wrapper clears its memory and normal exploration
            # resumes on the next iteration.
            if target_navigation_active():
                metrics.target_navigation_steps += 1
                _, _, _, done = execute_action("Pass", count_failure=False)
                if done is not None:
                    return done
                step_index += 1
                continue

            # --- Perception ---
            cur_pose = self._extract_pose(obs)
            occ = update_occupancy_from_obs(occ, obs)
            frontiers_raw = self.perception.detect_frontiers(occ, cur_pose)
            frontiers = _to_frontier_features_list(frontiers_raw)
            raw_frontier_count = len(frontiers)

            if hasattr(self.perception, "prefilter_frontiers"):
                active_frontiers = self.perception.prefilter_frontiers(
                    frontiers, cur_pose, cfg.k_max,
                )
            else:
                active_frontiers = [
                    f for f in frontiers
                    if getattr(f, "status", None) == FrontierStatus.ACTIVE
                ]

            # --- Episode-level progress / loop diagnostics ---
            cur_pose_key = _pose_collision_key(cur_pose, grid_size=0.25)
            if cur_pose_key is not None:
                recent_pose_trace.append(cur_pose_key)
            pose_loop_detected = _trace_has_repeated_item(
                recent_pose_trace, cfg.pose_loop_repeat_threshold,
            )

            if pending_gain_frontier_id is not None:
                metadata = self._extract_metadata(obs)
                saw_goal_now = target_visible(metadata, target_category)
                delta_raw = raw_frontier_count - int(pending_gain_raw_count or 0)
                delta_active = len(active_frontiers) - int(pending_gain_active_count or 0)
                no_information_gain = (
                    delta_raw <= 0
                    and delta_active <= 0
                    and not saw_goal_now
                )
                metrics.decision_debug.append({
                    "step": int(metrics.steps),
                    "selected": pending_gain_frontier_id,
                    "reason": "frontier_information_gain_check",
                    "delta_raw_frontiers": int(delta_raw),
                    "delta_active_frontiers": int(delta_active),
                    "target_visible": bool(saw_goal_now),
                    "no_information_gain": bool(no_information_gain),
                })
                if no_information_gain:
                    mark_selected_low_utility(
                        pending_gain_frontier_id,
                        reason="information_gain_suppressed_frontier",
                        raw_count=raw_frontier_count,
                        active_count=len(active_frontiers),
                    )
                pending_gain_frontier_id = None
                pending_gain_raw_count = None
                pending_gain_active_count = None

            # --- Graph update ---
            self.graph_updater.update_graph(
                graph, obs, cur_pose, active_frontiers, step_index,
            )

            # Defensive sync: the ranker model reads frontier features from
            # graph.frontier_nodes. Some graph updater paths may not register
            # every currently active frontier, which causes R5-only KeyError.
            for _f in active_frontiers:
                graph.frontier_nodes[_f.frontier_id] = _f

            # --- Frontier selection ---
            # Conservative suppression before ranking/direct selection.  This
            # prevents the controller from repeatedly choosing frontiers that
            # are physically blocked, repeatedly unplannable, low-information,
            # or too close to a known collision cell.
            filtered_frontiers = []
            suppressed_counts = Counter()
            for f in active_frontiers:
                fid = getattr(f, "frontier_id", None)
                if fid in temporarily_blocked_frontiers:
                    suppressed_counts["temporary_frontier_blacklist"] += 1
                    continue
                if frontier_planning_failure_counts.get(fid, 0) >= cfg.planning_failure_block_threshold:
                    suppressed_counts["planning_failure_blacklist"] += 1
                    continue
                if frontier_low_utility_counts.get(fid, 0) >= cfg.low_utility_block_threshold:
                    suppressed_counts["low_utility_blacklist"] += 1
                    continue
                if _frontier_hits_blocked_cell(
                    f, episode_blocked_cells, grid_size=0.25,
                ):
                    suppressed_counts["blocked_cell_exact"] += 1
                    continue
                if _frontier_near_blocked_cell(
                    f,
                    episode_blocked_cells,
                    radius=cfg.blocked_cell_neighbor_radius,
                    grid_size=0.25,
                ):
                    suppressed_counts["blocked_cell_neighbor"] += 1
                    continue
                filtered_frontiers.append(f)
            active_frontiers = filtered_frontiers

            if suppressed_counts:
                metrics.decision_debug.append({
                    "step": int(metrics.steps),
                    "raw_count": int(raw_frontier_count),
                    "active_count": len(active_frontiers),
                    "selected": None,
                    "reason": "frontier_safety_filter",
                    "suppressed": dict(suppressed_counts),
                    "blocked_cell_count": int(len(episode_blocked_cells)),
                    "blocked_frontier_count": int(len(temporarily_blocked_frontiers)),
                })

            active_ids = [f.frontier_id for f in active_frontiers]

            # Decision-gated frontier policy:
            # The learned/rule-based ranker is only invoked when there are
            # multiple active frontiers to rank. If there is no active frontier,
            # we keep the original no-frontier recovery routine. If there is
            # exactly one active frontier, no ranking decision is required and
            # the controller directly navigates to that frontier.
            from types import SimpleNamespace

            if len(active_ids) == 0:
                selection = SimpleNamespace(
                    selected_frontier_id=None,
                    scores={},
                )
                used_ranker = False
                gate_reason = "no_active_frontier"
            elif len(active_ids) == 1:
                selection = SimpleNamespace(
                    selected_frontier_id=active_ids[0],
                    scores={active_ids[0]: 1.0},
                )
                used_ranker = False
                gate_reason = "single_active_frontier"
            else:
                selection = self.policy.select_frontier(
                    graph, active_ids, target_category,
                )
                used_ranker = True
                gate_reason = "multi_frontier_ranker"

            metrics.selected_frontiers.append(
                selection.selected_frontier_id or ""
            )
            metrics.score_history.append(selection.scores)

            if selection.selected_frontier_id is None:
                metrics.no_frontier_steps += 1
                no_frontier_streak += 1
                strong_no_frontier = (
                    no_frontier_streak >= cfg.no_frontier_strong_after
                    or pose_loop_detected
                )
                metrics.decision_debug.append({
                    "step": int(metrics.steps),
                    "raw_count": int(raw_frontier_count),
                    "active_count": len(active_frontiers),
                    "selected": None,
                    "reason": "no_selected_frontier",
                    "used_ranker": bool(used_ranker),
                    "gate_reason": gate_reason,
                    "score_count": len(selection.scores) if isinstance(selection.scores, dict) else 0,
                    "no_frontier_streak": int(no_frontier_streak),
                    "pose_loop_detected": bool(pose_loop_detected),
                    "strong_recovery": bool(strong_no_frontier),
                })

                if strong_no_frontier:
                    planning_occ, _ = _apply_episode_blocked_cells_to_occupancy(
                        occ, episode_blocked_cells, self.perception, grid_size=0.25,
                    )
                    attempted_backtrack, done = execute_decision_node_backtracking(
                        reason="no_frontier_strong_recovery",
                        cur_pose_for_plan=cur_pose,
                        planning_occ_for_plan=planning_occ,
                    )
                    if done is not None:
                        return done
                    if attempted_backtrack:
                        step_index += 1
                        continue

                done = execute_no_frontier_routine(
                    strong=strong_no_frontier,
                    context="no_selected_frontier",
                )
                if done is not None:
                    return done

                step_index += 1
                continue

            no_frontier_streak = 0
            selected_frontier_id = selection.selected_frontier_id
            if selected_frontier_id:
                recent_frontier_trace.append(selected_frontier_id)
            frontier_loop_detected = _trace_has_repeated_item(
                recent_frontier_trace, cfg.frontier_loop_repeat_threshold,
            )
            if selected_frontier_id and (pose_loop_detected and frontier_loop_detected):
                mark_selected_low_utility(
                    selected_frontier_id,
                    reason="pose_frontier_loop_suppressed",
                    raw_count=raw_frontier_count,
                    active_count=len(active_frontiers),
                )
                metrics.loop_recovery_records += 1
                done = execute_no_frontier_routine(
                    strong=True,
                    context="pose_frontier_loop",
                )
                if done is not None:
                    return done
                step_index += 1
                continue

            selected_f = _find_frontier_by_id(
                active_frontiers, selection.selected_frontier_id
            )
            if selected_f is None:
                metrics.no_frontier_steps += 1
                metrics.decision_debug.append({
                    "step": int(metrics.steps),
                    "raw_count": int(raw_frontier_count),
                    "active_count": len(active_frontiers),
                    "selected": selection.selected_frontier_id,
                    "reason": "selected_frontier_not_found",
                    "used_ranker": bool(used_ranker),
                    "gate_reason": gate_reason,
                    "score_count": len(selection.scores) if isinstance(selection.scores, dict) else 0,
                })

                done = execute_no_frontier_routine(
                    strong=True,
                    context="selected_frontier_not_found",
                )
                if done is not None:
                    return done

                step_index += 1
                continue

            # --- Plan ---
            remaining = cfg.max_steps - metrics.steps
            planning_occ, blocked_overlay_count = (
                _apply_episode_blocked_cells_to_occupancy(
                    occ, episode_blocked_cells, self.perception, grid_size=0.25,
                )
            )
            if blocked_overlay_count > 0:
                metrics.blocked_overlay_records += 1
            metrics.max_blocked_overlay_count = max(
                int(getattr(metrics, "max_blocked_overlay_count", 0)),
                int(blocked_overlay_count),
            )
            safe_selected_f, safe_frontier_adjusted, safe_frontier_cell = (
                _make_safe_frontier_for_planning(
                    selected_f,
                    cur_pose,
                    planning_occ,
                    episode_blocked_cells,
                    search_radius=cfg.safe_frontier_search_radius,
                    grid_size=0.25,
                )
            )
            if safe_frontier_adjusted:
                metrics.safe_frontier_adjust_records += 1
            plan_result = self.planner.plan_to_frontier(
                planning_occ, cur_pose, safe_selected_f, remaining,
            )
            reached = getattr(plan_result, "reached", False)
            actions = getattr(plan_result, "actions", [])

            if isinstance(plan_result, (list, tuple)):
                actions = list(plan_result)
                reached = len(actions) > 0

            plan_error = getattr(plan_result, "error", "")
            plan_action_len = len(actions) if actions is not None else 0
            metrics.plan_errors.append(plan_error)
            metrics.plan_action_lengths.append(plan_action_len)
            metrics.decision_debug.append({
                "step": int(metrics.steps),
                "raw_count": int(raw_frontier_count),
                "active_count": len(active_frontiers),
                "selected": selection.selected_frontier_id,
                "reason": "planned",
                "used_ranker": bool(used_ranker),
                "gate_reason": gate_reason,
                "reached": bool(reached),
                "plan_error": plan_error,
                "action_len": int(plan_action_len),
                "score_count": len(selection.scores) if isinstance(selection.scores, dict) else 0,
                "blocked_cell_count": int(len(episode_blocked_cells)),
                "blocked_overlay_count": int(blocked_overlay_count),
                "safe_frontier_adjusted": bool(safe_frontier_adjusted),
                "safe_frontier_cell": safe_frontier_cell,
                "pose_loop_detected": bool(pose_loop_detected),
                "frontier_loop_detected": bool(frontier_loop_detected),
            })

            if not reached:
                metrics.planning_failures += 1
                fid = selection.selected_frontier_id
                if fid:
                    frontier_planning_failure_counts[fid] += 1
                    if (
                        frontier_planning_failure_counts[fid]
                        >= cfg.planning_failure_block_threshold
                    ):
                        suppress_frontier(
                            fid,
                            reason="planning_failure_suppressed_frontier",
                            raw_count=raw_frontier_count,
                            active_count=len(active_frontiers),
                        )
                mark_selected_low_utility(
                    fid,
                    reason="planning_failure_low_utility",
                    raw_count=raw_frontier_count,
                    active_count=len(active_frontiers),
                )

                strong_after_plan_fail = (
                    pose_loop_detected
                    or frontier_planning_failure_counts.get(fid, 0)
                    >= cfg.planning_failure_block_threshold
                )
                if strong_after_plan_fail:
                    attempted_backtrack, done = execute_decision_node_backtracking(
                        reason="planning_failure",
                        cur_pose_for_plan=cur_pose,
                        planning_occ_for_plan=planning_occ,
                    )
                    if done is not None:
                        return done
                    if attempted_backtrack:
                        step_index += 1
                        continue

                done = execute_no_frontier_routine(
                    strong=strong_after_plan_fail,
                    context="planning_failure",
                )
                if done is not None:
                    return done

                step_index += 1
                continue

            # --- Execute planner actions ---
            collision_happened = False
            for action in actions:
                if metrics.steps >= cfg.max_steps:
                    break

                was_target_active = target_navigation_active()
                _, _, ok, done = execute_action(action)
                if done is not None:
                    return done
                if (not was_target_active) and target_navigation_active():
                    metrics.target_navigation_entries += 1
                    metrics.decision_debug.append({
                        "step": int(metrics.steps),
                        "selected": selection.selected_frontier_id,
                        "reason": "target_navigation_takeover",
                        "override_reason": str(getattr(self.env, "last_override_reason", "")),
                    })
                    break

                if not ok:
                    collision_happened = True

                    action_name = action if isinstance(action, str) else str(action)
                    fid = selection.selected_frontier_id
                    if action_name == "MoveAhead":
                        record_moveahead_collision(
                            frontier_id=fid,
                            context="planner_action_collision",
                            raw_count=raw_frontier_count,
                            active_count=len(active_frontiers),
                            used_ranker=used_ranker,
                            gate_reason=gate_reason,
                        )
                        mark_selected_low_utility(
                            fid,
                            reason="collision_low_utility",
                            raw_count=raw_frontier_count,
                            active_count=len(active_frontiers),
                        )

                    strong_collision_recovery = (
                        bool(fid)
                        and frontier_collision_counts.get(fid, 0)
                        >= cfg.frontier_collision_block_threshold
                    )
                    done = execute_recovery_actions(
                        strong=strong_collision_recovery,
                        frontier_id=fid,
                        context="planner_action_recovery",
                    )
                    if done is not None:
                        return done
                    break

            # --- Observation routine ---
            if not collision_happened and not target_navigation_active():
                for rot_action in cfg.observation_routine_actions:
                    if metrics.steps >= cfg.max_steps:
                        break
                    _, _, _, done = execute_action(
                        rot_action,
                        count_failure=False,
                    )
                    if done is not None:
                        return done

            if not collision_happened and not target_navigation_active():
                pending_gain_frontier_id = selection.selected_frontier_id
                pending_gain_raw_count = raw_frontier_count
                pending_gain_active_count = len(active_frontiers)

            step_index += 1

        if not metrics.stop_reason:
            metrics.stop_reason = "max_steps"
        metrics.decision_debug.append({
            "step": int(metrics.steps),
            "selected": None,
            "reason": "episode_safety_summary",
            "moveahead_collision_records": int(metrics.moveahead_collision_records),
            "blocked_cell_records": int(metrics.blocked_cell_records),
            "blocked_overlay_records": int(metrics.blocked_overlay_records),
            "max_blocked_cell_count": int(metrics.max_blocked_cell_count),
            "max_blocked_overlay_count": int(metrics.max_blocked_overlay_count),
            "pose_stuck_records": int(metrics.pose_stuck_records),
            "frontier_suppression_records": int(metrics.frontier_suppression_records),
            "loop_recovery_records": int(metrics.loop_recovery_records),
            "no_frontier_strong_recovery_records": int(metrics.no_frontier_strong_recovery_records),
            "safe_frontier_adjust_records": int(metrics.safe_frontier_adjust_records),
            "moveahead_veto_records": int(metrics.moveahead_veto_records),
            "decision_backtrack_attempts": int(metrics.decision_backtrack_attempts),
            "decision_backtrack_successes": int(metrics.decision_backtrack_successes),
            "target_navigation_steps": int(metrics.target_navigation_steps),
            "target_navigation_entries": int(metrics.target_navigation_entries),
        })
        return metrics

    def _extract_pose(self, obs: Any) -> Pose:
        if isinstance(obs, Observation):
            if obs.pose is not None:
                return obs.pose
        if hasattr(obs, "pose") and obs.pose is not None:
            return obs.pose
        if hasattr(self.env, "get_pose"):
            return self.env.get_pose()
        return Pose(x=0.0, y=0.9, z=0.0, rotation_y=0.0, horizon=0.0)

    def _extract_metadata(self, obs: Any) -> dict:
        if isinstance(obs, Observation) and obs.raw_metadata is not None:
            return obs.raw_metadata
        if hasattr(obs, "raw_metadata") and obs.raw_metadata is not None:
            return obs.raw_metadata
        if hasattr(self.env, "get_metadata"):
            return self.env.get_metadata()
        return {}

    def _safe_step(self, action: str):
        result = self.env.step(action)
        if isinstance(result, Observation):
            return result
        if hasattr(result, "observation"):
            return getattr(result, "observation")
        return result


def _pose_collision_key(
    pose: Pose,
    *,
    grid_size: float = 0.25,
) -> Optional[Tuple[int, int, int]]:
    """Return a coarse pose key used for repeated-collision diagnostics."""
    if pose is None:
        return None

    x = float(getattr(pose, "x", 0.0))
    z = float(getattr(pose, "z", 0.0))
    yaw = float(getattr(pose, "rotation_y", 0.0))

    x_cell = int(round(x / grid_size))
    z_cell = int(round(z / grid_size))
    yaw_bin = int(round(yaw / 90.0)) % 4
    return x_cell, z_cell, yaw_bin


def _front_world_cell_from_pose(
    pose: Pose,
    *,
    grid_size: float = 0.25,
) -> Optional[Tuple[int, int]]:
    """Estimate the world-grid cell in front of the agent.

    This is called immediately after a failed MoveAhead.  The failed action
    leaves the agent at the pre-collision pose, so the cell in front of that
    pose is treated as a temporary obstacle for the current episode.
    """
    pose_key = _pose_collision_key(pose, grid_size=grid_size)
    if pose_key is None:
        return None

    x_cell, z_cell, yaw_bin = pose_key
    if yaw_bin == 0:
        dx, dz = 0, 1
    elif yaw_bin == 1:
        dx, dz = 1, 0
    elif yaw_bin == 2:
        dx, dz = 0, -1
    else:
        dx, dz = -1, 0

    return x_cell + dx, z_cell + dz


def _frontier_world_cell(
    frontier: FrontierFeatures,
    *,
    grid_size: float = 0.25,
) -> Optional[Tuple[int, int]]:
    """Best-effort extraction of a frontier's world-grid cell."""
    x: Optional[float] = None
    z: Optional[float] = None

    for attr in ("position", "centroid", "center", "point"):
        if not hasattr(frontier, attr):
            continue
        value = getattr(frontier, attr)
        if isinstance(value, dict):
            x = value.get("x", value.get("0", x))
            z = value.get("z", value.get("1", z))
        elif isinstance(value, (list, tuple, np.ndarray)) and len(value) >= 2:
            x = float(value[0])
            z = float(value[1])
        elif hasattr(value, "x") and hasattr(value, "z"):
            x = float(getattr(value, "x"))
            z = float(getattr(value, "z"))
        if x is not None and z is not None:
            break

    if x is None and hasattr(frontier, "x"):
        x = float(getattr(frontier, "x"))
    if z is None and hasattr(frontier, "z"):
        z = float(getattr(frontier, "z"))

    if x is None or z is None:
        return None

    return int(round(float(x) / grid_size)), int(round(float(z) / grid_size))


def _frontier_hits_blocked_cell(
    frontier: FrontierFeatures,
    episode_blocked_cells: set,
    *,
    grid_size: float = 0.25,
) -> bool:
    """Conservatively suppress frontiers whose target cell already collided."""
    if not episode_blocked_cells:
        return False
    cell = _frontier_world_cell(frontier, grid_size=grid_size)
    return cell in episode_blocked_cells if cell is not None else False



def _frontier_near_blocked_cell(
    frontier: FrontierFeatures,
    episode_blocked_cells: set,
    *,
    radius: int = 1,
    grid_size: float = 0.25,
) -> bool:
    """Return True if a frontier lies near a known collision cell."""
    if not episode_blocked_cells or radius <= 0:
        return False
    cell = _frontier_world_cell(frontier, grid_size=grid_size)
    if cell is None:
        return False
    fx, fz = cell
    for bx, bz in episode_blocked_cells:
        if abs(fx - bx) <= radius and abs(fz - bz) <= radius:
            return True
    return False


def _trace_has_repeated_item(trace: Any, repeat_threshold: int) -> bool:
    """Detect a lightweight loop from repeated pose/frontier keys."""
    if repeat_threshold <= 1:
        return False
    items = [x for x in list(trace) if x is not None and x != ""]
    if len(items) < repeat_threshold:
        return False
    counts = Counter(items)
    return bool(counts and max(counts.values()) >= repeat_threshold)


def _make_safe_frontier_for_planning(
    frontier: FrontierFeatures,
    cur_pose: Pose,
    occ: Any,
    episode_blocked_cells: set,
    *,
    search_radius: int = 2,
    grid_size: float = 0.25,
) -> Tuple[FrontierFeatures, bool, Optional[Tuple[int, int]]]:
    """Best-effort safe frontier target selection.

    Some raw frontier targets may lie exactly on the free/unknown boundary, close
    to walls, furniture, or cells that just caused physical collision.  Without
    changing the planner API, this helper tries to clone the frontier and move
    its target to a nearby free world cell.  If the current frontier format is
    not mutable or no safe cell can be found, it returns the original frontier.
    """
    cell = _frontier_world_cell(frontier, grid_size=grid_size)
    if cell is None:
        return frontier, False, None

    # Only adjust when the frontier is risky; otherwise keep the original target
    # so we do not perturb normal behavior.
    risky = cell in episode_blocked_cells or _frontier_near_blocked_cell(
        frontier, episode_blocked_cells, radius=1, grid_size=grid_size,
    )
    if not risky:
        return frontier, False, cell

    array = _get_occupancy_array(occ)
    candidate_cells: List[Tuple[int, int]] = []
    fx, fz = cell
    cur_x = int(round(float(getattr(cur_pose, "x", 0.0)) / grid_size))
    cur_z = int(round(float(getattr(cur_pose, "z", 0.0)) / grid_size))

    for radius in range(1, max(1, search_radius) + 1):
        for dx in range(-radius, radius + 1):
            for dz in range(-radius, radius + 1):
                if max(abs(dx), abs(dz)) != radius:
                    continue
                cand = (fx + dx, fz + dz)
                if cand in episode_blocked_cells:
                    continue
                if _world_cell_is_occupied_or_unknown(cand, occ, grid_size=grid_size):
                    continue
                candidate_cells.append(cand)
        if candidate_cells:
            break

    if not candidate_cells:
        return frontier, False, cell

    candidate_cells.sort(
        key=lambda c: (
            abs(c[0] - cur_x) + abs(c[1] - cur_z),
            abs(c[0] - fx) + abs(c[1] - fz),
        )
    )
    safe_cell = candidate_cells[0]
    safe_frontier = _clone_frontier_with_world_cell(
        frontier, safe_cell, grid_size=grid_size,
    )
    if safe_frontier is frontier:
        return frontier, False, cell
    return safe_frontier, True, safe_cell


def _world_cell_is_occupied_or_unknown(
    cell: Tuple[int, int],
    occ: Any,
    *,
    grid_size: float = 0.25,
) -> bool:
    """Conservative occupancy check for safe-frontier target selection."""
    array = _get_occupancy_array(occ)
    if array is None:
        # Unknown occupancy format: do not reject the candidate here.
        return False

    grid_xy = _blocked_world_cell_to_grid_xy(cell, occ, None, grid_size=grid_size)
    if grid_xy is None:
        return True
    gx, gy = grid_xy
    if not (0 <= gy < array.shape[0] and 0 <= gx < array.shape[1]):
        return True

    try:
        value = float(array[gy, gx])
    except Exception:
        return True
    if not np.isfinite(value):
        return True

    # Most project maps use 0/low for free and positive/high for obstacle.  The
    # exact unknown/free convention varies, so only reject clearly positive cells.
    return value > 0


def _clone_frontier_with_world_cell(
    frontier: FrontierFeatures,
    cell: Tuple[int, int],
    *,
    grid_size: float = 0.25,
) -> FrontierFeatures:
    """Clone a frontier and update common coordinate fields when possible."""
    world_x = float(cell[0]) * grid_size
    world_z = float(cell[1]) * grid_size

    try:
        cloned = copy.copy(frontier)
    except Exception:
        return frontier

    updated = False

    for attr in ("x",):
        if hasattr(cloned, attr):
            try:
                setattr(cloned, attr, world_x)
                updated = True
            except Exception:
                pass
    for attr in ("z",):
        if hasattr(cloned, attr):
            try:
                setattr(cloned, attr, world_z)
                updated = True
            except Exception:
                pass

    for attr in ("position", "centroid", "center", "point"):
        if not hasattr(cloned, attr):
            continue
        try:
            value = getattr(cloned, attr)
        except Exception:
            continue
        new_value = _updated_position_value(value, world_x, world_z)
        if new_value is None:
            continue
        try:
            setattr(cloned, attr, new_value)
            updated = True
        except Exception:
            pass

    return cloned if updated else frontier


def _updated_position_value(value: Any, world_x: float, world_z: float) -> Any:
    if isinstance(value, dict):
        new_value = dict(value)
        if "x" in new_value:
            new_value["x"] = world_x
        elif "0" in new_value:
            new_value["0"] = world_x
        else:
            new_value["x"] = world_x
        if "z" in new_value:
            new_value["z"] = world_z
        elif "1" in new_value:
            new_value["1"] = world_z
        else:
            new_value["z"] = world_z
        return new_value
    if isinstance(value, np.ndarray) and value.size >= 2:
        new_value = value.copy()
        new_value[0] = world_x
        new_value[1] = world_z
        return new_value
    if isinstance(value, tuple) and len(value) >= 2:
        return (world_x, world_z, *value[2:])
    if isinstance(value, list) and len(value) >= 2:
        new_value = list(value)
        new_value[0] = world_x
        new_value[1] = world_z
        return new_value
    if hasattr(value, "x") and hasattr(value, "z"):
        try:
            new_value = copy.copy(value)
            setattr(new_value, "x", world_x)
            setattr(new_value, "z", world_z)
            return new_value
        except Exception:
            return None
    return None


def _extract_recent_decision_pose(
    graph: DecisionGraph,
    cur_pose: Pose,
) -> Optional[Pose]:
    """Best-effort extraction of a recent decision-node pose for backtracking."""
    candidates: List[Any] = []
    for attr in ("decision_nodes", "nodes"):
        if hasattr(graph, attr):
            value = getattr(graph, attr)
            if isinstance(value, dict):
                candidates.extend(value.values())
            elif isinstance(value, (list, tuple)):
                candidates.extend(value)

    metadata = getattr(graph, "metadata", None)
    if isinstance(metadata, dict):
        for key in ("decision_nodes", "recent_decision_nodes", "decision_history"):
            value = metadata.get(key)
            if isinstance(value, dict):
                candidates.extend(value.values())
            elif isinstance(value, (list, tuple)):
                candidates.extend(value)

    cur_key = _pose_collision_key(cur_pose, grid_size=0.25)
    for candidate in reversed(candidates):
        pose = _extract_pose_from_node_like(candidate)
        if pose is None:
            continue
        pose_key = _pose_collision_key(pose, grid_size=0.25)
        if pose_key is not None and pose_key != cur_key:
            return pose
    return None


def _extract_pose_from_node_like(value: Any) -> Optional[Pose]:
    if isinstance(value, Pose):
        return value
    if isinstance(value, dict):
        for key in ("pose", "agent_pose", "position"):
            if key in value:
                pose = _extract_pose_from_node_like(value[key])
                if pose is not None:
                    return pose
        if "x" in value and "z" in value:
            return Pose(
                x=float(value.get("x", 0.0)),
                y=float(value.get("y", 0.9)),
                z=float(value.get("z", 0.0)),
                rotation_y=float(value.get("rotation_y", value.get("yaw", 0.0))),
                horizon=float(value.get("horizon", 0.0)),
            )
        return None
    if hasattr(value, "pose"):
        return _extract_pose_from_node_like(getattr(value, "pose"))
    if hasattr(value, "x") and hasattr(value, "z"):
        return Pose(
            x=float(getattr(value, "x", 0.0)),
            y=float(getattr(value, "y", 0.9)),
            z=float(getattr(value, "z", 0.0)),
            rotation_y=float(getattr(value, "rotation_y", getattr(value, "yaw", 0.0))),
            horizon=float(getattr(value, "horizon", 0.0)),
        )
    return None


def _apply_episode_blocked_cells_to_occupancy(
    occ: Any,
    episode_blocked_cells: set,
    perception: Any,
    *,
    grid_size: float = 0.25,
) -> Tuple[Any, int]:
    """Overlay episode-local blocked cells onto a planning occupancy map.

    The original perception occupancy is left untouched.  This helper supports
    common map layouts used by this project: numpy arrays, dictionaries holding
    an occupancy/grid/map array, and lightweight objects exposing such fields.
    If no reliable world-to-grid conversion is available, it returns a copy of
    the occupancy unchanged and reports zero applied cells.
    """
    if occ is None or not episode_blocked_cells:
        return occ, 0

    planning_occ = _copy_occupancy_for_planning(occ)
    applied = 0

    for blocked_cell in episode_blocked_cells:
        grid_xy = _blocked_world_cell_to_grid_xy(
            blocked_cell, planning_occ, perception, grid_size=grid_size,
        )
        if grid_xy is None:
            continue
        if _mark_grid_cell_occupied(planning_occ, grid_xy):
            applied += 1

    return planning_occ, applied


def _copy_occupancy_for_planning(occ: Any) -> Any:
    """Copy the occupancy container without requiring a specific map class."""
    if isinstance(occ, np.ndarray):
        return occ.copy()
    if isinstance(occ, dict):
        copied = dict(occ)
        for key in ("occupancy", "grid", "map", "data"):
            value = copied.get(key)
            if isinstance(value, np.ndarray):
                copied[key] = value.copy()
        return copied
    if hasattr(occ, "copy"):
        try:
            return occ.copy()
        except Exception:
            pass
    return occ


def _blocked_world_cell_to_grid_xy(
    blocked_cell: Tuple[int, int],
    occ: Any,
    perception: Any,
    *,
    grid_size: float = 0.25,
) -> Optional[Tuple[int, int]]:
    """Convert a world-cell key to planner grid coordinates when possible."""
    world_x = float(blocked_cell[0]) * grid_size
    world_z = float(blocked_cell[1]) * grid_size

    for obj in (perception, occ):
        grid_xy = _call_world_to_grid(obj, world_x, world_z)
        if grid_xy is not None:
            return grid_xy

    grid_xy = _convert_with_origin_metadata(occ, world_x, world_z)
    if grid_xy is not None:
        return grid_xy

    # Last-resort fallback: only use the world-cell key directly if it already
    # falls inside the visible occupancy array.  This avoids negative world
    # coordinates being accidentally interpreted as Python negative indices.
    array = _get_occupancy_array(occ)
    if array is not None:
        gx, gy = blocked_cell
        if 0 <= gy < array.shape[0] and 0 <= gx < array.shape[1]:
            return int(gx), int(gy)

    return None


def _call_world_to_grid(
    obj: Any,
    world_x: float,
    world_z: float,
) -> Optional[Tuple[int, int]]:
    """Try common world-to-grid method names and signatures."""
    if obj is None:
        return None

    method_names = (
        "world_to_grid",
        "world_to_map",
        "map_world_to_grid",
        "world_to_cell",
        "to_grid",
    )
    for name in method_names:
        if not hasattr(obj, name):
            continue
        fn = getattr(obj, name)
        for args in ((world_x, world_z), ((world_x, world_z),)):
            try:
                value = fn(*args)
            except TypeError:
                continue
            except Exception:
                break
            grid_xy = _normalize_grid_xy(value)
            if grid_xy is not None:
                return grid_xy

    return None


def _convert_with_origin_metadata(
    occ: Any,
    world_x: float,
    world_z: float,
) -> Optional[Tuple[int, int]]:
    """Convert world coordinates using common occupancy origin metadata."""
    resolution = _read_value(occ, ("resolution", "grid_size", "cell_size"))
    if resolution is None:
        resolution = 0.25

    origin = _read_value(occ, ("origin", "world_origin", "map_origin"))
    origin_x = _read_value(occ, ("origin_x", "min_x", "x_min"))
    origin_z = _read_value(occ, ("origin_z", "min_z", "z_min"))

    if origin is not None:
        if isinstance(origin, dict):
            origin_x = origin.get("x", origin.get("origin_x", origin_x))
            origin_z = origin.get("z", origin.get("origin_z", origin_z))
        elif isinstance(origin, (list, tuple, np.ndarray)) and len(origin) >= 2:
            origin_x = origin[0]
            origin_z = origin[1]
        elif hasattr(origin, "x") and hasattr(origin, "z"):
            origin_x = getattr(origin, "x")
            origin_z = getattr(origin, "z")

    if origin_x is None or origin_z is None:
        return None

    try:
        gx = int(round((float(world_x) - float(origin_x)) / float(resolution)))
        gy = int(round((float(world_z) - float(origin_z)) / float(resolution)))
    except Exception:
        return None

    return gx, gy


def _read_value(obj: Any, names: Tuple[str, ...]) -> Any:
    if obj is None:
        return None
    if isinstance(obj, dict):
        for name in names:
            if name in obj:
                return obj[name]
        return None
    for name in names:
        if hasattr(obj, name):
            return getattr(obj, name)
    return None


def _normalize_grid_xy(value: Any) -> Optional[Tuple[int, int]]:
    if value is None:
        return None
    if isinstance(value, dict):
        x = value.get("x", value.get("gx", value.get("col")))
        y = value.get("y", value.get("gy", value.get("row", value.get("z"))))
        if x is None or y is None:
            return None
        return int(round(float(x))), int(round(float(y)))
    if isinstance(value, (list, tuple, np.ndarray)) and len(value) >= 2:
        return int(round(float(value[0]))), int(round(float(value[1])))
    if hasattr(value, "x") and hasattr(value, "y"):
        return int(round(float(value.x))), int(round(float(value.y)))
    return None


def _get_occupancy_array(occ: Any) -> Optional[np.ndarray]:
    if isinstance(occ, np.ndarray):
        return occ
    if isinstance(occ, dict):
        for key in ("occupancy", "grid", "map", "data"):
            value = occ.get(key)
            if isinstance(value, np.ndarray):
                return value
        return None
    for attr in ("occupancy", "grid", "map", "data"):
        if hasattr(occ, attr):
            value = getattr(occ, attr)
            if isinstance(value, np.ndarray):
                return value
    return None


def _mark_grid_cell_occupied(occ: Any, grid_xy: Tuple[int, int]) -> bool:
    array = _get_occupancy_array(occ)
    if array is None:
        return False

    gx, gy = grid_xy
    if not (0 <= gy < array.shape[0] and 0 <= gx < array.shape[1]):
        return False

    # Most project occupancy maps use a positive value for occupied cells.
    # Use the maximum existing value when possible; otherwise use 1.
    try:
        occupied_value = np.nanmax(array)
        if not np.isfinite(occupied_value) or occupied_value <= 0:
            occupied_value = 1
    except Exception:
        occupied_value = 1

    array[gy, gx] = occupied_value
    return True


def _to_frontier_features_list(raw: Any) -> List[FrontierFeatures]:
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
