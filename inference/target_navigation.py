"""Target-navigation controller v2.1 for GPE-Nav.

This version keeps the empirically strongest v2 behavior and adds only
conservative execution fixes:

1. The success/close distance remains 1.5 m by default.
2. Target takeover has an episode-level budget that is reset only by reset().
3. Collision detours do not automatically rotate back into the blocked heading.
4. Repeated collisions alternate the bypass side.
5. A short cooldown lets frontier exploration regain control after release.

The controller uses only online AI2-THOR metadata and action feedback. It never
queries reachable positions, target viewpoints, shortest paths, or navmeshes.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from typing import Any, Deque, Dict, Optional, Tuple


@dataclass
class TargetNavigationConfig:
    enabled: bool = True
    recovery_horizon: int = 12
    turn_threshold_deg: float = 20.0
    close_distance: float = 1.5
    max_consecutive_move_failures: int = 2
    scan_turns_after_recovery: int = 4

    near_visible_margin: float = 0.20
    max_takeover_steps: int = 120
    release_cooldown_steps: int = 20
    max_turn_only_steps: int = 3

    # Compatibility with the v3 runner CLI.  The current evaluation script
    # constructs TargetNavigationConfig with these exact keyword names.
    no_progress_window: int = 24
    progress_epsilon: float = 0.03
    max_bypass_attempts: int = 4
    bypass_forward_steps: int = 2

    # Deprecated v2.1 aliases kept for older configs.  When the runner passes
    # the fields above, those values take precedence in the controller helpers.
    no_progress_limit: int = 18
    detour_forward_steps: int = 2


@dataclass
class TargetMemory:
    ever_seen: bool = False
    last_seen_step: int = -1
    target_x: Optional[float] = None
    target_z: Optional[float] = None
    last_bearing_error_deg: float = 0.0
    last_distance: Optional[float] = None
    best_distance: Optional[float] = None
    lost_steps: int = 0

    consecutive_move_failures: int = 0
    consecutive_turn_only_steps: int = 0
    no_progress_steps: int = 0
    recovery_scan_turns: int = 0
    last_turn_action: Optional[str] = None

    # Collision bypass state. The side alternates after each failed bypass.
    bypass_side: int = 1  # +1 right, -1 left
    bypass_attempts: int = 0
    pending_actions: Deque[Tuple[str, str]] = field(default_factory=deque)

    def clear_target_state(self) -> None:
        """Clear target-local state without touching episode-level counters."""
        self.ever_seen = False
        self.last_seen_step = -1
        self.target_x = None
        self.target_z = None
        self.last_bearing_error_deg = 0.0
        self.last_distance = None
        self.best_distance = None
        self.lost_steps = 0
        self.consecutive_move_failures = 0
        self.consecutive_turn_only_steps = 0
        self.no_progress_steps = 0
        self.recovery_scan_turns = 0
        self.last_turn_action = None
        self.pending_actions.clear()


class TargetNavigationController:
    """Training-free local target controller with bounded episode takeover."""

    def __init__(self, config: Optional[TargetNavigationConfig] = None) -> None:
        self.config = config or TargetNavigationConfig()
        self.memory = TargetMemory()
        self.episode_takeover_steps = 0
        self.release_cooldown_remaining = 0
        self.release_count = 0
        self.stuck_release_count = 0

    def reset(self) -> None:
        """Reset all state at the beginning of a new episode."""
        self.memory = TargetMemory()
        self.episode_takeover_steps = 0
        self.release_cooldown_remaining = 0
        self.release_count = 0
        self.stuck_release_count = 0

    def _release(self, reason: str, *, stuck: bool = False) -> Tuple[None, str]:
        self.release_count += 1
        if stuck:
            self.stuck_release_count += 1
        self.memory.clear_target_state()
        self.release_cooldown_remaining = max(
            0, int(self.config.release_cooldown_steps)
        )
        return None, reason

    def _start_detour(self, bearing_error: float, prefix: str) -> Tuple[str, str]:
        """Start a lateral bypass without a fixed rotate-back action."""
        side = self.memory.bypass_side
        turn = "RotateRight" if side > 0 else "RotateLeft"
        self.memory.bypass_side *= -1
        self.memory.bypass_attempts += 1
        self.memory.pending_actions.clear()
        forward_steps = int(getattr(self.config, "bypass_forward_steps", 0))
        if forward_steps <= 0:
            forward_steps = int(getattr(self.config, "detour_forward_steps", 2))
        for _ in range(max(1, forward_steps)):
            self.memory.pending_actions.append(
                ("MoveAhead", f"{prefix}_bypass_move")
            )
        # Crucially, no automatic opposite rotation is appended. After the
        # lateral translation, the next observation decides the new heading.
        return turn, f"{prefix}_bypass_turn"

    def act(
        self,
        metadata: Dict[str, Any],
        target_category: str,
        *,
        step_index: int,
        last_action_success: bool = True,
        category_aliases: Optional[Dict[str, Tuple[str, ...]]] = None,
    ) -> Tuple[Optional[str], str]:
        """Return ``(override_action, reason)``.

        ``None`` returns control to the normal GPE-Nav frontier pipeline.
        """
        if not self.config.enabled or not target_category:
            return None, ""

        if self.release_cooldown_remaining > 0:
            self.release_cooldown_remaining -= 1
            return None, "target_release_cooldown"

        agent = _agent_state(metadata)
        if agent is None:
            return None, ""

        visible = _nearest_visible_target(
            metadata,
            target_category,
            category_aliases or {},
            agent,
        )

        active_takeover = bool(visible is not None or self.memory.ever_seen)
        if active_takeover:
            self.episode_takeover_steps += 1
            if self.episode_takeover_steps > int(self.config.max_takeover_steps):
                return self._release("target_takeover_budget_exhausted", stuck=True)

        if self.memory.pending_actions:
            action, reason = self.memory.pending_actions.popleft()
            return action, reason

        if visible is not None:
            tx, tz, distance = visible
            previous_distance = self.memory.last_distance
            first_acquisition = not self.memory.ever_seen

            self.memory.ever_seen = True
            self.memory.last_seen_step = int(step_index)
            self.memory.target_x = tx
            self.memory.target_z = tz
            self.memory.last_distance = distance
            self.memory.lost_steps = 0
            self.memory.recovery_scan_turns = 0

            if first_acquisition:
                self.memory.best_distance = distance
                self.memory.no_progress_steps = 0
            elif self.memory.best_distance is None or distance < self.memory.best_distance:
                self.memory.best_distance = distance

            if (
                previous_distance is not None
                and distance < previous_distance - float(self.config.progress_epsilon)
            ):
                self.memory.no_progress_steps = 0
            else:
                self.memory.no_progress_steps += 1

            if distance <= float(self.config.close_distance):
                return "Pass", "target_visible_close"

            bearing_error = _bearing_error_deg(agent, tx, tz)
            self.memory.last_bearing_error_deg = bearing_error

            if last_action_success:
                self.memory.consecutive_move_failures = 0
            else:
                self.memory.consecutive_move_failures += 1

            if self.memory.consecutive_move_failures >= int(
                self.config.max_consecutive_move_failures
            ):
                max_bypass = max(1, int(getattr(self.config, "max_bypass_attempts", 4)))
                if self.memory.bypass_attempts >= max_bypass:
                    return self._release("target_bypass_exhausted", stuck=True)
                self.memory.consecutive_move_failures = 0
                self.memory.consecutive_turn_only_steps = 0
                self.memory.no_progress_steps = 0
                return self._start_detour(bearing_error, "target_collision")

            if distance <= float(
                self.config.close_distance + self.config.near_visible_margin
            ):
                self.memory.consecutive_turn_only_steps = 0
                self.memory.last_turn_action = None
                return "MoveAhead", "target_visible_near_move"

            no_progress_limit = int(getattr(self.config, "no_progress_window", 0))
            if no_progress_limit <= 0:
                no_progress_limit = int(getattr(self.config, "no_progress_limit", 18))
            if self.memory.no_progress_steps > no_progress_limit:
                return self._release("target_no_progress_release", stuck=True)

            desired_turn = "RotateRight" if bearing_error > 0 else "RotateLeft"
            if abs(bearing_error) > float(self.config.turn_threshold_deg):
                sign_flipped = (
                    self.memory.last_turn_action is not None
                    and desired_turn != self.memory.last_turn_action
                )
                self.memory.consecutive_turn_only_steps += 1
                if sign_flipped or self.memory.consecutive_turn_only_steps >= int(
                    self.config.max_turn_only_steps
                ):
                    self.memory.consecutive_turn_only_steps = 0
                    self.memory.last_turn_action = None
                    return "MoveAhead", "target_turn_oscillation_break_move"

                self.memory.last_turn_action = desired_turn
                return desired_turn, "target_visible_turn"

            self.memory.consecutive_turn_only_steps = 0
            self.memory.last_turn_action = None
            return "MoveAhead", "target_visible_move"

        if not self.memory.ever_seen:
            return None, ""

        self.memory.lost_steps += 1
        if self.memory.lost_steps > int(self.config.recovery_horizon):
            return self._release("target_recovery_timeout")

        tx = self.memory.target_x
        tz = self.memory.target_z
        if tx is not None and tz is not None:
            bearing_error = _bearing_error_deg(agent, tx, tz)
            self.memory.last_bearing_error_deg = bearing_error

            if not last_action_success:
                max_bypass = max(1, int(getattr(self.config, "max_bypass_attempts", 4)))
                if self.memory.bypass_attempts >= max_bypass:
                    return self._release("target_memory_bypass_exhausted", stuck=True)
                return self._start_detour(bearing_error, "target_memory_collision")

            desired_turn = "RotateRight" if bearing_error > 0 else "RotateLeft"
            if abs(bearing_error) > float(self.config.turn_threshold_deg):
                sign_flipped = (
                    self.memory.last_turn_action is not None
                    and desired_turn != self.memory.last_turn_action
                )
                self.memory.consecutive_turn_only_steps += 1
                if sign_flipped or self.memory.consecutive_turn_only_steps >= int(
                    self.config.max_turn_only_steps
                ):
                    self.memory.consecutive_turn_only_steps = 0
                    self.memory.last_turn_action = None
                    return "MoveAhead", "target_memory_oscillation_break_move"
                self.memory.last_turn_action = desired_turn
                return desired_turn, "target_memory_turn"

            self.memory.consecutive_turn_only_steps = 0
            self.memory.last_turn_action = None
            return "MoveAhead", "target_memory_move"

        if self.memory.recovery_scan_turns < int(
            self.config.scan_turns_after_recovery
        ):
            self.memory.recovery_scan_turns += 1
            action = (
                "RotateRight"
                if self.memory.last_bearing_error_deg >= 0
                else "RotateLeft"
            )
            return action, "target_memory_scan"

        return self._release("target_recovery_exhausted")


def _agent_state(metadata: Dict[str, Any]) -> Optional[Tuple[float, float, float]]:
    agent = metadata.get("agent", {})
    if not isinstance(agent, dict):
        return None
    pos = agent.get("position", {})
    rot = agent.get("rotation", {})
    if not isinstance(pos, dict) or not isinstance(rot, dict):
        return None
    try:
        return float(pos["x"]), float(pos["z"]), float(rot.get("y", 0.0))
    except Exception:
        return None


def _nearest_visible_target(
    metadata: Dict[str, Any],
    target_category: str,
    aliases: Dict[str, Tuple[str, ...]],
    agent: Tuple[float, float, float],
) -> Optional[Tuple[float, float, float]]:
    object_types = aliases.get(target_category, (target_category,))
    ax, az, _ = agent
    best: Optional[Tuple[float, float, float]] = None

    for obj in metadata.get("objects", []):
        if (
            obj.get("objectType") not in object_types
            or not bool(obj.get("visible", False))
        ):
            continue
        pos = obj.get("position")
        if not isinstance(pos, dict):
            bbox = (
                obj.get("axisAlignedBoundingBox")
                or obj.get("objectOrientedBoundingBox")
                or {}
            )
            pos = bbox.get("center") if isinstance(bbox, dict) else None
        if not isinstance(pos, dict):
            continue
        try:
            tx, tz = float(pos["x"]), float(pos["z"])
            distance = float(obj.get("distance", math.hypot(tx - ax, tz - az)))
        except Exception:
            continue
        if best is None or distance < best[2]:
            best = (tx, tz, distance)
    return best


def _bearing_error_deg(
    agent: Tuple[float, float, float], tx: float, tz: float
) -> float:
    ax, az, yaw = agent
    target_yaw = math.degrees(math.atan2(tx - ax, tz - az))
    return (target_yaw - yaw + 180.0) % 360.0 - 180.0
