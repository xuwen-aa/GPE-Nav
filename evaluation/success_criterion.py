"""
evaluation/success_criterion.py
================================

Single definition of ObjectNav success primitives.

This module keeps the original stop-based ObjectNav success definition:

    strict success = Done/End/Stop action AND target visible

and additionally provides a ranker-ablation success primitive:

    visible-and-close success = target visible AND agent is within a distance
    threshold of the nearest visible target instance

The second definition is useful for closed-loop frontier-ranker ablation,
where we want to measure whether the ranker guides the agent to the target
region without conflating ranking quality with a separate stop-action policy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple


# =============================================================================
# Config
# =============================================================================

@dataclass
class SuccessCriterionConfig:
    """Configuration for ObjectNav success and visibility checks.

    distance_threshold:
      Distance threshold in meters. The default 1.5 m matches the common
      AI2-THOR visibilityDistance setting used by the controller.

    visibility_rule:
      "ai2thor_visible_flag" (default) -- relies on AI2-THOR's
          object["visible"] flag, which accounts for field of view,
          occlusion, and the controller visibility distance.

      "distance_only" -- fallback mode that checks planar distance only and
          ignores field of view / occlusion. This should be recorded if used,
          because it changes the meaning of SR.

    done_actions:
      Actions that count as a stop signal for strict ObjectNav success.

    category_aliases:
      Maps a dataset target category name to one or more AI2-THOR objectType
      strings. If a category has no entry, the category name itself is used.
    """

    distance_threshold: float = 1.5
    visibility_rule: str = "ai2thor_visible_flag"
    done_actions: Tuple[str, ...] = ("Done", "End", "Stop")
    category_aliases: Dict[str, Tuple[str, ...]] = field(default_factory=dict)

    @classmethod
    def from_yaml_dict(cls, success_criterion_section: dict) -> "SuccessCriterionConfig":
        """Build from an evaluation.success_criterion YAML mapping.

        Unknown or missing keys fall back to defaults above.
        """
        sc = success_criterion_section or {}
        return cls(
            distance_threshold=float(sc.get("distance_threshold", 1.5)),
            visibility_rule=sc.get("visibility_rule", "ai2thor_visible_flag"),
            done_actions=tuple(sc.get("done_actions", ("Done", "End", "Stop"))),
            category_aliases={
                k: tuple(v) for k, v in sc.get("category_aliases", {}).items()
            },
        )


_DEFAULT_CONFIG = SuccessCriterionConfig()


# =============================================================================
# Internal helpers
# =============================================================================

def _matching_object_types(
    target_category: str,
    config: SuccessCriterionConfig,
) -> Tuple[str, ...]:
    return config.category_aliases.get(target_category, (target_category,))


def _agent_position(metadata: dict) -> Optional[dict]:
    agent = metadata.get("agent", {})
    if not isinstance(agent, dict):
        return None
    pos = agent.get("position", {})
    if not isinstance(pos, dict):
        return None
    try:
        return {
            "x": float(pos.get("x", 0.0)),
            "y": float(pos.get("y", 0.0)),
            "z": float(pos.get("z", 0.0)),
        }
    except Exception:
        return None


def _object_position(obj: dict) -> Optional[dict]:
    """Return an object center position from AI2-THOR metadata."""
    pos = obj.get("position")
    if not isinstance(pos, dict):
        bbox = obj.get("axisAlignedBoundingBox") or obj.get("objectOrientedBoundingBox") or {}
        center = bbox.get("center") if isinstance(bbox, dict) else None
        pos = center if isinstance(center, dict) else None

    if not isinstance(pos, dict):
        return None

    try:
        return {
            "x": float(pos.get("x", 0.0)),
            "y": float(pos.get("y", 0.0)),
            "z": float(pos.get("z", 0.0)),
        }
    except Exception:
        return None


def _xz_distance(a: dict, b: dict) -> float:
    return math.hypot(float(a["x"]) - float(b["x"]), float(a["z"]) - float(b["z"]))


# =============================================================================
# Visibility primitives
# =============================================================================

def target_visible(
    metadata: dict,
    target_category: str,
    config: SuccessCriterionConfig = _DEFAULT_CONFIG,
) -> bool:
    """Return whether any instance of target_category is visible.

    In the default ai2thor_visible_flag mode, this uses object["visible"].
    In distance_only mode, this returns true when the target is within
    config.distance_threshold in planar distance.
    """
    object_types = _matching_object_types(target_category, config)
    objects = metadata.get("objects", [])

    if config.visibility_rule == "ai2thor_visible_flag":
        return any(
            obj.get("objectType") in object_types and bool(obj.get("visible", False))
            for obj in objects
        )

    if config.visibility_rule == "distance_only":
        agent_pos = _agent_position(metadata)
        if agent_pos is None:
            return False

        for obj in objects:
            if obj.get("objectType") not in object_types:
                continue
            obj_pos = _object_position(obj)
            if obj_pos is None:
                continue
            if _xz_distance(agent_pos, obj_pos) <= float(config.distance_threshold):
                return True
        return False

    raise ValueError(f"Unknown visibility_rule: {config.visibility_rule!r}")


def nearest_visible_target_distance(
    metadata: dict,
    target_category: str,
    config: SuccessCriterionConfig = _DEFAULT_CONFIG,
) -> Optional[float]:
    """Return distance to the nearest visible target instance.

    Returns None when no target instance is visible or when distance cannot be
    computed from metadata.

    Distance source priority:
      1. AI2-THOR obj["distance"] if available
      2. planar x-z distance between agent position and object position/box center
    """
    object_types = _matching_object_types(target_category, config)
    agent_pos = _agent_position(metadata)
    distances = []

    for obj in metadata.get("objects", []):
        if obj.get("objectType") not in object_types:
            continue

        # For visible-and-close success, require visual observability.
        # In distance_only mode, this helper still returns the distance to
        # matching objects within threshold even if visible flag is false.
        if config.visibility_rule == "ai2thor_visible_flag":
            if not bool(obj.get("visible", False)):
                continue

        if obj.get("distance") is not None:
            try:
                distances.append(float(obj["distance"]))
                continue
            except Exception:
                pass

        if agent_pos is None:
            continue

        obj_pos = _object_position(obj)
        if obj_pos is None:
            continue

        distances.append(_xz_distance(agent_pos, obj_pos))

    if not distances:
        return None

    return float(min(distances))


def target_visible_and_close(
    metadata: dict,
    target_category: str,
    config: SuccessCriterionConfig = _DEFAULT_CONFIG,
) -> bool:
    """Return whether the target is visible and close enough.

    This is the closed-loop ranker-ablation success primitive:
        target visible AND nearest visible target distance <= threshold.

    In ai2thor_visible_flag mode, object["visible"] ensures field-of-view and
    occlusion constraints; the additional distance check makes the success
    condition explicit and easy to report.
    """
    if config.visibility_rule == "ai2thor_visible_flag":
        if not target_visible(metadata, target_category, config):
            return False

    d = nearest_visible_target_distance(metadata, target_category, config)
    if d is None:
        return False

    return d <= float(config.distance_threshold)


def visible_and_close_success_info(
    metadata: dict,
    target_category: str,
    config: SuccessCriterionConfig = _DEFAULT_CONFIG,
) -> Tuple[bool, bool, Optional[float]]:
    """Return (visible, visible_and_close_success, nearest_visible_distance)."""
    visible = target_visible(metadata, target_category, config)
    dist = nearest_visible_target_distance(metadata, target_category, config)
    success = bool(visible and dist is not None and dist <= float(config.distance_threshold))
    return visible, success, dist


# =============================================================================
# Episode-level success definitions
# =============================================================================

def is_objectnav_success(
    metadata: dict,
    target_category: str,
    action_taken: str,
    config: SuccessCriterionConfig = _DEFAULT_CONFIG,
) -> bool:
    """Strict ObjectNav success.

    Success requires both:
      1. the agent issued a stop signal, and
      2. the target category is visible at that moment.

    This keeps the original protocol-compatible behavior.
    """
    if action_taken not in config.done_actions:
        return False
    return target_visible(metadata, target_category, config)


def is_objectnav_visible_close_success(
    metadata: dict,
    target_category: str,
    config: SuccessCriterionConfig = _DEFAULT_CONFIG,
) -> bool:
    """Ranker-ablation success without requiring a Stop/Done action.

    This is intended for closed-loop frontier-ranking diagnostics:
        success = target visible AND close enough.

    It should be reported separately from strict stop-based success.
    """
    return target_visible_and_close(metadata, target_category, config)


# =============================================================================
# Self-test
# =============================================================================

if __name__ == "__main__":
    visible_meta = {
        "agent": {"position": {"x": 0.0, "y": 0.9, "z": 0.0}},
        "objects": [
            {"objectType": "AlarmClock", "visible": True,
             "distance": 1.0,
             "position": {"x": 1.0, "y": 0.5, "z": 0.0}},
            {"objectType": "Bed", "visible": True,
             "position": {"x": 0.5, "y": 0.5, "z": 0.5}},
        ],
    }
    visible_far_meta = {
        "agent": {"position": {"x": 0.0, "y": 0.9, "z": 0.0}},
        "objects": [
            {"objectType": "AlarmClock", "visible": True,
             "position": {"x": 5.0, "y": 0.5, "z": 5.0}},
        ],
    }
    not_visible_meta = {
        "agent": {"position": {"x": 0.0, "y": 0.9, "z": 0.0}},
        "objects": [
            {"objectType": "AlarmClock", "visible": False,
             "position": {"x": 1.0, "y": 0.5, "z": 0.0}},
        ],
    }

    cfg = SuccessCriterionConfig()

    assert target_visible(visible_meta, "AlarmClock", cfg) is True
    assert target_visible(not_visible_meta, "AlarmClock", cfg) is False

    # Strict success requires Done/Stop and visibility.
    assert is_objectnav_success(visible_meta, "AlarmClock", "Done", cfg) is True
    assert is_objectnav_success(visible_meta, "AlarmClock", "MoveAhead", cfg) is False
    assert is_objectnav_success(not_visible_meta, "AlarmClock", "Done", cfg) is False

    # Visible-and-close success does not require Stop/Done.
    assert is_objectnav_visible_close_success(visible_meta, "AlarmClock", cfg) is True
    assert is_objectnav_visible_close_success(visible_far_meta, "AlarmClock", cfg) is False
    assert is_objectnav_visible_close_success(not_visible_meta, "AlarmClock", cfg) is False

    # distance_only fallback.
    near_cfg = SuccessCriterionConfig(visibility_rule="distance_only", distance_threshold=1.5)
    assert target_visible(not_visible_meta, "AlarmClock", near_cfg) is True
    assert is_objectnav_visible_close_success(not_visible_meta, "AlarmClock", near_cfg) is True

    # category_aliases
    alias_cfg = SuccessCriterionConfig(
        category_aliases={"Clock": ("AlarmClock", "DigitalClock")}
    )
    assert target_visible(visible_meta, "Clock", alias_cfg) is True
    assert is_objectnav_visible_close_success(visible_meta, "Clock", alias_cfg) is True

    print("All success_criterion self-tests passed.")
