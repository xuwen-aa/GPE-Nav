"""
evaluation/success_criterion.py
================================

Single definition of "did this ObjectNav episode succeed", shared by:

  - evaluation/run_eval_standalone.py   (Decision 3: dev-stage eval)
  - adapters/agent_task_adapter.py      (Decision 4: AllenAct eval, stage a)

and providing the primitive (`target_visible`) reused by:

  - labeling/progress_metrics.py        (Module 4, I_goal(f_k) -- Sec 7.1
                                          of GPE-Nav_Module4_Learning_Design)

Rationale (configs/allenact.yaml, Decision 3):
standalone and AllenAct eval must report comparable SR/SPL, so "is the
target visible" and "did the episode succeed" must each be defined exactly
once, not reimplemented per runner.

This module depends ONLY on raw AI2-THOR `event.metadata` dicts (plain
dict/list/float -- no ai2thor or allenact imports), so it can be imported
from labeling/ without violating the "core does not know AllenAct"
boundary in configs/allenact.yaml.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Tuple


# =============================================================================
# Config
# =============================================================================

@dataclass
class SuccessCriterionConfig:
    """Mirrors evaluation.success_criterion in configs/allenact.yaml.

    visibility_rule:
      "ai2thor_visible_flag" (default, preferred) -- relies on AI2-THOR's
          own `object["visible"]` flag, which already accounts for the
          controller's `visibilityDistance`, occlusion, and field of view.
          Requires the controller to have been constructed with a
          `visibilityDistance` matching `distance_threshold`.

      "distance_only" -- fallback for paths where the `visible` flag is
          unavailable or untrusted (per thor_compat_report.json). Computes
          planar Euclidean distance from agent to object and ignores
          occlusion/FOV. Strictly weaker than "ai2thor_visible_flag";
          using this changes what SR means, so it must be recorded in the
          run's report.

    category_aliases:
      Maps a dataset target-category name to the AI2-THOR `objectType`
      string(s) that count as a match, e.g. {"AlarmClock": ("AlarmClock",)}.
      If a category has no entry, the category name itself is used as the
      objectType.
    """

    distance_threshold: float = 1.5
    visibility_rule: str = "ai2thor_visible_flag"
    done_actions: Tuple[str, ...] = ("Done", "End", "Stop")
    category_aliases: Dict[str, Tuple[str, ...]] = field(default_factory=dict)

    @classmethod
    def from_yaml_dict(cls, success_criterion_section: dict) -> "SuccessCriterionConfig":
        """Build from the `evaluation.success_criterion` mapping loaded
        from configs/allenact.yaml. Unknown / missing keys fall back to
        defaults above."""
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
# Core primitives
# =============================================================================

def _matching_object_types(
    target_category: str, config: SuccessCriterionConfig
) -> Tuple[str, ...]:
    return config.category_aliases.get(target_category, (target_category,))


def target_visible(
    metadata: dict,
    target_category: str,
    config: SuccessCriterionConfig = _DEFAULT_CONFIG,
) -> bool:
    """Is any instance of `target_category` visible right now?

    This is the I_goal(f_k) primitive from Module 4 (Sec 7.1): used both
    during counterfactual rollouts (labeling/progress_metrics.py) and at
    episode end (is_objectnav_success, below). `metadata` is
    `controller.last_event.metadata`.
    """
    object_types = _matching_object_types(target_category, config)
    objects = metadata.get("objects", [])

    if config.visibility_rule == "ai2thor_visible_flag":
        return any(
            obj.get("objectType") in object_types and obj.get("visible", False)
            for obj in objects
        )

    if config.visibility_rule == "distance_only":
        agent_pos = metadata["agent"]["position"]
        for obj in objects:
            if obj.get("objectType") not in object_types:
                continue
            obj_pos = obj["position"]
            dist = math.hypot(
                agent_pos["x"] - obj_pos["x"], agent_pos["z"] - obj_pos["z"]
            )
            if dist <= config.distance_threshold:
                return True
        return False

    raise ValueError(f"Unknown visibility_rule: {config.visibility_rule!r}")


def is_objectnav_success(
    metadata: dict,
    target_category: str,
    action_taken: str,
    config: SuccessCriterionConfig = _DEFAULT_CONFIG,
) -> bool:
    """Episode-level success: the agent issued a stop signal AND the
    target category is visible at that moment.

    `action_taken` is the action executed on the final step (e.g. "Done").
    If it is not in `config.done_actions`, the episode is a failure
    regardless of visibility (this matches the standard ObjectNav protocol:
    reaching the target without signalling completion does not count).
    """
    if action_taken not in config.done_actions:
        return False
    return target_visible(metadata, target_category, config)


# =============================================================================
# Self-test (no ai2thor / allenact required)
# =============================================================================

if __name__ == "__main__":
    visible_meta = {
        "agent": {"position": {"x": 0.0, "y": 0.9, "z": 0.0}},
        "objects": [
            {"objectType": "AlarmClock", "visible": True,
             "position": {"x": 1.0, "y": 0.5, "z": 0.0}},
            {"objectType": "Bed", "visible": True,
             "position": {"x": 0.5, "y": 0.5, "z": 0.5}},
        ],
    }
    not_visible_meta = {
        "agent": {"position": {"x": 0.0, "y": 0.9, "z": 0.0}},
        "objects": [
            {"objectType": "AlarmClock", "visible": False,
             "position": {"x": 5.0, "y": 0.5, "z": 5.0}},
        ],
    }

    cfg = SuccessCriterionConfig()

    assert target_visible(visible_meta, "AlarmClock", cfg) is True
    assert target_visible(not_visible_meta, "AlarmClock", cfg) is False

    # Success requires both: done action AND visibility.
    assert is_objectnav_success(visible_meta, "AlarmClock", "Done", cfg) is True
    assert is_objectnav_success(visible_meta, "AlarmClock", "MoveAhead", cfg) is False
    assert is_objectnav_success(not_visible_meta, "AlarmClock", "Done", cfg) is False

    # distance_only fallback, using not_visible_meta where the object is far away.
    far_cfg = SuccessCriterionConfig(visibility_rule="distance_only", distance_threshold=1.5)
    assert target_visible(not_visible_meta, "AlarmClock", far_cfg) is False

    near_meta = {
        "agent": {"position": {"x": 0.0, "y": 0.9, "z": 0.0}},
        "objects": [
            {"objectType": "AlarmClock", "visible": False,
             "position": {"x": 1.0, "y": 0.5, "z": 0.0}},
        ],
    }
    assert target_visible(near_meta, "AlarmClock", far_cfg) is True

    # category_aliases
    alias_cfg = SuccessCriterionConfig(
        category_aliases={"Clock": ("AlarmClock", "DigitalClock")}
    )
    assert target_visible(visible_meta, "Clock", alias_cfg) is True

    print("All success_criterion self-tests passed.")
