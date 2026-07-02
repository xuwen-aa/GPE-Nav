#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
adapters/thor_env_adapter.py

GPE-Nav EnvInterface adapter for AI2-THOR / AllenAct ObjectNav shell.

This file is the environment-side adapter. It is allowed to know about
AI2-THOR and, when necessary, AllenAct-wrapped environments. The rest of
GPE-Nav should only depend on core.interfaces.EnvInterface and core.types.

Compatibility assumptions verified by scripts/check_thor_compatibility.py:
  - renderDepthImage=True works
  - renderInstanceSegmentation=True works
  - renderObjectImage=True stabilizes object/color information
  - TeleportFull should use x/y/z + rotation-y + horizon style for ai2thor==2.7.2
  - movementGaussianSigma=0 and rotateGaussianSigma=0 support deterministic replay
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


try:
    from core.types import Observation, Pose
except Exception:  # pragma: no cover
    @dataclass
    class Pose:
        x: float
        y: float
        z: float
        rotation_y: float
        horizon: float
        standing: bool = True

        def xyz(self) -> Tuple[float, float, float]:
            return (self.x, self.y, self.z)

        def xz(self) -> Tuple[float, float]:
            return (self.x, self.z)

    @dataclass
    class Observation:
        rgb: np.ndarray
        depth: np.ndarray
        segmentation: Optional[np.ndarray] = None
        pose: Optional[Pose] = None
        step_index: int = 0
        raw_metadata: Optional[dict] = None


@dataclass
class ThorEnvConfig:
    """Configuration for the AI2-THOR environment side of GPE-Nav."""

    scene_name: str = "FloorPlan1"

    grid_size: float = 0.25
    visibility_distance: float = 1.5

    width: int = 300
    height: int = 300
    quality: Optional[str] = None

    render_depth_image: bool = True
    render_instance_segmentation: bool = True
    render_object_image: bool = True

    movement_gaussian_sigma: float = 0.0
    rotate_gaussian_sigma: float = 0.0
    snap_to_grid: bool = True

    # Recreating is slower but can be more robust across older AI2-THOR releases.
    recreate_controller_on_reset: bool = False

    # ------------------------------------------------------------------
    # Rendering backend
    # ------------------------------------------------------------------
    # "default" — standard AI2-THOR Controller (xvfb / local display).
    # "cloud"   — CloudRendering (EGL-based, no DISPLAY, Vulkan ICD).
    render_backend: str = "default"

    _VALID_BACKENDS = frozenset({"default", "cloud"})

    def __post_init__(self) -> None:
        if self.render_backend not in self._VALID_BACKENDS:
            raise ValueError(
                f"render_backend must be one of "
                f"{sorted(self._VALID_BACKENDS)}, "
                f"got {self.render_backend!r}"
            )


class ThorEnvAdapter:
    """Adapter implementing the GPE-Nav EnvInterface over AI2-THOR.

    Supported modes:

    1. Direct AI2-THOR mode:
       adapter = ThorEnvAdapter(config)

    2. Wrapped environment mode:
       adapter = ThorEnvAdapter(config, controller=existing_controller)
       or
       adapter = ThorEnvAdapter(config, allenact_env=some_env)
    """

    def __init__(
        self,
        config: Optional[ThorEnvConfig] = None,
        *,
        controller: Optional[Any] = None,
        allenact_env: Optional[Any] = None,
    ) -> None:
        self.config = config or ThorEnvConfig()
        self._external_controller = controller is not None or allenact_env is not None
        self._allenact_env = allenact_env

        if controller is not None:
            self.controller = controller
        elif allenact_env is not None:
            self.controller = self._extract_controller_from_allenact_env(allenact_env)
        else:
            self.controller = self._make_controller(self.config.scene_name)

        self._last_event = self.controller.last_event
        self._step_index = 0

    def reset(self, scene_name: Optional[str] = None) -> Observation:
        """Reset to a scene and return the first observation."""
        scene = scene_name or self.config.scene_name
        self.config.scene_name = scene
        self._step_index = 0

        if self.config.recreate_controller_on_reset and not self._external_controller:
            self.stop()
            self.controller = self._make_controller(scene)
            self._last_event = self.controller.last_event
        else:
            try:
                self._last_event = self.controller.reset(scene=scene)
            except TypeError:
                self._last_event = self.controller.reset(scene)

        return self._event_to_observation(self._last_event)

    def step(self, action: str, **kwargs: Any) -> Observation:
        """Execute a low-level action and return a GPE-Nav observation."""
        self._last_event = self.controller.step(action=action, **kwargs)
        self._step_index += 1
        return self._event_to_observation(self._last_event)

    def get_pose(self) -> Pose:
        """Return current agent pose."""
        return self._pose_from_event(self._last_event)

    def get_metadata(self) -> dict:
        """Return raw AI2-THOR metadata from the last event."""
        return self._last_event.metadata

    def get_reachable_positions(self) -> List[Pose]:
        """Return reachable positions as Pose objects.

        Allowed for episode sampling, scene-level occupancy initialization, and
        sanity checks. This must NOT be used by PlannerInterface.plan_to_frontier().
        """
        event = self.controller.step(action="GetReachablePositions")
        self._last_event = event

        positions = event.metadata.get("actionReturn", [])
        current_pose = self.get_pose()

        reachable: List[Pose] = []
        for p in positions:
            reachable.append(
                Pose(
                    x=float(p["x"]),
                    y=float(p.get("y", current_pose.y)),
                    z=float(p["z"]),
                    rotation_y=current_pose.rotation_y,
                    horizon=current_pose.horizon,
                    standing=current_pose.standing,
                )
            )

        return reachable

    def teleport(self, pose: Pose) -> Observation:
        """Restore pose via AI2-THOR TeleportFull.

        Uses dict-style rotation + standing to be compatible with
        AI2-THOR >= 5.0.0 (CloudRendering / default).
        """
        standing = bool(getattr(pose, "standing", True))
        self._last_event = self.controller.step(
            action="TeleportFull",
            x=float(pose.x),
            y=float(pose.y),
            z=float(pose.z),
            rotation=dict(x=0.0, y=float(pose.rotation_y), z=0.0),
            horizon=float(pose.horizon),
            standing=standing,
        )
        if not self._last_event.metadata.get("lastActionSuccess", True):
            err = self._last_event.metadata.get("errorMessage", "unknown")
            raise RuntimeError(
                f"TeleportFull failed: {err}"
            )
        # teleport is a restore operation, not a real action — do NOT
        # increment _step_index.
        return self._event_to_observation(self._last_event)

    def stop(self) -> None:
        """Stop the underlying controller if this adapter owns it."""
        if not getattr(self, "_external_controller", False):
            controller = getattr(self, "controller", None)
            if controller is not None:
                try:
                    controller.stop()
                except Exception:
                    pass

    @property
    def last_event(self) -> Any:
        return self._last_event

    @property
    def step_index(self) -> int:
        return self._step_index

    def last_action_success(self) -> bool:
        return bool(self._last_event.metadata.get("lastActionSuccess", True))

    def last_error_message(self) -> str:
        return str(self._last_event.metadata.get("errorMessage", ""))

    def _make_controller(self, scene_name: str) -> Any:
        from ai2thor.controller import Controller

        kwargs: Dict[str, Any] = {
            "scene": scene_name,
            "gridSize": self.config.grid_size,
            "visibilityDistance": self.config.visibility_distance,
            "renderDepthImage": self.config.render_depth_image,
            "renderInstanceSegmentation": self.config.render_instance_segmentation,
            "renderObjectImage": self.config.render_object_image,
            "width": self.config.width,
            "height": self.config.height,
            "movementGaussianSigma": self.config.movement_gaussian_sigma,
            "rotateGaussianSigma": self.config.rotate_gaussian_sigma,
            "snapToGrid": self.config.snap_to_grid,
        }

        if self.config.quality is not None:
            kwargs["quality"] = self.config.quality

        if self.config.render_backend == "cloud":
            from ai2thor.platform import CloudRendering
            kwargs["platform"] = CloudRendering

        return Controller(**kwargs)

    @staticmethod
    def _extract_controller_from_allenact_env(allenact_env: Any) -> Any:
        """Best-effort extraction of an AI2-THOR Controller from AllenAct env.

        This avoids importing AllenAct types and checks common attribute paths.
        """
        candidates: Sequence[Tuple[str, ...]] = (
            ("controller",),
            ("_controller",),
            ("env", "controller"),
            ("env", "_controller"),
            ("environment", "controller"),
            ("environment", "_controller"),
        )

        for path in candidates:
            obj = allenact_env
            ok = True
            for attr in path:
                if not hasattr(obj, attr):
                    ok = False
                    break
                obj = getattr(obj, attr)
            if ok and obj is not None:
                return obj

        raise AttributeError(
            "Could not locate an AI2-THOR controller inside the provided "
            "AllenAct environment. Please inspect the environment object and "
            "extend _extract_controller_from_allenact_env()."
        )

    def _event_to_observation(self, event: Any) -> Observation:
        rgb = getattr(event, "frame", None)
        depth = getattr(event, "depth_frame", None)
        segmentation = getattr(event, "instance_segmentation_frame", None)

        if rgb is None:
            raise RuntimeError("AI2-THOR event.frame is missing.")
        if depth is None and self.config.render_depth_image:
            raise RuntimeError("AI2-THOR event.depth_frame is missing.")
        if segmentation is None and self.config.render_instance_segmentation:
            raise RuntimeError("AI2-THOR event.instance_segmentation_frame is missing.")

        return Observation(
            rgb=np.asarray(rgb),
            depth=np.asarray(depth) if depth is not None else None,
            segmentation=np.asarray(segmentation) if segmentation is not None else None,
            pose=self._pose_from_event(event),
            step_index=self._step_index,
            raw_metadata=event.metadata,
        )

    @staticmethod
    def _pose_from_event(event: Any) -> Pose:
        agent = event.metadata["agent"]
        pos = agent["position"]
        rot = agent["rotation"]

        return Pose(
            x=float(pos["x"]),
            y=float(pos["y"]),
            z=float(pos["z"]),
            rotation_y=float(rot["y"]),
            horizon=float(agent["cameraHorizon"]),
            standing=bool(agent.get("isStanding", True)),
        )


def _smoke_test(scene: str = "FloorPlan1") -> None:
    """Minimal direct AI2-THOR smoke test.

    Run under xvfb on headless servers:
        xvfb-run -a python adapters/thor_env_adapter.py
    """
    cfg = ThorEnvConfig(scene_name=scene)
    env = ThorEnvAdapter(cfg)

    try:
        obs = env.reset(scene)
        print("reset obs:", obs.rgb.shape, obs.depth.shape, obs.segmentation.shape)
        print("pose:", env.get_pose())

        p0 = env.get_pose()
        env.step("RotateRight")
        env.teleport(p0)
        print("teleport success:", env.last_action_success(), env.last_error_message())
        print("restored pose:", env.get_pose())

        reachable = env.get_reachable_positions()
        print("num reachable positions:", len(reachable))

    finally:
        env.stop()


if __name__ == "__main__":
    _smoke_test()
