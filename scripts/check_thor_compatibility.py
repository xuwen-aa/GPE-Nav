#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
scripts/check_thor_compatibility.py

Compatibility gate for deciding whether AllenAct/objectnav_baselines can be used
as the experiment shell for GPE-Nav.

This script checks the AI2-THOR runtime assumptions required by GPE-Nav before
writing adapters/thor_env_adapter.py:

  1. ai2thor can be imported and a Controller can launch a scene.
  2. RGB frame is available.
  3. renderDepthImage=True provides depth_frame.
  4. renderInstanceSegmentation=True provides instance_segmentation_frame.
  5. TeleportFull can restore the agent pose.
  6. movementGaussianSigma=0 and rotateGaussianSigma=0 support deterministic replay.
  7. AI2-THOR visible flag exists for objects.
  8. AllenAct / allenact_plugins can be imported, if installed.

The script writes a JSON report, by default:
  thor_compat_report.json

Run:
  python scripts/check_thor_compatibility.py --scene FloorPlan1

Optional:
  python scripts/check_thor_compatibility.py --scene FloorPlan1 --output thor_compat_report.json
"""

from __future__ import annotations

import argparse
import copy
import importlib
import json
import math
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _check_template(name: str) -> Dict[str, Any]:
    return {
        "name": name,
        "status": "PENDING",
        "message": "",
        "details": {},
    }


def _mark_ok(check: Dict[str, Any], message: str = "", **details: Any) -> None:
    check["status"] = "OK"
    check["message"] = message
    check["details"].update(details)


def _mark_fail(check: Dict[str, Any], message: str = "", **details: Any) -> None:
    check["status"] = "FAIL"
    check["message"] = message
    check["details"].update(details)


def _mark_warn(check: Dict[str, Any], message: str = "", **details: Any) -> None:
    check["status"] = "WARN"
    check["message"] = message
    check["details"].update(details)


def _shape_dtype(arr: Any) -> Dict[str, Any]:
    if arr is None:
        return {"exists": False}
    return {
        "exists": True,
        "shape": list(getattr(arr, "shape", [])),
        "dtype": str(getattr(arr, "dtype", "")),
    }


def _module_version(module_name: str) -> Tuple[bool, Optional[str], Optional[str]]:
    try:
        module = importlib.import_module(module_name)
        version = getattr(module, "__version__", None)
        return True, version, None
    except Exception as exc:
        return False, None, repr(exc)


def pose_from_event(event: Any) -> Dict[str, Any]:
    agent = event.metadata["agent"]
    return {
        "position": copy.deepcopy(agent["position"]),
        "rotation": copy.deepcopy(agent["rotation"]),
        "cameraHorizon": float(agent["cameraHorizon"]),
        "isStanding": bool(agent.get("isStanding", True)),
    }


def pose_close(p1: Dict[str, Any], p2: Dict[str, Any], eps: float = 1e-5) -> bool:
    for key in ("x", "y", "z"):
        if abs(float(p1["position"][key]) - float(p2["position"][key])) > eps:
            return False
    for key in ("x", "y", "z"):
        if abs(float(p1["rotation"][key]) - float(p2["rotation"][key])) > eps:
            return False
    if abs(float(p1["cameraHorizon"]) - float(p2["cameraHorizon"])) > eps:
        return False
    return bool(p1["isStanding"]) == bool(p2["isStanding"])


def depth_close(a: Any, b: Any, atol: float = 1e-4) -> bool:
    if a is None or b is None:
        return False
    if getattr(a, "shape", None) != getattr(b, "shape", None):
        return False
    return bool(np.allclose(a, b, atol=atol, equal_nan=True))


def visible_object_signature(event: Any) -> List[Tuple[str, str, bool]]:
    objects = event.metadata.get("objects", [])
    sig = []
    for obj in objects:
        object_id = str(obj.get("objectId", ""))
        object_type = str(obj.get("objectType", ""))
        visible = bool(obj.get("visible", False))
        sig.append((object_type, object_id, visible))
    return sorted(sig)


def has_any_visible_flag(event: Any) -> bool:
    return any("visible" in obj for obj in event.metadata.get("objects", []))


def teleport_to_pose(
    controller: Any, pose: Dict[str, Any]
) -> Tuple[Any, str]:
    """Teleport the agent to *pose*, trying multiple API signatures.

    AI2-THOR TeleportFull argument conventions have changed across
    versions.  This function tries each known signature in order and
    returns the first one that succeeds.

    Returns:
        (event, signature_name) where *signature_name* identifies
        which argument style was used.

    Raises:
        RuntimeError: If every signature failed.
    """
    standing = pose.get("isStanding", True)
    pos = pose["position"]
    rot = pose["rotation"]

    # Each entry: (name, kwargs)
    candidates: List[Tuple[str, Dict[str, Any]]] = [
        (
            "dict_position_rotation_horizon_standing",
            dict(
                action="TeleportFull",
                position=pos,
                rotation=rot,
                horizon=pose["cameraHorizon"],
                standing=standing,
            ),
        ),
        (
            "dict_position_rotation_horizon_isStanding",
            dict(
                action="TeleportFull",
                position=pos,
                rotation=rot,
                horizon=pose["cameraHorizon"],
                isStanding=standing,
            ),
        ),
        (
            "scalar_xyz_rotation_horizon",
            dict(
                action="TeleportFull",
                x=pos["x"],
                y=pos["y"],
                z=pos["z"],
                rotation=rot["y"],
                horizon=pose["cameraHorizon"],
            ),
        ),
        (
            "scalar_xyz_rotation_horizon_standing",
            dict(
                action="TeleportFull",
                x=pos["x"],
                y=pos["y"],
                z=pos["z"],
                rotation=rot["y"],
                horizon=pose["cameraHorizon"],
                standing=standing,
            ),
        ),
    ]

    errors: List[str] = []

    for name, kwargs in candidates:
        try:
            event = controller.step(**kwargs)
        except Exception as exc:
            errors.append(f"{name}: {exc}")
            continue

        if event.metadata.get("lastActionSuccess", True):
            return event, name
        else:
            err_msg = event.metadata.get("errorMessage", "")
            errors.append(f"{name}: lastActionSuccess=False, errorMessage={err_msg}")
            # keep trying — maybe another signature works

    raise RuntimeError(
        "All TeleportFull signatures failed:\n" + "\n".join(f"  - {e}" for e in errors)
    )


def run_action_sequence(controller: Any, actions: List[str]) -> Any:
    event = controller.last_event
    for action in actions:
        event = controller.step(action=action)
        if not event.metadata.get("lastActionSuccess", True):
            # We do not fail here because collisions can be deterministic.
            pass
    return event


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------

def check_imports(report: Dict[str, Any]) -> None:
    checks = report["checks"]

    c = _check_template("import_ai2thor")
    ok, version, err = _module_version("ai2thor")
    if ok:
        _mark_ok(c, "ai2thor import succeeded.", version=version)
    else:
        _mark_fail(c, "ai2thor import failed.", error=err)
    checks.append(c)

    c = _check_template("import_allenact")
    ok, version, err = _module_version("allenact")
    if ok:
        _mark_ok(c, "allenact import succeeded.", version=version)
    else:
        _mark_warn(
            c,
            "allenact import failed. This does not block direct AI2-THOR checks, "
            "but AllenAct shell cannot be used until fixed.",
            error=err,
        )
    checks.append(c)

    c = _check_template("import_allenact_plugins")
    ok, version, err = _module_version("allenact_plugins")
    if ok:
        _mark_ok(c, "allenact_plugins import succeeded.", version=version)
    else:
        _mark_warn(
            c,
            "allenact_plugins import failed. iTHOR/RoboTHOR shell may be unavailable.",
            error=err,
        )
    checks.append(c)


def make_controller(args: argparse.Namespace) -> Any:
    from ai2thor.controller import Controller

    kwargs = dict(
        scene=args.scene,
        gridSize=args.grid_size,
        visibilityDistance=args.visibility_distance,
        renderDepthImage=True,
        renderInstanceSegmentation=True,
        renderObjectImage=True,
        width=args.width,
        height=args.height,
        movementGaussianSigma=0.0,
        rotateGaussianSigma=0.0,
        snapToGrid=True,
    )

    if args.quality:
        kwargs["quality"] = args.quality

    if args.platform == "cloud":
        from ai2thor.platform import CloudRendering
        kwargs["platform"] = CloudRendering

    return Controller(**kwargs)


def check_controller_launch(report: Dict[str, Any], args: argparse.Namespace) -> Optional[Any]:
    c = _check_template("controller_launch")
    try:
        controller = make_controller(args)
        event = controller.last_event
        _mark_ok(
            c,
            "AI2-THOR Controller launched successfully.",
            scene=args.scene,
            pose=pose_from_event(event),
            metadata_keys=sorted(list(event.metadata.keys()))[:50],
        )
        report["checks"].append(c)
        return controller
    except Exception as exc:
        _mark_fail(c, "AI2-THOR Controller launch failed.", error=repr(exc))
        report["checks"].append(c)
        return None


def check_modalities(report: Dict[str, Any], controller: Any) -> None:
    event = controller.last_event

    c = _check_template("rgb_frame")
    frame = getattr(event, "frame", None)
    if frame is not None:
        _mark_ok(c, "RGB frame is available.", **_shape_dtype(frame))
    else:
        _mark_fail(c, "RGB frame is missing.")
    report["checks"].append(c)

    c = _check_template("depth_frame")
    depth = getattr(event, "depth_frame", None)
    if depth is not None:
        _mark_ok(c, "Depth frame is available.", **_shape_dtype(depth))
    else:
        _mark_fail(c, "Depth frame is missing. Check renderDepthImage support.")
    report["checks"].append(c)

    c = _check_template("instance_segmentation_frame")
    seg = getattr(event, "instance_segmentation_frame", None)
    if seg is not None:
        _mark_ok(c, "Instance segmentation frame is available.", **_shape_dtype(seg))
    else:
        _mark_fail(
            c,
            "Instance segmentation frame is missing. "
            "Check renderInstanceSegmentation support.",
        )
    report["checks"].append(c)


def check_visible_flag(report: Dict[str, Any], controller: Any) -> None:
    event = controller.last_event
    c = _check_template("object_visible_flag")
    objects = event.metadata.get("objects", [])
    if not objects:
        _mark_warn(c, "No objects found in metadata; cannot validate visible flag.")
    elif has_any_visible_flag(event):
        visible_count = sum(bool(obj.get("visible", False)) for obj in objects)
        _mark_ok(
            c,
            "Object metadata contains visible flags.",
            num_objects=len(objects),
            num_visible=visible_count,
            sample=[
                {
                    "objectType": obj.get("objectType"),
                    "visible": obj.get("visible"),
                    "distance": obj.get("distance", None),
                }
                for obj in objects[:10]
            ],
        )
    else:
        _mark_fail(
            c,
            "Object metadata does not contain visible flags. "
            "success_criterion visibility_rule may need distance_only fallback.",
            num_objects=len(objects),
        )
    report["checks"].append(c)


def check_teleport(report: Dict[str, Any], controller: Any) -> None:
    c = _check_template("teleport_full_restore")
    try:
        start_pose = pose_from_event(controller.last_event)
        controller.step(action="RotateRight")
        teleport_event, teleport_sig = teleport_to_pose(controller, start_pose)
        restored_pose = pose_from_event(teleport_event)
        ok = pose_close(start_pose, restored_pose)
        if ok and teleport_event.metadata.get("lastActionSuccess", True):
            _mark_ok(
                c, "TeleportFull restored pose consistently.",
                restored_pose=restored_pose,
                teleport_signature=teleport_sig,
            )
        else:
            _mark_fail(
                c,
                "TeleportFull did not restore pose consistently.",
                start_pose=start_pose,
                restored_pose=restored_pose,
                lastActionSuccess=teleport_event.metadata.get("lastActionSuccess"),
                errorMessage=teleport_event.metadata.get("errorMessage", ""),
            )
    except Exception as exc:
        _mark_fail(c, "TeleportFull check raised an exception.", error=repr(exc))
    report["checks"].append(c)


def check_deterministic_replay(report: Dict[str, Any], controller: Any) -> None:
    c = _check_template("deterministic_action_replay")

    try:
        start_pose = pose_from_event(controller.last_event)
        action_seq = ["MoveAhead", "RotateRight", "MoveAhead", "RotateLeft", "RotateRight"]

        event1 = run_action_sequence(controller, action_seq)
        pose1 = pose_from_event(event1)
        depth1 = copy.deepcopy(getattr(event1, "depth_frame", None))
        visible1 = visible_object_signature(event1)

        teleport_to_pose(controller, start_pose)  # discard tuple

        event2 = run_action_sequence(controller, action_seq)
        pose2 = pose_from_event(event2)
        depth2 = copy.deepcopy(getattr(event2, "depth_frame", None))
        visible2 = visible_object_signature(event2)

        pose_ok = pose_close(pose1, pose2)
        depth_ok = depth_close(depth1, depth2) if depth1 is not None and depth2 is not None else False
        visible_ok = visible1 == visible2

        if pose_ok and depth_ok and visible_ok:
            _mark_ok(
                c,
                "Same action sequence after TeleportFull produced consistent pose, depth, and visibility.",
                action_seq=action_seq,
                final_pose=pose1,
            )
        else:
            _mark_fail(
                c,
                "Deterministic replay failed.",
                action_seq=action_seq,
                pose_ok=pose_ok,
                depth_ok=depth_ok,
                visible_ok=visible_ok,
                final_pose_1=pose1,
                final_pose_2=pose2,
            )
    except Exception as exc:
        _mark_fail(c, "Deterministic replay check raised an exception.", error=repr(exc))

    report["checks"].append(c)


def summarize(report: Dict[str, Any]) -> None:
    statuses = [c["status"] for c in report["checks"]]
    fail_count = statuses.count("FAIL")
    warn_count = statuses.count("WARN")

    if fail_count == 0:
        if warn_count == 0:
            overall = "OK"
        else:
            overall = "OK_WITH_WARNINGS"
    else:
        overall = "FAIL"

    report["summary"] = {
        "overall_status": overall,
        "num_ok": statuses.count("OK"),
        "num_warn": warn_count,
        "num_fail": fail_count,
        "recommendation": recommendation_from_status(overall, report),
    }


def recommendation_from_status(overall: str, report: Dict[str, Any]) -> str:
    if overall == "OK":
        return (
            "AI2-THOR runtime assumptions passed. You can proceed to "
            "adapters/thor_env_adapter.py."
        )
    if overall == "OK_WITH_WARNINGS":
        return (
            "Core AI2-THOR checks passed, but warnings exist. If warnings are only "
            "AllenAct import-related, direct AI2-THOR can be tested while fixing "
            "AllenAct shell dependencies."
        )
    return (
        "Do not write thor_env_adapter.py yet. Inspect FAIL items. Decide whether "
        "to change ai2thor version, adjust controller initialization, or separate "
        "GPE-Nav direct AI2-THOR path from AllenAct baseline/eval path."
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", default="FloorPlan1", help="AI2-THOR scene name.")
    parser.add_argument("--output", default="thor_compat_report.json", help="Output JSON path.")
    parser.add_argument("--grid-size", type=float, default=0.25)
    parser.add_argument("--visibility-distance", type=float, default=1.5)
    parser.add_argument("--width", type=int, default=300)
    parser.add_argument("--height", type=int, default=300)
    parser.add_argument("--quality", default=None, help="Optional AI2-THOR quality setting, e.g. Low.")
    parser.add_argument(
        "--platform", choices=["default", "cloud"], default="default",
        help="AI2-THOR rendering backend: 'default' (local) or 'cloud' (CloudRendering).",
    )
    return parser.parse_args()


def _collect_env_info(args: argparse.Namespace) -> Dict[str, Any]:
    """Gather environment / backend metadata for the report."""
    # ai2thor version
    ai2thor_ver = None
    try:
        import ai2thor
        ai2thor_ver = getattr(ai2thor, "__version__", None)
    except Exception:
        pass

    return {
        "platform_argument": args.platform,
        "render_backend": "CloudRendering" if args.platform == "cloud" else "default",
        "DISPLAY": os.environ.get("DISPLAY"),
        "VK_ICD_FILENAMES": os.environ.get("VK_ICD_FILENAMES"),
        "XDG_RUNTIME_DIR": os.environ.get("XDG_RUNTIME_DIR"),
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "NVIDIA_VISIBLE_DEVICES": os.environ.get("NVIDIA_VISIBLE_DEVICES"),
        "NVIDIA_DRIVER_CAPABILITIES": os.environ.get("NVIDIA_DRIVER_CAPABILITIES"),
        "ai2thor_version": ai2thor_ver,
        "python_executable": sys.executable,
        "python_version": sys.version,
        "host_platform": platform.platform(),
    }


def main() -> int:
    args = parse_args()

    report: Dict[str, Any] = {
        "created_at": _now(),
        "python": sys.version,
        "platform": platform.platform(),
        "args": vars(args),
        "environment": _collect_env_info(args),
        "checks": [],
        "summary": {},
    }

    check_imports(report)

    controller = None
    try:
        controller = check_controller_launch(report, args)
        if controller is not None:
            check_modalities(report, controller)
            check_visible_flag(report, controller)
            check_teleport(report, controller)
            check_deterministic_replay(report, controller)
    finally:
        if controller is not None:
            try:
                controller.stop()
            except Exception:
                pass

    summarize(report)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(report["summary"], indent=2, ensure_ascii=False))
    print(f"\nReport written to: {output_path.resolve()}")

    return 0 if report["summary"]["overall_status"] in {"OK", "OK_WITH_WARNINGS"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
